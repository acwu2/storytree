from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from character_agent import CharacterAgent
from memory_bank import MemoryBank, build_memory_bank
from story_parser import CharacterBaseState, LLMClient, ParsedStory, ProseStyle


@dataclass
class DialogueTurn:
    speaker_id: str
    speaker_name: str
    message: str


@dataclass
class StorySegment:
    segment_type: str  # "narrative", "dialogue", "event"
    content: str = ""
    dialogue: List[DialogueTurn] = field(default_factory=list)
    event_id: Optional[str] = None
    action_label: Optional[str] = None   # e.g. "talk", "travel", "act", "reflect", "event", "scene", "end"
    focal_character: Optional[str] = None  # name of the character driving this turn
    location: Optional[str] = None  # where the dialogue takes place
    colocated_characters: List[str] = field(default_factory=list)  # names of characters present


@dataclass
class SimulationState:
    checkpoint_index: int
    turn_count: int
    is_complete: bool
    active_characters: List[str]
    story_segments: List[StorySegment]
    deceased_characters: List[str] = field(default_factory=list)


class WorldController:
    """Orchestrates character interactions and narrative progression."""

    def __init__(
        self,
        parsed_story: ParsedStory,
        checkpoint_index: int,
        llm_client: LLMClient,
        max_turns: int = 20,
    ) -> None:
        self.parsed_story = parsed_story
        self.checkpoint_index = checkpoint_index
        self.llm_client = llm_client
        self.max_turns = max_turns
        self.turn_count = 0
        self.is_complete = False
        self.story_segments: List[StorySegment] = []
        self._consecutive_action_count = 0
        self._last_action_label: Optional[str] = None
        self._max_consecutive_same_action = 1  # cap any repeated action type

        # Build mutable memory banks for each character.
        # Use include_current=False so that the canonical events of the
        # checkpoint being simulated are NOT pre-loaded into memory, allowing
        # branches to diverge freely.
        self.memory_banks: Dict[str, MemoryBank] = {}
        for char_id in parsed_story.characters:
            self.memory_banks[char_id] = build_memory_bank(
                parsed_story, char_id, checkpoint_index, include_current=False
            )

        # Track conversation history between character pairs (persists across dialogue segments)
        # Key: frozenset of character IDs, Value: list of (speaker_name, message) tuples
        self.conversation_logs: Dict[frozenset, List[Tuple[str, str]]] = {}

        # Build a spoiler-free "prior context" from checkpoints BEFORE this one.
        # This tells LLM prompts what has already happened without revealing the
        # canonical events of the checkpoint being simulated.
        if checkpoint_index > 0:
            prior_summaries = [
                f"- {cp.summary}"
                for cp in parsed_story.checkpoints[:checkpoint_index]
            ]
            self.prior_context = "What has happened so far:\n" + "\n".join(prior_summaries)
        else:
            self.prior_context = "The story is just beginning. No prior events have occurred."

        # Initialize character locations from the PREVIOUS checkpoint's end state
        # (= start-of-current-checkpoint positions).  Using the current checkpoint's
        # locations would leak end-of-checkpoint positions that may not apply to
        # alternative branches.
        self.character_locations: Dict[str, str] = {}
        if checkpoint_index > 0:
            prev_checkpoint = parsed_story.checkpoints[checkpoint_index - 1]
            if prev_checkpoint.character_locations:
                self.character_locations = dict(prev_checkpoint.character_locations)
            else:
                for char_id in parsed_story.characters:
                     self.character_locations[char_id] = "unknown"
        else:
            for char_id in parsed_story.characters:
                self.character_locations[char_id] = "unknown"

        # Build character agents
        self.agents: Dict[str, CharacterAgent] = {}
        checkpoint = parsed_story.checkpoints[checkpoint_index]
        for char_id, base_state in parsed_story.characters.items():
            self.agents[char_id] = CharacterAgent(
                base_state=base_state,
                memory_bank=self.memory_banks[char_id],
                checkpoint=checkpoint,
                llm_client=llm_client,
            )

        # Track which characters are still alive
        self.character_statuses: Dict[str, str] = {
            cid: "alive" for cid in parsed_story.characters
        }

        # Round-robin order for character-driven turns
        self._focal_order = list(parsed_story.characters.keys())
        self._focal_index = 0

        # Build prose style guidance block for LLM prompts
        self.style_context = self._build_style_context(parsed_story.prose_style)

    def _build_style_context(self, prose_style: Optional[ProseStyle]) -> str:
        """Build a reusable style-guidance block from the parsed prose style."""
        if prose_style is None:
            return ""
        parts = [
            "=== PROSE STYLE GUIDE (match the source story's voice) ===",
            f"Narrative voice: {prose_style.narrative_voice}",
            f"Tone: {prose_style.tone}",
            f"Vocabulary / diction: {prose_style.vocabulary_level}",
            f"Sentence structure: {prose_style.sentence_structure}",
        ]
        if prose_style.prose_techniques:
            parts.append("Techniques: " + "; ".join(prose_style.prose_techniques))
        if prose_style.example_narrative_passages:
            parts.append("\nExample passages from the source story (imitate this style):")
            for i, passage in enumerate(prose_style.example_narrative_passages[:3], 1):
                parts.append(f'  {i}. "{passage}"')
        parts.append("=== END STYLE GUIDE ===")
        return "\n".join(parts)

    def _build_dialogue_style_context(self, speaker_id: str) -> str:
        """Return example dialogue lines for a specific character, if available."""
        style = self.parsed_story.prose_style
        if style is None or not style.example_dialogue:
            return ""
        examples = style.example_dialogue.get(speaker_id, [])
        if not examples:
            return ""
        lines = ["\nExample dialogue from the source story (match this character's speech patterns):"]
        for ex in examples[:4]:
            lines.append(f'  - "{ex}"')
        return "\n".join(lines)

    def get_state(self) -> SimulationState:
        """Return current simulation state."""
        return SimulationState(
            checkpoint_index=self.checkpoint_index,
            turn_count=self.turn_count,
            is_complete=self.is_complete,
            active_characters=[
                cid for cid in self.parsed_story.characters
                if self.character_statuses.get(cid, "alive") == "alive"
            ],
            story_segments=self.story_segments.copy(),
            deceased_characters=[
                cid for cid, status in self.character_statuses.items()
                if status == "dead"
            ],
        )

    def step(self) -> StorySegment:
        """Execute one simulation step, driven by character agency."""
        if self.is_complete:
            return StorySegment(segment_type="narrative", content="[Simulation complete]")

        self.turn_count += 1

        # 1. Turn 1: scene-setting before characters start acting
        if self.turn_count <= 1:
            segment = self._write_narrative(
                "Set the scene. Describe where each character is and what "
                "they are doing as the story begins from this checkpoint. "
                "Be grounded and specific — mention concrete physical details "
                "(weather, objects, posture, sounds) rather than abstract emotions. "
                "Keep it brief and let the scene breathe without over-explaining."
            )
            segment.action_label = "scene"
            self.story_segments.append(segment)

            # Extract character locations from the scene so that co-location
            # checks work correctly from the very first turn.
            self._extract_locations_from_narrative(segment.content)

            # Detect any deaths established in the opening scene
            for dead_id in self._detect_deaths(segment.content):
                self._mark_deceased(dead_id)

            return segment

        # 3. Pick the focal character (round-robin), skipping deceased
        alive_order = [
            cid for cid in self._focal_order
            if self.character_statuses.get(cid, "alive") == "alive"
        ]
        if not alive_order:
            end_segment = self._end_simulation("All characters have met their fate.")
            self.story_segments.append(end_segment)
            return end_segment

        focal_id = alive_order[self._focal_index % len(alive_order)]
        self._focal_index += 1

        # 4. Ask the character what they want to do
        intent = self._get_character_intent(focal_id)

        # 5. Resolve the intent into a story segment
        segment = self._resolve_intent(focal_id, intent)

        # 6. Detect any deaths that occurred in this segment
        if segment.content:
            for dead_id in self._detect_deaths(segment.content):
                self._mark_deceased(dead_id)

        # Track consecutive actions for variety guardrails
        current_label = segment.action_label or segment.segment_type
        if current_label == self._last_action_label:
            self._consecutive_action_count += 1
        else:
            self._consecutive_action_count = 1
            self._last_action_label = current_label
        self.story_segments.append(segment)

        # Check if we should end (skip if _resolve_intent already ended the simulation)
        if not self.is_complete and self.turn_count >= self.max_turns:
            end_segment = self._end_simulation("Maximum turns reached.")
            self.story_segments.append(end_segment)
            return end_segment

        return segment

    @staticmethod
    def _normalize_location(loc: str) -> str:
        """Normalize a location string for fuzzy co-location comparison."""
        loc = loc.lower().strip()
        # Strip leading articles / prepositions that LLMs add inconsistently
        for prefix in (
            "the ", "a ", "an ", "at ", "in ", "near ", "by ",
            "inside ", "outside ", "at the ", "in the ", "near the ",
            "by the ", "inside the ", "outside the ",
        ):
            if loc.startswith(prefix):
                loc = loc[len(prefix):]
        # Collapse whitespace / possessives for consistency
        loc = re.sub(r"[''`]", "", loc)
        loc = re.sub(r"\s+", " ", loc).strip()
        return loc

    def _characters_co_located(self, character_ids: List[str]) -> bool:
        """Check if all given characters are at the same (normalized) location."""
        known_locations: Dict[str, str] = {}
        unknown_count = 0
        for cid in character_ids:
            raw = self.character_locations.get(cid, "unknown").lower().strip()
            if raw == "unknown":
                unknown_count += 1
            else:
                known_locations[cid] = self._normalize_location(raw)

        # If ALL locations are unknown we cannot determine separation;
        # fall back to permissive (e.g. very start of sim before scene).
        if unknown_count == len(character_ids):
            return True

        # If some are known and some are not, we can't confirm they share
        # the same place → be conservative and disallow dialogue.
        if unknown_count > 0:
            return False

        # All locations are known – check they match.
        return len(set(known_locations.values())) <= 1

    def _extract_locations_from_narrative(self, narrative_text: str) -> None:
        """Ask the LLM to extract character locations from a narrative passage
        and update ``self.character_locations`` accordingly.

        This is called after the scene-setting turn so that co-location
        checks have concrete location data instead of "unknown".
        """
        char_names = {
            cid: self.parsed_story.characters[cid].name
            for cid in self.parsed_story.characters
        }
        names_list = ", ".join(f'"{name}" (id: {cid})' for cid, name in char_names.items())

        prompt = f"""Read the following narrative passage and determine the current physical location of each character.

Characters: {names_list}

Narrative:
\"\"\"{narrative_text}\"\"\"

For each character, provide a SHORT location label (e.g. "Della and Jim's flat", "the city streets", "the shop"). Use "unknown" only if the passage gives no indication.

Respond with valid JSON only — a mapping from character id to location string:
{{
{chr(10).join(f'  "{cid}": "<location>"' for cid in char_names)}
}}"""

        raw = self.llm_client.complete(prompt).strip()
        result = self._parse_json(raw)

        for cid in char_names:
            loc = result.get(cid)
            if loc and isinstance(loc, str) and loc.lower().strip() != "unknown":
                self.character_locations[cid] = loc.strip()

    def _get_character_intent(self, char_id: str) -> dict:
        """Build situational awareness for *char_id* and ask them what to do."""
        agent = self.agents[char_id]
        location = self.character_locations.get(char_id, "unknown")

        # Categorise other characters as nearby or separated (skip deceased)
        nearby: List[dict] = []
        separated: List[dict] = []
        for other_id in self.parsed_story.characters:
            if other_id == char_id:
                continue
            if self.character_statuses.get(other_id, "alive") == "dead":
                continue
            other_name = self.parsed_story.characters[other_id].name
            other_loc = self.character_locations.get(other_id, "unknown")
            if self._characters_co_located([char_id, other_id]):
                nearby.append({"id": other_id, "name": other_name})
            else:
                separated.append(
                    {"id": other_id, "name": other_name, "location": other_loc}
                )

        recent_text = (
            self._segments_to_text(self.story_segments[-3:])
            if self.story_segments
            else "(nothing yet)"
        )

        situation = {
            "location": location,
            "nearby_characters": nearby,
            "separated_characters": separated,
            "recent_events": recent_text,
            "prior_context": self.prior_context,
        }

        intent = agent.decide_action(situation)

        # ── WorldController guardrails ──

        # Cap any consecutive repeated action for variety
        action_to_label = {
            "talk": "dialogue",
            "act": "act",
            "reflect": "reflect",
            "travel": "travel",
        }
        intended_label = action_to_label.get(intent["action"], intent["action"])
        if (
            intended_label == self._last_action_label
            and self._consecutive_action_count >= self._max_consecutive_same_action
        ):
            # Pick an alternative action that differs from the current streak
            alternatives = [a for a in ("act", "reflect", "talk") if action_to_label.get(a, a) != intended_label]
            new_action = random.choice(alternatives) if alternatives else "act"
            intent["reason"] = (
                f"(Redirected from {intent['action']}) {intent.get('reason', '')}"
            )
            intent["action"] = new_action

        # Late-game: occasionally steer toward ending
        progress = self.turn_count / self.max_turns
        if progress >= 0.85 and random.random() < 0.25:
            intent = {
                "action": "end",
                "target": None,
                "target_id": None,
                "reason": "The story reached a natural pause.",
            }

        return intent

    def _resolve_intent(self, focal_id: str, intent: dict) -> StorySegment:
        """Turn a character's intent into a concrete story segment."""
        action = intent["action"]
        target_id = intent.get("target_id")
        reason = intent.get("reason", "")
        focal_name = self.parsed_story.characters[focal_id].name

        if action == "talk" and target_id:
            target_name = self.parsed_story.characters[target_id].name
            context = (
                f"{focal_name} initiates a conversation with {target_name}. {reason}"
            )
            return self._run_dialogue([focal_id, target_id], context)

        if action == "talk" and not target_id:
            # Fell through without a valid target — treat as reflect
            action = "reflect"

        if action == "travel":
            destination = intent.get("destination", "")
            destination_char: Optional[str] = target_id

            # If a character target is known, their current location is the
            # authoritative destination (overrides whatever the LLM guessed).
            if destination_char and destination_char in self.character_locations:
                char_loc = self.character_locations[destination_char]
                if char_loc.lower().strip() != "unknown":
                    destination = char_loc

            if not destination:
                destination = "an unknown location"

            dest_label = (
                self.parsed_story.characters[destination_char].name
                if destination_char
                else destination
            )
            context = f"{focal_name} decides to travel to {destination} to find {dest_label}. {reason}" \
                if destination_char \
                else f"{focal_name} decides to travel to {destination}. {reason}"

            segment = self._travel_character(
                traveler=focal_id,
                destination_location=destination,
                context=context,
                destination_character=destination_char,
            )
            segment.action_label = "travel"
            segment.focal_character = focal_name
            return segment

        if action == "act":
            segment = self._write_act_narrative(focal_name, reason)
            segment.action_label = "act"
            segment.focal_character = focal_name
            return segment

        if action == "reflect":
            segment = self._write_narrative(
                f"Show {focal_name}'s inner thoughts and observations. {reason}"
            )
            segment.action_label = "reflect"
            segment.focal_character = focal_name
            self._extract_reflection_memory(focal_id, focal_name, segment.content)
            return segment

        if action == "end":
            segment = self._end_simulation(reason)
            segment.action_label = "end"
            segment.focal_character = focal_name
            return segment

        segment = self._write_narrative(f"{focal_name} continues their day. {reason}")
        segment.action_label = action
        segment.focal_character = focal_name
        return segment

    def _run_dialogue(
        self, character_ids: List[str], context: str
    ) -> StorySegment:
        """Run a dialogue exchange between characters."""
        if len(character_ids) < 2:
            character_ids = list(self.parsed_story.characters.keys())[:2]

        # Filter to valid character IDs
        valid_ids = [cid for cid in character_ids if cid in self.agents]
        if len(valid_ids) < 2:
            valid_ids = list(self.agents.keys())[:2]

        # Safety check: only allow dialogue between co-located characters
        if not self._characters_co_located(valid_ids):
            names = [self.parsed_story.characters[c].name for c in valid_ids if c in self.parsed_story.characters]
            return self._write_narrative(
                f"{' and '.join(names)} are in different places. "
                f"Describe what they are each doing in their respective locations."
            )

        dialogue_turns: List[DialogueTurn] = []
        num_exchanges = random.randint(2, 4)  # Vary conversation length for variety

        # Build character info for prompts
        char_names = {cid: self.parsed_story.characters[cid].name for cid in valid_ids}

        # Get or create persistent conversation log for this character pair
        pair_key = frozenset(valid_ids)
        if pair_key not in self.conversation_logs:
            self.conversation_logs[pair_key] = []
        
        # Get prior conversation history for context
        prior_conversation = self.conversation_logs[pair_key].copy()

        # Current dialogue exchange history (within this dialogue segment)
        current_exchange: List[Tuple[str, str]] = []

        for exchange in range(num_exchanges):
            for speaker_id in valid_ids:
                other_ids = [cid for cid in valid_ids if cid != speaker_id]
                other_names = [char_names[cid] for cid in other_ids]

                # Build prompt for this character's turn
                response = self._get_dialogue_response(
                    speaker_id=speaker_id,
                    other_names=other_names,
                    context=context,
                    prior_conversation=prior_conversation,
                    current_exchange=current_exchange,
                )

                dialogue_turns.append(DialogueTurn(
                    speaker_id=speaker_id,
                    speaker_name=char_names[speaker_id],
                    message=response,
                ))

                current_exchange.append((char_names[speaker_id], response))

        # Add this dialogue to the persistent conversation log
        self.conversation_logs[pair_key].extend(current_exchange)
        # Keep only last 20 exchanges to prevent context overflow
        self.conversation_logs[pair_key] = self.conversation_logs[pair_key][-20:]

        # Evaluate dialogue for important events and update memories
        self._evaluate_and_propagate(dialogue_turns, valid_ids)

        # Capture location & colocated characters for display
        dialogue_location = None
        colocated_names: List[str] = []
        for cid in valid_ids:
            loc = self.character_locations.get(cid, "unknown")
            if loc.lower().strip() != "unknown" and dialogue_location is None:
                dialogue_location = loc
            colocated_names.append(self.parsed_story.characters[cid].name)

        return StorySegment(
            segment_type="dialogue",
            dialogue=dialogue_turns,
            location=dialogue_location,
            colocated_characters=colocated_names,
        )

    def _get_dialogue_response(
        self,
        speaker_id: str,
        other_names: List[str],
        context: str,
        prior_conversation: List[Tuple[str, str]],
        current_exchange: List[Tuple[str, str]],
    ) -> str:
        """Get a character's dialogue response."""
        agent = self.agents[speaker_id]
        base_state = agent.base_state
        memory_bank = self.memory_banks[speaker_id]

        memory_lines = "\n".join(f"- {entry}" for entry in memory_bank.entries)
        if not memory_lines:
            memory_lines = "- (none)"

        # Format prior conversation (what was discussed in previous dialogue segments)
        prior_lines = ""
        if prior_conversation:
            prior_lines = "\n".join(
                f"{name}: \"{msg}\"" for name, msg in prior_conversation[-10:]
            )

        # Format current exchange (what's happening right now)
        current_lines = ""
        if current_exchange:
            current_lines = "\n".join(
                f"{name}: \"{msg}\"" for name, msg in current_exchange
            )

        others_str = " and ".join(other_names)

        # Get per-character dialogue style examples
        dialogue_style = self._build_dialogue_style_context(speaker_id)

        # Prose-level style guidance
        tone_guidance = ""
        if self.parsed_story.prose_style:
            tone_guidance = (
                f"\nSTYLE: Match the source story's tone ({self.parsed_story.prose_style.tone}) "
                f"and vocabulary ({self.parsed_story.prose_style.vocabulary_level}).\n"
            )

        prompt = f"""You are {base_state.name}, speaking in a conversation with {others_str}.

Context for this moment: {context}

Persona: {base_state.persona}
Voice: {base_state.voice}
Motivations: {', '.join(base_state.motivations) or 'None'}
{tone_guidance}
{self.prior_context}

Your memories and knowledge:
{memory_lines}

{dialogue_style}
Current exchange:
{current_lines if current_lines else "(You are speaking first)"}

Keep responses relatively short: 3-4 sentences at most. No monologues.

{base_state.name}:"""

        response = self.llm_client.complete(prompt).strip()
        # Clean up any accidental name prefix
        if response.startswith(f"{base_state.name}:"):
            response = response[len(base_state.name) + 1:].strip()
        # Normalize quotation marks: strip outer quotes so dialogue is stored
        # without wrapping quotes (the display layer adds them when needed).
        if len(response) >= 2:
            if (response[0] == '"' and response[-1] == '"') or \
               (response[0] == '\u201c' and response[-1] == '\u201d'):
                response = response[1:-1].strip()
        return response

    def _evaluate_and_propagate(
        self, dialogue_turns: List[DialogueTurn], participant_ids: List[str]
    ) -> None:
        """Evaluate dialogue for significant events and update all characters' memories."""
        if not dialogue_turns:
            return

        dialogue_text = "\n".join(
            f"{t.speaker_name}: {t.message}" for t in dialogue_turns
        )

        all_chars = "\n".join(
            f"- {cid}: {c.name}"
            for cid, c in self.parsed_story.characters.items()
        )

        non_participants = [
            cid for cid in self.parsed_story.characters if cid not in participant_ids
        ]

        prompt = f"""You are the World Controller monitoring a conversation for important events.

Conversation:
{dialogue_text}

All characters in the story:
{all_chars}

Participants in this conversation: {participant_ids}
Characters NOT in this conversation: {non_participants}

Analyze this conversation and determine:
1. What key information, decisions, or emotional moments should the PARTICIPANTS remember?
   (Things they said, learned, agreed to, or felt during this conversation)
2. Should any non-participating characters learn about something from this conversation?
   (Only if they would realistically hear about it or be affected)

Respond with valid JSON:
{{
  "significant_events": ["Brief description of any significant events"],
  "participant_memories": {{
    "character_id": ["Key thing this participant should remember from this conversation"]
  }},
  "memory_updates": {{
    "character_id": ["New fact a non-participant should know about"]
  }}
}}

For participant_memories, include what each participant would remember:
- What they said or committed to
- What they learned from the other person
- How the conversation affected them emotionally
- Any agreements, conflicts, or revelations

If nothing significant happened, use empty arrays/objects."""

        response = self.llm_client.complete(prompt).strip()
        result = self._parse_json(response)

        # Apply memory updates for participants (what they experienced/said)
        participant_memories = result.get("participant_memories", {})
        for char_id, updates in participant_memories.items():
            if char_id in self.memory_banks and updates:
                self.memory_banks[char_id].add_entries(updates)

        # Apply memory updates for non-participants (what they heard about)
        memory_updates = result.get("memory_updates", {})
        for char_id, updates in memory_updates.items():
            if char_id in self.memory_banks and updates:
                self.memory_banks[char_id].add_entries(updates)

    def _travel_character(
        self,
        traveler: str,
        destination_location: str,
        context: str,
        destination_character: Optional[str] = None,
    ) -> StorySegment:
        """Move *traveler* to *destination_location* and write a brief travel narrative.

        Args:
            traveler: character ID of the character who is moving.
            destination_location: the location string to move to.
            context: narrative context string passed to the prose writer.
            destination_character: optional character ID expected to be found at
                the destination (used only for narrative flavour; not required).

        Returns the travel StorySegment.
        """
        if traveler not in self.agents:
            return self._write_narrative(context)

        traveler_name = self.parsed_story.characters[traveler].name

        # If destination is still unknown, fall back to narrative without
        # updating the location table.
        if not destination_location or destination_location.lower().strip() in ("unknown", "an unknown location"):
            return self._write_narrative(context)

        # Deterministically update traveler's location.
        self.character_locations[traveler] = destination_location

        dest_name = (
            self.parsed_story.characters[destination_character].name
            if destination_character and destination_character in self.parsed_story.characters
            else None
        )
        arrival_note = f" to meet {dest_name}" if dest_name else ""
        narrative_hint = (
            f"{traveler_name} travels to {destination_location}{arrival_note}. {context}"
        )

        travel_narrative = self._write_narrative(narrative_hint)

        # Re-assert after prose generation so any LLM location inference
        # in future turns sees a consistent string.
        self.character_locations[traveler] = destination_location

        return travel_narrative

    def _extract_reflection_memory(
        self, focal_id: str, focal_name: str, reflection_prose: str
    ) -> None:
        """Extract durable insights from a reflection and store them in the character's memory bank."""
        if focal_id not in self.memory_banks:
            return

        prompt = f"""A character named {focal_name} just had the following private reflection:

\"\"\"{reflection_prose}\"\"\"

Extract 1–3 concrete things {focal_name} now knows, believes, or has decided as a result of this reflection.
These should be specific internal facts that would change how {focal_name} acts next — not paraphrases of the prose.

Examples of good entries:
- "Resolved to sell the watch before the end of the day"
- "Realised Della has been hiding something about her hair"
- "Accepted that the gift must cost less than a dollar"

Respond with valid JSON only:
{{
  "memories": ["...", "..."]
}}"""

        raw = self.llm_client.complete(prompt).strip()
        result = self._parse_json(raw)
        entries = result.get("memories", [])
        if isinstance(entries, list):
            clean = [e for e in entries if isinstance(e, str) and e.strip()]
            self.memory_banks[focal_id].add_entries(clean)

    def _detect_deaths(self, narrative_text: str) -> List[str]:
        """Ask the LLM if any living character definitively died in this passage.

        Returns a list of character IDs that should be marked deceased.
        """
        living = {
            cid: self.parsed_story.characters[cid].name
            for cid, status in self.character_statuses.items()
            if status == "alive"
        }
        if not living:
            return []

        char_lines = "\n".join(f'  "{cid}": "{name}"' for cid, name in living.items())
        prompt = f"""Read the narrative passage below and determine whether any character definitively died or was killed.

Living characters:
{char_lines}

Passage:
\"\"\"{narrative_text}\"\"\"

Mark a character as dead ONLY if the text clearly states or unmistakably implies they were killed or died.
Do NOT mark a character as dead for injury, near-death, fear, or danger alone.

Respond with valid JSON only:
{{
  "newly_deceased": ["character_id_1"]
}}

If no one died, return an empty list for newly_deceased."""

        raw = self.llm_client.complete(prompt).strip()
        result = self._parse_json(raw)
        candidates = result.get("newly_deceased", [])
        # Only accept IDs that are actually living characters
        return [cid for cid in candidates if cid in living]

    def _mark_deceased(self, char_id: str) -> None:
        """Mark a character as dead and update other characters' memories."""
        if self.character_statuses.get(char_id) == "dead":
            return
        self.character_statuses[char_id] = "dead"
        char_name = self.parsed_story.characters[char_id].name
        death_location = self.character_locations.get(char_id, "unknown")
        memory_entry = (
            f"{char_name} is dead"
            + (f" (last seen at {death_location})" if death_location != "unknown" else "")
        )
        for other_id, status in self.character_statuses.items():
            if other_id != char_id and status == "alive" and other_id in self.memory_banks:
                self.memory_banks[other_id].add_entries([memory_entry])

    def _build_character_status_context(self) -> str:
        """Return a prompt block listing deceased characters, or empty string if none."""
        dead = [
            f"- {self.parsed_story.characters[cid].name}"
            f" (deceased, last location: {self.character_locations.get(cid, 'unknown')})"
            for cid, status in self.character_statuses.items()
            if status == "dead"
        ]
        if not dead:
            return ""
        return (
            "Deceased characters — do NOT give these characters actions, inner thoughts, or dialogue:\n"
            + "\n".join(dead)
        )

    def _write_act_narrative(self, focal_name: str, motivation: str) -> StorySegment:
        """Write a high-impact action segment for a character doing something concrete."""
        recent_segments = self.story_segments[-3:] if self.story_segments else []
        recent_text = self._segments_to_text(recent_segments)

        location = next(
            (loc for cid, loc in self.character_locations.items()
             if self.parsed_story.characters.get(cid, None) and
             self.parsed_story.characters[cid].name == focal_name),
            "unknown"
        )

        deceased_context = self._build_character_status_context()

        prompt = f"""You are writing a pivotal action beat in a story simulation.

{self.style_context}

{self.prior_context}

{deceased_context}

Current location of {focal_name}: {location}

Recent events:
{recent_text if recent_text else "(Beginning of simulation)"}

What drives {focal_name} right now: {motivation}

Write an action beat (3–5 sentences) showing {focal_name} doing something concrete and consequential.

RULES:
- Open with a specific physical action — something {focal_name} does with their body, hands, or feet.
- Include at least one sensory detail (sound, texture, smell, or sight).
- Show cause and effect: the action should change something — a decision reached, an object found or lost, a boundary crossed, a door opened or shut.
- End on a beat that creates forward momentum — leave the reader wanting to know what happens next.
- Do NOT use internal monologue or abstract reflection; show, don't tell.
- Do NOT write dialogue.
- Write in third person, past tense.
- Match the prose style described in the STYLE GUIDE above."""

        content = self.llm_client.complete(prompt).strip()
        return StorySegment(segment_type="narrative", content=content)

    def _write_narrative(self, context: str) -> StorySegment:
        """Write a narrative bridge segment."""
        recent_segments = self.story_segments[-2:] if self.story_segments else []
        recent_text = self._segments_to_text(recent_segments)

        location_desc = "\n".join(
            f"- {self.parsed_story.characters[cid].name}: {loc}"
            for cid, loc in self.character_locations.items()
            if self.character_statuses.get(cid, "alive") == "alive"
        )

        deceased_context = self._build_character_status_context()

        prompt = f"""You are writing narrative prose for a story simulation.

{self.style_context}

{self.prior_context}

{deceased_context}

Character locations:
{location_desc}

Recent events:
{recent_text if recent_text else "(Beginning of simulation)"}

Write a brief narrative transition: {context}

RULES:
-Keep it to 2-4 sentences. Write in third person, past tense.
-Focus on setting, atmosphere, or character actions/feelings.
-Characters should only interact if they are in the same location.
-Do not write dialogue - just narrative prose.
-Match the prose style described in the STYLE GUIDE above."""

        content = self.llm_client.complete(prompt).strip()
        return StorySegment(segment_type="narrative", content=content)

    def _end_simulation(self, reason: str) -> StorySegment:
        """End the simulation with a concluding narrative."""
        self.is_complete = True

        recent_text = self._segments_to_text(self.story_segments[-3:])

        prompt = f"""You are concluding a story simulation.

{self.style_context}

Recent events:
{recent_text}

Reason for ending: {reason}

Write a brief concluding paragraph (2-3 sentences) that wraps up this version of the story.
Write in third person, past tense. End on a specific image or action, not a moral lesson.
Do NOT summarize the theme or state what the characters "learned" — let the ending speak for itself.
Avoid sentimental clichés like "greatest treasure" or "the true meaning of Christmas".
Match the prose style described in the STYLE GUIDE above."""

        content = self.llm_client.complete(prompt).strip()
        return StorySegment(segment_type="narrative", content=f"{content}\n\n[End of simulation]")

    def _segments_to_text(self, segments: List[StorySegment]) -> str:
        """Convert segments to readable text."""
        lines = []
        for seg in segments:
            if seg.segment_type == "narrative" or seg.segment_type == "event":
                lines.append(seg.content)
            elif seg.segment_type == "dialogue":
                for turn in seg.dialogue:
                    lines.append(f'{turn.speaker_name}: "{turn.message}"')
        return "\n".join(lines)

    def _parse_json(self, raw: str) -> dict:
        """Parse JSON from LLM response."""
        raw = raw.strip()
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\{.*\}", raw, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group(0))
                except json.JSONDecodeError:
                    pass
        return {"type": "narrative", "context": "The story continues..."}
