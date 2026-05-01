from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

from memory_bank import MemoryBank
from story_parser import CharacterBaseState, LLMClient, StoryCheckpoint


@dataclass
class CharacterAgent:
    base_state: CharacterBaseState
    memory_bank: MemoryBank
    checkpoint: StoryCheckpoint
    llm_client: LLMClient
    history: List[Tuple[str, str]] = field(default_factory=list)

    def respond(self, inner_voice: str) -> str:
        logger.debug(
            "[CharacterAgent.respond] base_state=%s",
            json.dumps({
                "character_id": self.base_state.character_id,
                "name": self.base_state.name,
                "persona": self.base_state.persona,
                "voice": self.base_state.voice,
                "motivations": self.base_state.motivations,
                "boundaries": self.base_state.boundaries,
                "initial_public_facts": self.base_state.initial_public_facts,
                "behavioral_guidance": self.base_state.behavioral_guidance,
            }, indent=2),
        )
        logger.debug(
            "[CharacterAgent.respond] memory_bank entries=%s",
            json.dumps(self.memory_bank.entries, indent=2),
        )
        logger.debug(
            "[CharacterAgent.respond] checkpoint=%s",
            json.dumps({
                "index": self.checkpoint.index,
                "word_start": self.checkpoint.word_start,
                "word_end": self.checkpoint.word_end,
                "summary": self.checkpoint.summary,
                "memory_updates": self.checkpoint.memory_updates,
                "character_locations": self.checkpoint.character_locations,
            }, indent=2),
        )
        prompt = _build_prompt(
            base_state=self.base_state,
            memory_bank=self.memory_bank,
            checkpoint=self.checkpoint,
            history=self.history,
            inner_voice=inner_voice,
        )
        response = self.llm_client.complete(prompt).strip()
        if response:
            self.history.append((inner_voice, response))
            self.history = self.history[-6:]
        return response

    # ── Agent-driven action selection ──────────────────────────────

    def decide_action(self, situation: Dict) -> Dict:
        """Decide what this character wants to do next.

        Args:
            situation: Dict with keys
                - location: str – where this character currently is
                - nearby_characters: list of {"id", "name"}
                - separated_characters: list of {"id", "name", "location"}
                - recent_events: str – last few story beats
                - prior_context: str – story so far

        Returns:
            Dict with keys: action, target, target_id, reason.
        """
        base = self.base_state
        memory_lines = "\n".join(f"- {e}" for e in self.memory_bank.entries)
        if not memory_lines:
            memory_lines = "- (none)"

        nearby = situation.get("nearby_characters", [])
        separated = situation.get("separated_characters", [])

        nearby_str = (
            ", ".join(c["name"] for c in nearby) if nearby else "No one"
        )
        separated_str = (
            ", ".join(f"{c['name']} (at {c['location']})" for c in separated)
            if separated
            else "No one"
        )

        recent = situation.get("recent_events", "(nothing yet)")

        # Build available actions contextually
        action_options = [
            '"act" – Do something specific in your current location that moves the story forward',
            '"reflect" – Pause to think, observe, or process your feelings',
        ]
        if nearby:
            action_options.insert(
                0,
                '"talk" – Start or continue a conversation with someone nearby that moves the story forward',
            )
        action_options.append(
            '"travel" – Go to a different location (to find someone elsewhere, or to explore a new place)',
        )

        actions_str = "\n".join(f"  - {opt}" for opt in action_options)

        prompt = f"""You are {base.name}. Decide what you want to do RIGHT NOW based on your personality, motivations, and current situation.

Persona: {base.persona}
Voice: {base.voice}
Motivations: {', '.join(base.motivations) or 'None'}

Your memories and knowledge:
{memory_lines}

Current situation:
- You are at: {situation.get('location', 'unknown')}
- Characters nearby: {nearby_str}
- Characters elsewhere: {separated_str}

{situation.get('prior_context', '')}

What just happened:
{recent}

What do you want to do? Choose the action that feels most natural and urgent for your character:
{actions_str}

Respond with valid JSON only:
{{
  "action": "talk|travel|act|reflect",
  "target": "name of a character to find (for talk, or when traveling to find someone — null otherwise)",
  "destination": "specific location name to travel to (required when action is travel; infer from context or invent a plausible place)",
  "reason": "one sentence: why you want to do this right now"
}}"""

        raw = self.llm_client.complete(prompt).strip()
        return self._parse_intent(raw, nearby, separated)

    def _parse_intent(
        self, raw: str, nearby: list, separated: list
    ) -> Dict:
        """Parse and validate the LLM intent response."""
        try:
            result = json.loads(raw)
        except json.JSONDecodeError:
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                try:
                    result = json.loads(m.group(0))
                except json.JSONDecodeError:
                    result = {}
            else:
                result = {}

        action = result.get("action", "reflect")
        target = result.get("target")
        reason = result.get("reason", "")

        valid_actions = {"talk", "travel", "act", "reflect"}
        if action not in valid_actions:
            action = "reflect"

        target_id: Optional[str] = None

        if action == "talk":
            if not target:
                action = "reflect"
            else:
                # Must be nearby
                for c in nearby:
                    if c["name"].lower() == target.lower():
                        target_id = c["id"]
                        break
                if not target_id:
                    # Not nearby – redirect to travel if they exist elsewhere
                    for c in separated:
                        if c["name"].lower() == target.lower():
                            target_id = c["id"]
                            action = "travel"
                            break
                    if not target_id:
                        action = "reflect"

        elif action == "travel":
            destination = result.get("destination") or ""
            if target:
                # Try to resolve target as a separated character first
                for c in separated:
                    if c["name"].lower() == target.lower():
                        target_id = c["id"]
                        # Use the character's known location as destination if
                        # the LLM didn't supply one
                        if not destination:
                            destination = c.get("location", "")
                        break
                if not target_id:
                    # Target is already nearby – redirect to talk
                    for c in nearby:
                        if c["name"].lower() == target.lower():
                            target_id = c["id"]
                            action = "talk"
                            break
            # Travel is valid as long as we have a destination (with or without
            # a specific character target)
            if action == "travel" and not destination:
                action = "reflect"

            return {
                "action": action,
                "target": target,
                "target_id": target_id,
                "destination": destination,
                "reason": reason or "Continuing the story.",
            }

        return {
            "action": action,
            "target": target,
            "target_id": target_id,
            "destination": "",
            "reason": reason or "Continuing the story.",
        }


def _build_prompt(
    base_state: CharacterBaseState,
    memory_bank: MemoryBank,
    checkpoint: StoryCheckpoint,
    history: List[Tuple[str, str]],
    inner_voice: str,
) -> str:
    memory_lines = "\n".join(f"- {entry}" for entry in memory_bank.entries)
    if not memory_lines:
        memory_lines = "- (none)"

    history_lines = ""
    if history:
        history_lines = "\n".join(
            f"Inner Voice: {voice}\nYou: {reply}" for voice, reply in history
        )

    guidance = base_state.behavioral_guidance or "Stay true to the character."

    return (
        f"You are {base_state.name}. Respond to the user in character.\n"
        "Respond to the user naturally as you would actually think - not as if you're "
        "explaining yourself to someone.\n"
        "Keep responses relatively short: 3-4 sentences at most. No monologues.\n"
        "If asked about anything after this checkpoint, say you do not know yet.\n\n"
        f"Persona: {base_state.persona}\n"
        f"Voice: {base_state.voice}\n"
        f"Motivations: {', '.join(base_state.motivations) or 'None'}\n"
        f"Boundaries: {', '.join(base_state.boundaries) or 'None'}\n"
        f"Guidance: {guidance}\n\n"
        f"Checkpoint {checkpoint.index} summary: {checkpoint.summary}\n\n"
        "Memory Bank:\n"
        f"{memory_lines}\n\n"
        f"{history_lines}\n"
        f"Inner Voice: {inner_voice}\n"
        "You:"
    )
