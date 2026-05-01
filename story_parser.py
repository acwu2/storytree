from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Protocol


class LLMClient(Protocol):
    def complete(self, prompt: str) -> str:
        """Return a string completion for the given prompt."""


class StoryParserError(ValueError):
    pass


@dataclass
class CharacterBaseState:
    character_id: str
    name: str
    persona: str
    voice: str
    motivations: List[str] = field(default_factory=list)
    boundaries: List[str] = field(default_factory=list)
    initial_public_facts: List[str] = field(default_factory=list)
    behavioral_guidance: Optional[str] = None


@dataclass
class ProseStyle:
    """Extracted prose style and example dialogue from the source story."""
    narrative_voice: str  # POV, tense, narrator stance
    tone: str  # overall emotional register
    prose_techniques: List[str]  # notable literary techniques
    vocabulary_level: str  # diction register / era
    sentence_structure: str  # typical sentence patterns
    example_narrative_passages: List[str]  # 2-3 short excerpts
    example_dialogue: Dict[str, List[str]] = field(default_factory=dict)  # char_id -> lines


@dataclass
class StoryCheckpoint:
    index: int
    word_start: int
    word_end: int
    summary: str
    memory_updates: Dict[str, List[str]] = field(default_factory=dict)
    character_locations: Dict[str, str] = field(default_factory=dict)


@dataclass
class ParsedStory:
    word_increment: int
    checkpoints: List[StoryCheckpoint]
    characters: Dict[str, CharacterBaseState]
    prose_style: Optional[ProseStyle] = None


def parse_story(
    story_text: str,
    words_per_checkpoint: int,
    llm_client: LLMClient,
    max_workers: Optional[int] = None,
) -> ParsedStory:
    checkpoints = _build_checkpoints(story_text, words_per_checkpoint)

    # Step 1: identify main characters (ids + names only)
    detection_prompt = _build_main_character_prompt(story_text)
    raw_detection = llm_client.complete(detection_prompt)
    detection_payload = _parse_json_payload(raw_detection)
    main_characters = _parse_main_characters_payload(detection_payload)

    # Step 2: generate base states for the detected characters
    base_prompt = _build_base_state_prompt(story_text, main_characters)
    raw_base = llm_client.complete(base_prompt)
    base_payload = _parse_json_payload(raw_base)
    characters = _parse_base_payload(base_payload)

    # Extract prose style & example dialogue
    style_prompt = _build_style_prompt(story_text, characters)
    raw_style = llm_client.complete(style_prompt)
    style_payload = _parse_json_payload(raw_style)
    prose_style = _parse_style_payload(style_payload)

    def process_checkpoint(checkpoint: Dict[str, int]) -> StoryCheckpoint:
        prompt = _build_checkpoint_prompt(
            story_text=story_text,
            words_per_checkpoint=words_per_checkpoint,
            checkpoint=checkpoint,
            characters=characters,
        )
        raw = llm_client.complete(prompt)
        payload = _parse_json_payload(raw)
        return _parse_checkpoint_payload(payload, checkpoint)

    # Process checkpoints in parallel
    parsed_checkpoints: List[Optional[StoryCheckpoint]] = [None] * len(checkpoints)
    executor = ThreadPoolExecutor(max_workers=max_workers)
    try:
        future_to_idx = {
            executor.submit(process_checkpoint, cp): cp["index"]
            for cp in checkpoints
        }
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            parsed_checkpoints[idx] = future.result()
    except Exception:
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    else:
        executor.shutdown(wait=True)

    return ParsedStory(
        word_increment=words_per_checkpoint,
        checkpoints=parsed_checkpoints,  # type: ignore[arg-type]
        characters=characters,
        prose_style=prose_style,
    )


def _build_checkpoints(story_text: str, words_per_checkpoint: int) -> List[Dict[str, int]]:
    if words_per_checkpoint <= 0:
        raise StoryParserError("words_per_checkpoint must be > 0")
    words = story_text.split()
    checkpoints: List[Dict[str, int]] = []
    for i in range(0, len(words), words_per_checkpoint):
        start = i + 1
        end = min(i + words_per_checkpoint, len(words))
        checkpoints.append(
            {
                "index": len(checkpoints),
                "word_start": start,
                "word_end": end,
            }
        )
    return checkpoints


def _build_main_character_prompt(story_text: str) -> str:
    return (
        "You are a story analyst. Read the ENTIRE story and identify every MAIN character.\n\n"
        "A MAIN character is one who has a significant role in the story, meaningful depth,"
        "and appears in more than one scene - not a minor or background figure.\n\n"
        "- Output valid JSON only, with no markdown.\n\n"
        "JSON schema:\n"
        "{\n"
        '  "characters": [\n'
        "    {\n"
        '      "character_id": "string (snake_case identifier, e.g. \\"jim\\" or \\"old_man\\"),\n'
        '      "name": "string (common short name — first name or nickname only, e.g. \\"Jim\\" not \\"Jim (James Dillingham Young)\\")\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "story:\n"
        f"{story_text}"
    )


def _parse_main_characters_payload(payload: dict) -> List[Dict[str, str]]:
    """Return a list of {character_id, name} dicts for detected main characters."""
    return [
        {"character_id": c["character_id"], "name": _simplify_name(c["name"])}
        for c in payload.get("characters", [])
    ]


def _build_base_state_prompt(
    story_text: str, main_characters: List[Dict[str, str]]
) -> str:
    char_lines = "\n".join(
        f'- "{c["character_id"]}": {c["name"]}' for c in main_characters
    )
    return (
        "You are a story parser. Read the ENTIRE story, then build a base state for "
        "each character listed below.\n\n"
        "The base state represents a character's STARTING state before any plot events occur. "
        "It must be spoiler-free (no plot twists or later knowledge revealed).\n\n"
        "The base state MUST include:\n"
        "- Personality, voice, motivations, and behavioral guidance\n"
        "- Important possessions, attributes, or relationships established in the narrative "
        "(e.g., beautiful hair, a treasured heirloom, a notable skill, a financial situation)\n"
        "- Their living situation or circumstances that are STABLE background facts\n\n"
        "The base state must NOT include:\n"
        "- Plot events or decisions the character makes during the story\n"
        "- Information about what will happen or how the story unfolds\n\n"
        "Characters (use these exact IDs):\n"
        f"{char_lines}\n\n"
        "- Output valid JSON only, with no markdown.\n\n"
        "JSON schema:\n"
        "{\n"
        '  "characters": [\n'
        "    {\n"
        '      "character_id": "string",\n'
        '      "name": "string",\n'
        '      "persona": "string",\n'
        '      "voice": "string",\n'
        '      "motivations": ["string"],\n'
        '      "boundaries": ["string"],\n'
        '      "initial_public_facts": ["string (include important possessions, attributes, relationships, circumstances)"],\n'
        '      "behavioral_guidance": "string"\n'
        "    }\n"
        "  ]\n"
        "}\n\n"
        "story:\n"
        f"{story_text}"
    )


def _build_checkpoint_prompt(
    story_text: str,
    words_per_checkpoint: int,
    checkpoint: Dict[str, int],
    characters: Dict[str, CharacterBaseState],
) -> str:
    # Only include the text for this specific checkpoint section
    words = story_text.split()
    # word_start is 1-indexed, so subtract 1 for 0-indexed slice
    checkpoint_text = " ".join(words[checkpoint["word_start"] - 1 : checkpoint["word_end"]])
    
    character_lines = "\n".join(
        f"- {cid}: {c.name}" for cid, c in characters.items()
    )
    return (
        "You are a story parser. Read the story excerpt below, then return JSON for "
        "this checkpoint.\n\n"
        "=== SUMMARY ===\n"
        "Provide a short summary of what happens in THIS checkpoint section only (words "
        f"{checkpoint['word_start']}–{checkpoint['word_end']}). Do NOT summarize prior events.\n\n"
        "=== MEMORY UPDATES ===\n"
        "Provide per-character memory updates. These represent NEW information or "
        "experiences that the character GAINS during THIS specific checkpoint.\n\n"
        "Memory updates MUST:\n"
        "- Be written from that character's perspective (what THEY learned/experienced)\n"
        "- Only include information the character actually witnessed or was told\n"
        "- Only include NEW information from this checkpoint, not background facts\n\n"
        "Memory updates must NOT include:\n"
        "- Background information already in the character's base state (e.g., their "
        "living situation, possessions, or relationships established before the story)\n"
        "- What a character does NOT know or is unaware of\n"
        "- Meta-commentary about whether a character is present in the scene\n"
        "- Speculation about a character's thoughts if they aren't in the scene\n"
        "- Information the character couldn't possibly know\n\n"
        "If a character is not present or learns nothing new in this checkpoint, "
        "use an EMPTY array [] for their memory_updates. This is preferred over "
        "adding irrelevant or incorrect information.\n\n"
        "=== CHARACTER LOCATIONS ===\n"
        "For EACH character, provide their location at the END of this checkpoint.\n"
        "Use short, descriptive location names (e.g., 'apartment', 'hair salon', "
        "'office', 'town square'). If a character's location is not mentioned or \n"
        "cannot be inferred, use 'unknown'.\n"
        "This is critical for determining which characters can interact.\n\n"
        "- Output valid JSON only, with no markdown.\n\n"
        "Characters:\n"
        f"{character_lines}\n\n"
        "JSON schema:\n"
        "{\n"
        '  "index": 0,\n'
        '  "summary": "string",\n'
        '  "memory_updates": {\n'
        '    "character_id": ["string (empty array [] if no new information)"],\n'
        "  },\n"
        '  "character_locations": {\n'
        '    "character_id": "string (location name)"\n'
        "  }\n"
        "}\n\n"
        "checkpoint text:\n"
        f"{checkpoint_text}"
    )


def _parse_json_payload(raw: str) -> dict:
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        if not match:
            raise StoryParserError("LLM response did not contain JSON.")
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError as exc:
            raise StoryParserError("Invalid JSON from LLM.") from exc


def _simplify_name(name: str) -> str:
    """Strip parenthetical suffixes so names stay short (e.g. 'Jim (James Dillingham Young)' → 'Jim')."""
    return name.split("(")[0].strip()


def _parse_base_payload(payload: dict) -> Dict[str, CharacterBaseState]:
    return {
        c["character_id"]: CharacterBaseState(
            character_id=c["character_id"],
            name=_simplify_name(c["name"]),
            persona=c["persona"],
            voice=c["voice"],
            motivations=c.get("motivations", []),
            boundaries=c.get("boundaries", []),
            initial_public_facts=c.get("initial_public_facts", []),
            behavioral_guidance=c.get("behavioral_guidance"),
        )
        for c in payload.get("characters", [])
    }


def _parse_checkpoint_payload(
    payload: dict, checkpoint: Dict[str, int]
) -> StoryCheckpoint:
    if "summary" not in payload:
        raise StoryParserError(
            f"Missing summary for checkpoint {checkpoint['index']}"
        )
    return StoryCheckpoint(
        index=checkpoint["index"],
        word_start=checkpoint["word_start"],
        word_end=checkpoint["word_end"],
        summary=payload["summary"],
        memory_updates=payload.get("memory_updates", {}),
        character_locations=payload.get("character_locations", {}),
    )


def _build_style_prompt(
    story_text: str, characters: Dict[str, CharacterBaseState]
) -> str:
    char_lines = "\n".join(
        f'- "{cid}": {c.name}' for cid, c in characters.items()
    )
    return (
        "You are a literary analyst. Read the story below and extract two things:\n\n"
        "1. **Prose style** — Describe the author's narrative style in enough detail "
        "that a generative model could convincingly imitate it.\n"
        "2. **Example dialogue** — For each named character, pull 2-4 SHORT verbatim "
        "dialogue lines from the story that best showcase how that character speaks "
        "(word choice, rhythm, tics, register). If a character has no dialogue in the "
        "text, use an empty array.\n\n"
        "Characters (use these exact IDs as keys):\n"
        f"{char_lines}\n\n"
        "- Output valid JSON only, with no markdown.\n\n"
        "JSON schema:\n"
        "{\n"
        '  "narrative_voice": "string — POV, tense, narrator stance (e.g. '
        "'third-person omniscient, past tense, wry detached narrator')\",\n"
        '  "tone": "string — overall emotional register / mood '
        "(e.g. 'intimate, melancholy, laced with dark humor')\",\n"
        '  "prose_techniques": ["string — notable techniques '
        "(e.g. 'extended metaphor', 'stream-of-consciousness', "
        "'heavy use of sensory imagery')\"],\n"
        '  "vocabulary_level": "string — diction register and era '
        "(e.g. 'formal 19th-century English with ornate phrasing')\",\n"
        '  "sentence_structure": "string — typical sentence patterns '
        "(e.g. 'long flowing sentences with many embedded clauses, punctuated by "
        "terse fragments for emphasis')\",\n"
        '  "example_narrative_passages": [\n'
        '    "verbatim excerpt (1-3 sentences) showing the narrative style"\n'
        "  ],\n"
        '  "example_dialogue": {\n'
        '    "character_id": [\n'
        '      "verbatim dialogue line from the story"\n'
        "    ]\n"
        "  }\n"
        "}\n\n"
        "story:\n"
        f"{story_text}"
    )


def _parse_style_payload(payload: dict) -> ProseStyle:
    return ProseStyle(
        narrative_voice=payload.get("narrative_voice", "third-person, past tense"),
        tone=payload.get("tone", "neutral"),
        prose_techniques=payload.get("prose_techniques", []),
        vocabulary_level=payload.get("vocabulary_level", "standard"),
        sentence_structure=payload.get("sentence_structure", "varied"),
        example_narrative_passages=payload.get("example_narrative_passages", []),
        example_dialogue=payload.get("example_dialogue", {}),
    )
