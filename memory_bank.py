from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

from story_parser import ParsedStory, StoryParserError


@dataclass
class MemoryBank:
    character_id: str
    entries: List[str] = field(default_factory=list)

    def add_entries(self, updates: List[str]) -> None:
        if updates:
            self.entries.extend(updates)


def build_memory_bank(
    parsed_story: ParsedStory,
    character_id: str,
    checkpoint_index: int,
    include_current: bool = True,
) -> MemoryBank:
    """Build a memory bank for a character at a given checkpoint.

    Args:
        include_current: If True (default), include memory updates from the
            current checkpoint.  Set to False when building memories for
            simulation so that the canonical events of the checkpoint being
            simulated are NOT pre-loaded, allowing branches to diverge.
    """
    if character_id not in parsed_story.characters:
        raise StoryParserError(f"Unknown character_id {character_id}")
    if checkpoint_index < 0 or checkpoint_index >= len(parsed_story.checkpoints):
        raise StoryParserError(f"Unknown checkpoint index {checkpoint_index}")

    base_state = parsed_story.characters[character_id]
    bank = MemoryBank(character_id=character_id)
    bank.add_entries(list(base_state.initial_public_facts))

    end = checkpoint_index + 1 if include_current else checkpoint_index
    for checkpoint in parsed_story.checkpoints[:end]:
        updates = checkpoint.memory_updates.get(character_id, [])
        bank.add_entries(updates)

    return bank
