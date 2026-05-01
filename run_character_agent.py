from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Optional
from urllib import request

from character_agent import CharacterAgent
from memory_bank import build_memory_bank
from story_parser import LLMClient, parse_story


def _load_dotenv(path: str) -> None:
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as handle:
        for raw in handle:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            os.environ.setdefault(key, value)


class OpenAIChatClient(LLMClient):
    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.3,
        max_tokens: Optional[int] = None,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, prompt: str) -> str:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        data = json.dumps(payload).encode("utf-8")
        req = request.Request(
            "https://api.openai.com/v1/chat/completions",
            data=data,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        with request.urlopen(req) as resp:
            body = resp.read().decode("utf-8")
        response = json.loads(body)
        return response["choices"][0]["message"]["content"]


def _choose_checkpoint(parsed_story) -> int:
    print("Available checkpoints:")
    for checkpoint in parsed_story.checkpoints:
        print(f"{checkpoint.index}: {checkpoint.summary}")
    raw = input("Checkpoint index> ").strip()
    if not raw:
        return 0
    return int(raw)


def _choose_character(parsed_story) -> str:
    print("Available characters:")
    for character_id, character in parsed_story.characters.items():
        print(f"{character_id}: {character.name}")
    raw = input("Character id> ").strip()
    if not raw:
        return next(iter(parsed_story.characters.keys()))
    return raw


def main() -> None:
    repo_root = os.path.dirname(os.path.abspath(__file__))
    _load_dotenv(os.path.join(repo_root, ".env"))

    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise SystemExit("OPENAI_API_KEY not found in environment or .env")

    model = os.getenv("OPENAI_MODEL", "gpt-5.2-2025-12-11")
    temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.3"))
    max_tokens = os.getenv("OPENAI_MAX_TOKENS")
    max_tokens_int = int(max_tokens) if max_tokens else None

    story_path = os.getenv("STORY_TEXT_PATH", os.path.join(repo_root, "example.txt"))
    with open(story_path, "r", encoding="utf-8") as handle:
        story_text = handle.read().strip()
    if not story_text:
        raise SystemExit(f"{story_path} is empty.")

    client = OpenAIChatClient(
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens_int,
    )
    parsed_story = parse_story(
        story_text=story_text,
        words_per_checkpoint=int(os.getenv("WORDS_PER_CHECKPOINT", "250")),
        llm_client=client,
    )

    checkpoint_index = _choose_checkpoint(parsed_story)
    character_id = _choose_character(parsed_story)
    memory_bank = build_memory_bank(parsed_story, character_id, checkpoint_index)
    base_state = parsed_story.characters[character_id]
    checkpoint = parsed_story.checkpoints[checkpoint_index]

    agent = CharacterAgent(
        base_state=base_state,
        memory_bank=memory_bank,
        checkpoint=checkpoint,
        llm_client=client,
    )

    print(f"Talking to {base_state.name} at checkpoint {checkpoint_index}.")
    print("Type 'exit' to stop.\n")

    while True:
        inner_voice = input("Inner Voice> ").strip()
        if not inner_voice or inner_voice.lower() in {"exit", "quit"}:
            break
        response = agent.respond(inner_voice)
        print(f"{base_state.name}> {response}\n")


if __name__ == "__main__":
    main()
