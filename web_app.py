from __future__ import annotations

import json
import logging
import os
import uuid

logging.basicConfig(level=logging.DEBUG, format="%(name)s %(levelname)s %(message)s")
from dataclasses import asdict
from typing import Optional
from urllib import request

from flask import Flask, render_template, request as flask_request, jsonify, session

from character_agent import CharacterAgent
from memory_bank import build_memory_bank
from story_parser import (
    CharacterBaseState,
    LLMClient,
    ParsedStory,
    ProseStyle,
    StoryCheckpoint,
    parse_story,
)
from world_controller import WorldController, StorySegment, DialogueTurn

app = Flask(__name__)
app.secret_key = os.urandom(24)


def _get_cache_path(story_path: str, words_per_checkpoint: int) -> str:
    """Generate a cache file path based on story path and settings."""
    base_name = os.path.basename(story_path)
    cache_name = f".{base_name}.wpc{words_per_checkpoint}.cache.json"
    return os.path.join(os.path.dirname(story_path), cache_name)


def _is_cache_valid(story_path: str, cache_path: str) -> bool:
    """Check if cache exists and is newer than the source story file."""
    if not os.path.exists(cache_path):
        return False
    story_mtime = os.path.getmtime(story_path)
    cache_mtime = os.path.getmtime(cache_path)
    return cache_mtime > story_mtime


def _save_to_cache(parsed_story: ParsedStory, cache_path: str) -> None:
    """Save parsed story to cache file."""
    data = asdict(parsed_story)
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _load_from_cache(cache_path: str) -> ParsedStory:
    """Load parsed story from cache file."""
    with open(cache_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    from story_parser import _simplify_name
    characters = {
        cid: CharacterBaseState(
            **{**char_data, "name": _simplify_name(char_data["name"])}
        )
        for cid, char_data in data["characters"].items()
    }
    checkpoints = [StoryCheckpoint(**cp) for cp in data["checkpoints"]]

    prose_style = None
    if "prose_style" in data and data["prose_style"] is not None:
        prose_style = ProseStyle(**data["prose_style"])

    return ParsedStory(
        word_increment=data["word_increment"],
        checkpoints=checkpoints,
        characters=characters,
        prose_style=prose_style,
    )


def _detect_provider(model: str) -> str:
    """Return 'openai', 'anthropic', or 'google' based on the model name."""
    if model.startswith("claude"):
        return "anthropic"
    if model.startswith("gemini"):
        return "google"
    return "openai"


# ── LLM client implementations ──────────────────────────────────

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
        import time
        from urllib.error import HTTPError

        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }
        if self.max_tokens is not None:
            payload["max_tokens"] = self.max_tokens
        data = json.dumps(payload).encode("utf-8")

        retryable_codes = {429, 500, 502, 503}
        max_retries = 5
        last_error = None

        for attempt in range(max_retries):
            req = request.Request(
                "https://api.openai.com/v1/chat/completions",
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                },
            )
            try:
                with request.urlopen(req) as resp:
                    body = resp.read().decode("utf-8")
                response = json.loads(body)
                return response["choices"][0]["message"]["content"]
            except HTTPError as e:
                # Read the error body for a useful message
                error_body = ""
                try:
                    error_body = e.read().decode("utf-8", errors="replace")
                    error_json = json.loads(error_body)
                    error_body = error_json.get("error", {}).get("message", error_body)
                except Exception:
                    pass
                last_error = f"HTTP {e.code}: {error_body or e.reason}"

                if e.code == 404:
                    raise RuntimeError(
                        f"Model '{self.model}' not found. It may have been deprecated or you may not have access. "
                        f"Please select a different model."
                    ) from e

                if e.code in retryable_codes and attempt < max_retries - 1:
                    retry_after = e.headers.get("Retry-After")
                    if retry_after:
                        wait = float(retry_after)
                    else:
                        wait = 2 ** attempt + 1
                    print(f"[OpenAI] {last_error} — retrying in {wait}s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"OpenAI API error: {last_error}") from e

        raise RuntimeError(f"OpenAI API failed after {max_retries} retries: {last_error}")


class ClaudeChatClient(LLMClient):
    """LLMClient implementation for Anthropic's Claude Messages API."""

    ANTHROPIC_API_VERSION = "2023-06-01"

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, prompt: str) -> str:
        import time
        from urllib.error import HTTPError

        payload = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
        }
        data = json.dumps(payload).encode("utf-8")

        retryable_codes = {429, 500, 502, 503, 529}
        max_retries = 5
        last_error = None

        for attempt in range(max_retries):
            req = request.Request(
                "https://api.anthropic.com/v1/messages",
                data=data,
                headers={
                    "Content-Type": "application/json",
                    "x-api-key": self.api_key,
                    "anthropic-version": self.ANTHROPIC_API_VERSION,
                },
            )
            try:
                with request.urlopen(req) as resp:
                    body = resp.read().decode("utf-8")
                response = json.loads(body)
                return "".join(
                    block["text"]
                    for block in response["content"]
                    if block["type"] == "text"
                )
            except HTTPError as e:
                error_body = ""
                try:
                    error_body = e.read().decode("utf-8", errors="replace")
                    error_json = json.loads(error_body)
                    error_body = error_json.get("error", {}).get("message", error_body)
                except Exception:
                    pass
                last_error = f"HTTP {e.code}: {error_body or e.reason}"

                if e.code == 404:
                    raise RuntimeError(
                        f"Model '{self.model}' not found. It may have been deprecated or you may not have access. "
                        f"Please select a different model."
                    ) from e

                if e.code in retryable_codes and attempt < max_retries - 1:
                    retry_after = e.headers.get("Retry-After")
                    if retry_after:
                        wait = float(retry_after)
                    else:
                        wait = 2 ** attempt + 1
                    print(f"[Claude] {last_error} — retrying in {wait}s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"Claude API error: {last_error}") from e

        raise RuntimeError(f"Claude API failed after {max_retries} retries: {last_error}")


class GeminiChatClient(LLMClient):
    """Calls the Google Gemini REST API (generateContent endpoint)."""

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float = 0.3,
        max_tokens: int = 4096,
    ) -> None:
        self.api_key = api_key
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, prompt: str) -> str:
        import time
        from urllib.error import HTTPError, URLError

        url = f"{self.BASE_URL}/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "contents": [{"parts": [{"text": prompt}]}],
            "generationConfig": {
                "temperature": self.temperature,
                "maxOutputTokens": self.max_tokens,
            },
        }
        data = json.dumps(payload).encode("utf-8")

        retryable_codes = {429, 500, 502, 503}
        max_retries = 5
        last_error = None

        for attempt in range(max_retries):
            req = request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
            )
            try:
                with request.urlopen(req) as resp:
                    body = resp.read().decode("utf-8")
                response = json.loads(body)
                candidates = response.get("candidates", [])
                if not candidates:
                    feedback = response.get("promptFeedback", {})
                    block_reason = feedback.get("blockReason", "unknown")
                    raise RuntimeError(f"Gemini blocked the request: {block_reason}")
                candidate = candidates[0]
                if "content" not in candidate:
                    finish_reason = candidate.get("finishReason", "unknown")
                    raise RuntimeError(f"Gemini returned no content (finishReason: {finish_reason})")
                return candidate["content"]["parts"][0]["text"]
            except HTTPError as e:
                error_body = ""
                try:
                    error_body = e.read().decode("utf-8", errors="replace")
                    error_json = json.loads(error_body)
                    error_body = error_json.get("error", {}).get("message", error_body)
                except Exception:
                    pass
                last_error = f"HTTP {e.code}: {error_body or e.reason}"

                if e.code == 404:
                    raise RuntimeError(
                        f"Model '{self.model}' not found. It may have been deprecated or you may not have access. "
                        f"Please select a different model."
                    ) from e

                if e.code in retryable_codes and attempt < max_retries - 1:
                    retry_after = e.headers.get("Retry-After")
                    wait = float(retry_after) if retry_after else 2 ** attempt + 1
                    print(f"[Gemini] {last_error} — retrying in {wait}s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"Gemini API error: {last_error}") from e
            except URLError as e:
                last_error = str(e.reason)
                if attempt < max_retries - 1:
                    wait = 2 ** attempt + 1
                    print(f"[Gemini] Network error ({last_error}) — retrying in {wait}s (attempt {attempt + 1}/{max_retries})")
                    time.sleep(wait)
                    continue
                raise RuntimeError(f"Gemini network error: {last_error}") from e

        raise RuntimeError(f"Gemini API failed after {max_retries} retries: {last_error}")


def create_llm_client(
    model: str,
    api_key: str,
    temperature: float = 0.3,
    max_tokens: Optional[int] = None,
) -> LLMClient:
    """Factory: return the right LLMClient subclass for *model*."""
    provider = _detect_provider(model)
    if provider == "anthropic":
        return ClaudeChatClient(
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens or 4096,
        )
    if provider == "google":
        return GeminiChatClient(
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens or 4096,
        )
    return OpenAIChatClient(
        api_key=api_key,
        model=model,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _list_story_files(story_dir: str) -> list[str]:
    if not os.path.isdir(story_dir):
        return []
    return sorted(
        file_name
        for file_name in os.listdir(story_dir)
        if file_name.endswith(".txt")
    )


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
            if not os.environ.get(key):
                os.environ[key] = value


# Load environment variables
repo_root = os.path.dirname(os.path.abspath(__file__))
_load_dotenv(os.path.join(repo_root, ".env"))
story_dir = os.path.join(repo_root, "story_artifacts")

# In-memory storage for parsed stories and conversation history
parsed_stories_cache = {}
conversation_histories = {}
active_simulations = {}
# Batch simulations: batch_id -> { "simulation_keys": [...], "story_name": str, "checkpoint_index": int }
batch_simulations = {}


def _api_key_for_provider(provider: str, override: str | None = None) -> str | None:
    """Return the API key for a provider, preferring an explicit override."""
    if override:
        return override
    env_map = {
        "anthropic": "ANTHROPIC_API_KEY",
        "google": "GOOGLE_API_KEY",
        "openai": "OPENAI_API_KEY",
    }
    return os.getenv(env_map.get(provider, "OPENAI_API_KEY"))


@app.route("/")
def index():
    story_files = _list_story_files(story_dir)
    openai_key = os.getenv("OPENAI_API_KEY", "")
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "")
    google_key = os.getenv("GOOGLE_API_KEY", "")
    return render_template(
        "index.html",
        stories=story_files,
        has_api_key=bool(openai_key or anthropic_key or google_key),
        has_openai_key=bool(openai_key),
        has_anthropic_key=bool(anthropic_key),
        has_google_key=bool(google_key),
        temperature=0.3,
        words_per_checkpoint=250,
    )


@app.route("/api/stories")
def get_stories():
    story_files = _list_story_files(story_dir)
    return jsonify({"stories": story_files})


@app.route("/api/load-story", methods=["POST"])
def load_story():
    try:
        data = flask_request.json
        story_name = data.get("story_name")
        model = data.get("model", "gpt-4o-mini")
        temperature = data.get("temperature", 0.3)
        words_per_checkpoint = data.get("words_per_checkpoint", 250)
        force_reparse = data.get("force_reparse", False)
        provider = _detect_provider(model)
        api_key = _api_key_for_provider(provider, data.get("api_key"))
        
        if not api_key:
            return jsonify({"error": f"API key required for {provider}"}), 400
        
        if not story_name:
            return jsonify({"error": "Story name required"}), 400
        
        story_path = os.path.join(story_dir, story_name)
        if not os.path.exists(story_path):
            return jsonify({"error": "Story not found"}), 404
        
        cache_path = _get_cache_path(story_path, int(words_per_checkpoint))
        
        with open(story_path, "r", encoding="utf-8") as handle:
            story_text = handle.read().strip()
        
        if not story_text:
            return jsonify({"error": "Story is empty"}), 400
        
        # Try to load from cache unless force re-parse is requested
        if not force_reparse and _is_cache_valid(story_path, cache_path):
            parsed_story = _load_from_cache(cache_path)
            from_cache = True
        else:
            client = create_llm_client(
                api_key=api_key,
                model=model,
                temperature=temperature,
            )
            parsed_story = parse_story(
                story_text=story_text,
                words_per_checkpoint=int(words_per_checkpoint),
                llm_client=client,
            )
            _save_to_cache(parsed_story, cache_path)
            from_cache = False
        
        # Store in memory cache
        parsed_stories_cache[story_name] = parsed_story
        
        # Prepare response (without raw JSON data)
        characters = [
            {"id": cid, "name": char.name}
            for cid, char in parsed_story.characters.items()
        ]
        
        checkpoints = [
            {"index": cp.index, "summary": cp.summary}
            for cp in parsed_story.checkpoints
        ]
        
        return jsonify({
            "success": True,
            "from_cache": from_cache,
            "characters": characters,
            "checkpoints": checkpoints,
            "total_checkpoints": len(parsed_story.checkpoints)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/chat", methods=["POST"])
def chat():
    try:
        data = flask_request.json
        story_name = data.get("story_name")
        character_id = data.get("character_id")
        checkpoint_index = data.get("checkpoint_index", 0)
        message = data.get("message")
        model = data.get("model", "gpt-4o-mini")
        temperature = data.get("temperature", 0.3)
        provider = _detect_provider(model)
        api_key = _api_key_for_provider(provider, data.get("api_key"))

        if not api_key:
            return jsonify({"error": f"API key required for {provider}"}), 400

        if story_name not in parsed_stories_cache:
            return jsonify({"error": "Story not loaded"}), 400

        parsed_story = parsed_stories_cache[story_name]

        if character_id not in parsed_story.characters:
            return jsonify({"error": "Character not found"}), 404

        # Get or create conversation history
        history_key = f"{story_name}:{checkpoint_index}:{character_id}"
        history = conversation_histories.get(history_key, [])

        checkpoint = parsed_story.checkpoints[checkpoint_index]
        memory_bank = build_memory_bank(parsed_story, character_id, checkpoint_index)

        agent = CharacterAgent(
            base_state=parsed_story.characters[character_id],
            memory_bank=memory_bank,
            checkpoint=checkpoint,
            llm_client=create_llm_client(
                api_key=api_key,
                model=model,
                temperature=temperature,
            ),
            history=history.copy(),
        )

        response = agent.respond(message)
        conversation_histories[history_key] = agent.history

        character_name = parsed_story.characters[character_id].name

        return jsonify({
            "success": True,
            "response": response,
            "character_name": character_name,
            "history": [
                {"inner_voice": iv, "response": resp, "character_name": character_name}
                for iv, resp in agent.history
            ]
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/clear-history", methods=["POST"])
def clear_history():
    data = flask_request.json
    story_name = data.get("story_name")
    character_id = data.get("character_id")
    checkpoint_index = data.get("checkpoint_index", 0)
    
    history_key = f"{story_name}:{checkpoint_index}:{character_id}"
    conversation_histories[history_key] = []
    
    return jsonify({"success": True})


@app.route("/api/checkpoint-info", methods=["POST"])
def get_checkpoint_info():
    data = flask_request.json
    story_name = data.get("story_name")
    checkpoint_index = data.get("checkpoint_index", 0)
    character_id = data.get("character_id")
    
    if story_name not in parsed_stories_cache:
        return jsonify({"error": "Story not loaded"}), 400
    
    parsed_story = parsed_stories_cache[story_name]
    checkpoint = parsed_story.checkpoints[checkpoint_index]
    
    # Get conversation history for this selection
    history_key = f"{story_name}:{checkpoint_index}:{character_id}"
    history = conversation_histories.get(history_key, [])
    
    character_name = parsed_story.characters[character_id].name if character_id else ""
    
    return jsonify({
        "summary": checkpoint.summary,
        "index": checkpoint.index,
        "history": [
            {"inner_voice": iv, "response": resp, "character_name": character_name}
            for iv, resp in history
        ]
    })


@app.route("/api/debug-story", methods=["POST"])
def debug_story():
    """Return the full parsed story data for debugging purposes."""
    data = flask_request.json
    story_name = data.get("story_name")
    
    if not story_name:
        return jsonify({"error": "Story name required"}), 400
    
    if story_name not in parsed_stories_cache:
        return jsonify({"error": "Story not loaded. Please load the story first."}), 400
    
    parsed_story = parsed_stories_cache[story_name]
    
    # Convert to a serializable format
    debug_data = {
        "word_increment": parsed_story.word_increment,
        "characters": {
            cid: asdict(char)
            for cid, char in parsed_story.characters.items()
        },
        "checkpoints": [
            asdict(cp) for cp in parsed_story.checkpoints
        ],
        "total_checkpoints": len(parsed_story.checkpoints),
        "total_characters": len(parsed_story.characters),
    }
    
    return jsonify({
        "success": True,
        "story_name": story_name,
        "parsed_story": debug_data
    })


def _segment_to_dict(segment: StorySegment) -> dict:
    """Convert a StorySegment to a JSON-serializable dict."""
    result = {
        "segment_type": segment.segment_type,
        "content": segment.content,
    }
    if segment.dialogue:
        result["dialogue"] = [
            {
                "speaker_id": t.speaker_id,
                "speaker_name": t.speaker_name,
                "message": t.message,
            }
            for t in segment.dialogue
        ]
    if segment.event_id:
        result["event_id"] = segment.event_id
    if segment.action_label:
        result["action_label"] = segment.action_label
    if segment.focal_character:
        result["focal_character"] = segment.focal_character
    if segment.location:
        result["location"] = segment.location
    if segment.colocated_characters:
        result["colocated_characters"] = segment.colocated_characters
    return result


@app.route("/api/simulation/start", methods=["POST"])
def start_simulation():
    """Initialize a new simulation at a checkpoint."""
    data = flask_request.json
    story_name = data.get("story_name")
    checkpoint_index = data.get("checkpoint_index", 0)
    model = data.get("model", "gpt-4o-mini")
    temperature = data.get("temperature", 0.7)
    max_turns = data.get("max_turns", 20)
    provider = _detect_provider(model)
    api_key = _api_key_for_provider(provider, data.get("api_key"))

    if not api_key:
        return jsonify({"error": f"API key required for {provider}"}), 400

    if story_name not in parsed_stories_cache:
        return jsonify({"error": "Story not loaded. Please load the story first."}), 400

    parsed_story = parsed_stories_cache[story_name]

    if checkpoint_index < 0 or checkpoint_index >= len(parsed_story.checkpoints):
        return jsonify({"error": "Invalid checkpoint index"}), 400

    # Create LLM client with higher temperature for creative simulation
    llm_client = create_llm_client(
        api_key=api_key,
        model=model,
        temperature=temperature,
    )

    # Create world controller
    controller = WorldController(
        parsed_story=parsed_story,
        checkpoint_index=checkpoint_index,
        llm_client=llm_client,
        max_turns=max_turns,
    )

    # Store simulation
    sim_key = f"{story_name}:{checkpoint_index}"
    active_simulations[sim_key] = controller

    state = controller.get_state()
    checkpoint = parsed_story.checkpoints[checkpoint_index]

    return jsonify({
        "success": True,
        "simulation_key": sim_key,
        "checkpoint_summary": checkpoint.summary,
        "state": {
            "turn_count": state.turn_count,
            "is_complete": state.is_complete,
            "active_characters": [
                {"id": cid, "name": parsed_story.characters[cid].name}
                for cid in state.active_characters
            ],
            "story_segments": [_segment_to_dict(s) for s in state.story_segments],
        }
    })


@app.route("/api/simulation/step", methods=["POST"])
def simulation_step():
    """Execute one simulation step."""
    data = flask_request.json
    sim_key = data.get("simulation_key")

    if not sim_key or sim_key not in active_simulations:
        return jsonify({"error": "No active simulation. Start a simulation first."}), 400

    controller = active_simulations[sim_key]

    if controller.is_complete:
        return jsonify({
            "success": True,
            "is_complete": True,
            "segment": None,
            "message": "Simulation already complete."
        })

    # Run one step
    try:
        segment = controller.step()
    except Exception as e:
        return jsonify({"error": f"Simulation step failed: {e}"}), 500

    state = controller.get_state()

    return jsonify({
        "success": True,
        "is_complete": state.is_complete,
        "segment": _segment_to_dict(segment),
        "state": {
            "turn_count": state.turn_count,
        }
    })


@app.route("/api/simulation/run", methods=["POST"])
def simulation_run():
    """Run multiple simulation steps."""
    data = flask_request.json
    sim_key = data.get("simulation_key")
    num_steps = data.get("num_steps", 5)

    if not sim_key or sim_key not in active_simulations:
        return jsonify({"error": "No active simulation. Start a simulation first."}), 400

    controller = active_simulations[sim_key]
    new_segments = []

    for _ in range(num_steps):
        if controller.is_complete:
            break
        try:
            segment = controller.step()
        except Exception as e:
            return jsonify({"error": f"Simulation step failed: {e}"}), 500
        new_segments.append(_segment_to_dict(segment))

    state = controller.get_state()

    return jsonify({
        "success": True,
        "is_complete": state.is_complete,
        "segments": new_segments,
        "state": {
            "turn_count": state.turn_count,
            "story_segments": [_segment_to_dict(s) for s in state.story_segments],
        }
    })


@app.route("/api/simulation/state", methods=["POST"])
def simulation_state():
    """Get current simulation state."""
    data = flask_request.json
    sim_key = data.get("simulation_key")

    if not sim_key or sim_key not in active_simulations:
        return jsonify({"error": "No active simulation."}), 400

    controller = active_simulations[sim_key]
    state = controller.get_state()
    parsed_story = controller.parsed_story

    return jsonify({
        "success": True,
        "state": {
            "checkpoint_index": state.checkpoint_index,
            "turn_count": state.turn_count,
            "is_complete": state.is_complete,
            "active_characters": [
                {"id": cid, "name": parsed_story.characters[cid].name}
                for cid in state.active_characters
            ],
            "story_segments": [_segment_to_dict(s) for s in state.story_segments],
        }
    })


@app.route("/api/simulation/reset", methods=["POST"])
def simulation_reset():
    """Reset/clear an active simulation."""
    data = flask_request.json
    sim_key = data.get("simulation_key")

    if sim_key and sim_key in active_simulations:
        del active_simulations[sim_key]

    return jsonify({"success": True})


# =====================================================================
#  Parallel / Story-Tree endpoints
# =====================================================================

@app.route("/api/simulation/parallel/start", methods=["POST"])
def parallel_start():
    """Start N independent simulations from the same checkpoint."""
    data = flask_request.json
    story_name = data.get("story_name")
    checkpoint_index = data.get("checkpoint_index", 0)
    num_simulations = data.get("num_simulations", 4)
    model = data.get("model", "gpt-4o-mini")
    temperature = data.get("temperature", 0.8)
    max_turns = data.get("max_turns", 10)
    provider = _detect_provider(model)
    api_key = _api_key_for_provider(provider, data.get("api_key"))

    if not api_key:
        return jsonify({"error": f"API key required for {provider}"}), 400

    if story_name not in parsed_stories_cache:
        return jsonify({"error": "Story not loaded. Please load the story first."}), 400

    parsed_story = parsed_stories_cache[story_name]

    if checkpoint_index < 0 or checkpoint_index >= len(parsed_story.checkpoints):
        return jsonify({"error": "Invalid checkpoint index"}), 400

    batch_id = str(uuid.uuid4())
    sim_keys = []
    sim_infos = []

    for i in range(num_simulations):
        llm_client = create_llm_client(
            api_key=api_key,
            model=model,
            temperature=temperature,
        )
        controller = WorldController(
            parsed_story=parsed_story,
            checkpoint_index=checkpoint_index,
            llm_client=llm_client,
            max_turns=max_turns,
        )
        sim_key = f"batch:{batch_id}:{i}"
        active_simulations[sim_key] = controller
        sim_keys.append(sim_key)
        sim_infos.append({
            "simulation_key": sim_key,
            "index": i,
        })

    checkpoint = parsed_story.checkpoints[checkpoint_index]
    batch_simulations[batch_id] = {
        "simulation_keys": sim_keys,
        "story_name": story_name,
        "checkpoint_index": checkpoint_index,
        "checkpoint_summary": checkpoint.summary,
        "api_key": api_key,
        "model": model,
    }

    return jsonify({
        "success": True,
        "batch_id": batch_id,
        "simulations": sim_infos,
        "checkpoint_summary": checkpoint.summary,
        "num_simulations": num_simulations,
    })


@app.route("/api/simulation/parallel/step", methods=["POST"])
def parallel_step():
    """Execute one step for a specific simulation within a batch."""
    data = flask_request.json
    sim_key = data.get("simulation_key")

    if not sim_key or sim_key not in active_simulations:
        return jsonify({"error": "Simulation not found."}), 400

    controller = active_simulations[sim_key]

    if controller.is_complete:
        return jsonify({
            "success": True,
            "is_complete": True,
            "turn_count": controller.turn_count,
            "segment": None,
        })

    try:
        segment = controller.step()
        state = controller.get_state()

        return jsonify({
            "success": True,
            "is_complete": state.is_complete,
            "turn_count": state.turn_count,
            "segment": _segment_to_dict(segment),
        })
    except Exception as e:
        return jsonify({"error": f"Step failed: {str(e)}"}), 500


@app.route("/api/simulation/parallel/run-all", methods=["POST"])
def parallel_run_all():
    """Run all simulations in a batch to completion."""
    data = flask_request.json
    batch_id = data.get("batch_id")

    if not batch_id or batch_id not in batch_simulations:
        return jsonify({"error": "Batch not found."}), 400

    batch = batch_simulations[batch_id]
    results = []

    for sim_key in batch["simulation_keys"]:
        controller = active_simulations.get(sim_key)
        if not controller:
            continue

        # Run simulation to completion
        segments = []
        consecutive_errors = 0
        max_consecutive_errors = 5
        while not controller.is_complete:
            try:
                segment = controller.step()
                segments.append(_segment_to_dict(segment))
                consecutive_errors = 0
            except Exception:
                import traceback
                traceback.print_exc()
                consecutive_errors += 1
                if consecutive_errors >= max_consecutive_errors:
                    try:
                        end_seg = controller._end_simulation(
                            f"Simulation terminated after {max_consecutive_errors} consecutive errors."
                        )
                        segments.append(_segment_to_dict(end_seg))
                    except Exception:
                        controller.is_complete = True
                    break

        state = controller.get_state()
        results.append({
            "simulation_key": sim_key,
            "segments": segments,
            "turn_count": state.turn_count,
            "is_complete": state.is_complete,
        })

    return jsonify({
        "success": True,
        "batch_id": batch_id,
        "results": results,
    })


def _build_branch_analysis_prompt(checkpoint_summary: str, simulations: list) -> str:
    """Build the prompt for LLM to analyze and cluster simulation branches."""
    prompt = f"""You are analyzing multiple story simulation rollouts that all started from the same checkpoint. Your task is to identify common plot branches and create a tree structure showing how the stories diverged.

STARTING POINT (Checkpoint Summary):
{checkpoint_summary}

NUMBER OF SIMULATIONS: {len(simulations)}
(Valid simulation indices are 0 through {len(simulations) - 1}.)

SIMULATION ROLLOUTS:
"""
    for i, sim in enumerate(simulations):
        prompt += f"\n--- SIMULATION {i} (index {i}) ---\n"
        for seg in sim["segments"]:
            if seg["segment_type"] == "dialogue" and seg.get("dialogue"):
                for turn in seg["dialogue"]:
                    prompt += f'{turn["speaker_name"]}: "{turn["message"]}"\n'
            elif seg.get("content"):
                prompt += f"[{seg['segment_type'].upper()}] {seg['content']}\n"
        prompt += "\n"

    prompt += "\n" + _build_branch_analysis_task(len(simulations))

    return prompt


def _build_branch_analysis_task(num_simulations: int) -> str:
    """Return the task / instructions portion of the branch-analysis prompt."""
    max_idx = num_simulations - 1
    return f"""TASK: Analyze these simulations in two stages.

STAGE 1 — INDIVIDUAL SUMMARIES
First, write a 1-2 sentence factual summary for EACH simulation (what actually
happens in that specific rollout). Only mention events that actually appear in
the simulation text above. Do NOT assume events from one simulation happened in
another.

STAGE 2 — TREE CONSTRUCTION
Using your per-simulation summaries, identify where the simulations diverge and
build a tree.

Return your analysis as a JSON object with this EXACT structure:
{{
    "simulation_summaries": [
        "Simulation 0: brief factual summary",
        "Simulation 1: brief factual summary"
    ],
    "tree": {{
        "label": "Starting Point",
        "description": "One sentence describing the starting situation",
        "children": [
            {{
                "label": "Branch Label (e.g., 'Character chose confrontation')",
                "description": "One or two short sentences describing what happens in this branch — grounded in the simulation text",
                "simulations": [0, 2],
                "children": []
            }}
        ]
    }},
    "summary": "Overall analysis of the story possibilities",
    "key_decision_points": ["Decision 1", "Decision 2"]
}}

Important:
- There are exactly {num_simulations} simulations, with indices 0 through {max_idx}. Do NOT use any index outside this range.
- Each leaf node MUST have a non-empty "simulations" array containing only valid 0-indexed simulation indices
- Every simulation index (0 to {max_idx}) must appear in exactly one leaf node — no more, no less
- Do NOT invent or hallucinate extra simulations beyond index {max_idx}
- Only create a branch if at least one simulation actually follows that path
- Branch descriptions MUST match what actually happened in the assigned simulations — do NOT attribute events from one simulation to another
- If all simulations follow a similar path, it is fine to have only 1 child — do NOT force branches
- Create meaningful labels that capture the essence of each branch
- Labels should be evocative and short (2-4 words)
- Descriptions must be concise: 1-2 short sentences maximum — no long prose
- Maximum tree depth of 3 levels

Return ONLY the JSON object, no other text."""


@app.route("/api/simulation/parallel/analyze", methods=["POST"])
def parallel_analyze():
    """Analyze completed parallel simulations and build a divergence tree.

    Requires simulations to have been run first (via run-all or step).
    Analyzes the full story text produced by each simulation.
    """
    data = flask_request.json
    batch_id = data.get("batch_id")

    if not batch_id or batch_id not in batch_simulations:
        return jsonify({"error": "Batch not found."}), 400

    batch = batch_simulations[batch_id]
    story_name = batch["story_name"]
    parsed_story = parsed_stories_cache.get(story_name)
    if not parsed_story:
        return jsonify({"error": "Story no longer loaded."}), 400

    # Collect full simulation results
    sim_details = []
    for i, sim_key in enumerate(batch["simulation_keys"]):
        controller = active_simulations.get(sim_key)
        if not controller:
            continue
        segments = controller.story_segments
        sim_details.append({
            "index": i,
            "simulation_key": sim_key,
            "segments": [_segment_to_dict(s) for s in segments],
            "turn_count": controller.turn_count,
            "is_complete": controller.is_complete,
        })

    if not sim_details:
        return jsonify({"error": "No simulation results found."}), 400

    checkpoint_summary = batch.get("checkpoint_summary", "")
    if not checkpoint_summary:
        checkpoint = parsed_story.checkpoints[batch["checkpoint_index"]]
        checkpoint_summary = checkpoint.summary

    # Build analysis prompt from full story text
    analysis_prompt = _build_branch_analysis_prompt(checkpoint_summary, sim_details)

    # Get an LLM client for analysis
    model = batch.get("model", "gpt-4o-mini")
    provider = _detect_provider(model)
    api_key = _api_key_for_provider(provider, batch.get("api_key"))

    if not api_key:
        return jsonify({"error": f"API key required for {provider} analysis."}), 400

    llm_client = create_llm_client(
        api_key=api_key,
        model=model,
        temperature=0.3,
        max_tokens=8192,  # Analysis needs room for the full JSON tree
    )

    try:
        raw = llm_client.complete(analysis_prompt).strip()
    except Exception as e:
        print(f"[Analysis] LLM call failed: {e}")
        return jsonify({"error": f"LLM call failed during analysis: {e}"}), 500

    print(f"[Analysis] Raw LLM response ({len(raw)} chars):\n{raw[:500]}...")

    # Parse analysis JSON — strip markdown code fences if present
    import re
    cleaned = raw
    fence_match = re.search(r"```(?:json)?\s*\n?(.*?)```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    try:
        analysis = json.loads(cleaned)
    except json.JSONDecodeError as e1:
        print(f"[Analysis] Direct JSON parse failed: {e1}")
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                analysis = json.loads(match.group(0))
            except json.JSONDecodeError:
                analysis = {
                    "summary": "Analysis could not be parsed. Please try again.",
                    "key_decision_points": [],
                    "tree": None,
                }
        else:
            analysis = {
                "summary": "Analysis could not be parsed. Please try again.",
                "key_decision_points": [],
                "tree": None,
            }

    # Post-process: strip invalid simulation indices and prune empty branches
    num_sims = len(sim_details)
    if analysis.get("tree"):
        _strip_invalid_sim_indices(analysis["tree"], num_sims)
        analysis["tree"] = _prune_empty_branches(analysis["tree"])

    return jsonify({
        "success": True,
        "analysis": analysis,
        "simulations": sim_details,
        "checkpoint_summary": checkpoint_summary,
    })


def _strip_invalid_sim_indices(node: dict, num_simulations: int) -> None:
    """Recursively remove simulation indices that are out of range."""
    if not node:
        return
    if "simulations" in node:
        node["simulations"] = [
            i for i in node["simulations"]
            if isinstance(i, int) and 0 <= i < num_simulations
        ]
    for child in node.get("children", []):
        _strip_invalid_sim_indices(child, num_simulations)


def _prune_empty_branches(node: dict) -> dict:
    """Recursively remove branches that have no simulations in any descendant."""
    if not node:
        return node

    children = node.get("children", [])
    if children:
        # Recursively prune children first
        pruned = [_prune_empty_branches(c) for c in children]
        # Keep only children that have simulations (leaf) or still have children
        pruned = [c for c in pruned if c and (_node_has_simulations(c))]
        node["children"] = pruned

    return node


def _node_has_simulations(node: dict) -> bool:
    """Return True if this node or any descendant has a non-empty simulations list."""
    if node.get("simulations"):
        return True
    for child in node.get("children", []):
        if _node_has_simulations(child):
            return True
    return False


@app.route("/api/simulation/parallel/reset", methods=["POST"])
def parallel_reset():
    """Clean up all simulations in a batch."""
    data = flask_request.json
    batch_id = data.get("batch_id")

    if batch_id and batch_id in batch_simulations:
        batch = batch_simulations[batch_id]
        for sim_key in batch["simulation_keys"]:
            active_simulations.pop(sim_key, None)
        del batch_simulations[batch_id]

    return jsonify({"success": True})


if __name__ == "__main__":
    app.run(debug=True, port=5001)
