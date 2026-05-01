# StoryTree

StoryTree is a Flask web application that turns any plain-text story into an interactive literary experience. It uses LLMs to parse a story into characters and checkpoints, then lets you either **chat with characters in character** or **run autonomous multi-character simulations** that branch into divergent story trees.

## Features

- **Interactive character chat** — Pick any character and any story checkpoint, then hold a conversation with them. The character knows only what they would know up to that point in the story.
- **Autonomous simulation** — Run an AI-driven simulation from a chosen checkpoint. Characters decide their own actions (talk, travel, act, reflect) in a round-robin turn structure and interact through generated dialogue and narrative prose.
- **Story Tree (parallel branches)** — Launch N independent simulations from the same checkpoint, run them all to completion, then use an LLM to cluster and visualize how the stories diverged into a tree of narrative branches.
- **Multi-provider LLM support** — Works with OpenAI (`gpt-*`), Anthropic (`claude-*`), and Google (`gemini-*`) models. The provider is auto-detected from the model name.
- **Prose style imitation** — Extracts the source story's narrative voice, tone, vocabulary, and example dialogue; all generated text tries to match that style.
- **Parse caching** — Parsed stories are saved as `.json` cache files next to the source text and reused on subsequent loads (invalidated automatically when the source file changes).
- **Narrative trope engine** — A probabilistic catalog of literary tropes (storms, hidden discoveries, messengers, deadlines, etc.) can be injected during simulation to create organic variation across branches.

## Architecture

```
StoryTree/
├── web_app.py            # Flask app and all API routes
├── story_parser.py       # LLM-driven story parsing (characters, checkpoints, prose style)
├── character_agent.py    # Per-character LLM agent (chat + action decision)
├── world_controller.py   # Simulation orchestrator (turns, locations, memory propagation)
├── memory_bank.py        # Per-character rolling memory
├── narrative_events.py   # Probabilistic narrative trope catalog
├── story_artifacts/      # Place .txt story files here
├── static/
│   ├── app.js            # Frontend JavaScript
│   └── styles.css        # Stylesheet
└── templates/
    └── index.html        # Main UI
```

### How parsing works

When you load a story, `story_parser.py` makes several LLM calls (some in parallel via `ThreadPoolExecutor`):

1. **Character detection** — Identifies main characters and assigns `snake_case` IDs.
2. **Base state extraction** — Builds a spoiler-free profile for each character: persona, voice, motivations, boundaries, initial public facts, and behavioral guidance.
3. **Prose style extraction** — Captures narrative voice, tone, vocabulary level, sentence structure, prose techniques, and verbatim example dialogue per character.
4. **Checkpoint summaries** — Splits the story by word count (configurable; default 250 words/checkpoint) and generates a summary + per-character memory updates + character locations for each chunk. Checkpoint processing runs in parallel.

The resulting `ParsedStory` object is serialized to a cache file (`.{filename}.wpc{N}.cache.json`) alongside the source text.

### How simulation works

`WorldController` orchestrates a simulation from a chosen checkpoint:

- Characters start with memories from all checkpoints **before** the current one (so divergence is free from the chosen point).
- Each turn, a focal character is picked round-robin. They receive a situational summary (location, nearby vs. separated characters, recent events) and choose an action: `talk`, `travel`, `act`, or `reflect`.
- **Dialogue** exchanges run between co-located characters, with persistent conversation logs per character pair.
- After each dialogue, the World Controller evaluates the exchange and propagates relevant memories to participants and bystanders.
- **Travel** deterministically updates the character's location, then generates a travel narrative.
- **Reflect** generates inner thoughts and extracts 1–3 durable memory entries from them.
- Deaths detected in generated prose automatically remove characters from the round-robin and notify surviving characters' memory banks.
- A `TropeTracker` probabilistically injects narrative tropes each turn, respecting per-trope cooldowns, incompatibility rules, phase weights, and a global cap per simulation.

### Story Tree mode

`/api/simulation/parallel/start` creates N independent `WorldController` instances from the same checkpoint. After running them all to completion (`/api/simulation/parallel/run-all`), `/api/simulation/parallel/analyze` sends the full prose of all simulations to an LLM with a structured prompt that:

1. Summarizes each simulation individually.
2. Identifies divergence points and constructs a JSON tree (max depth 3) where each leaf node cites which simulation indices follow that branch.

The backend post-processes the tree to strip invalid indices and prune empty branches.

## Setup

### Prerequisites

- Python 3.11+ (developed on 3.14)
- API key for at least one supported provider (OpenAI, Anthropic, or Google)

### Installation

```bash
# Clone the repo and enter the directory
git clone <repo-url>
cd StoryTree

# Create a virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# Install dependencies
pip install flask
```

> The app uses only Python's standard library plus Flask. No other packages are required.

### Configuration

Create a `.env` file in the project root. Add the keys for whichever providers you want to use:

```
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
GOOGLE_API_KEY=AIza...
```

Keys can also be entered directly in the web UI's Settings panel without a `.env` file.

### Adding stories

Drop any `.txt` file into `story_artifacts/`. The filename appears in the story selector. Several stories are included as examples (`gift_of_the_magi.txt`, `tell_tale_heart.txt`, `white_nights.txt`, etc.).

### Running the app

```bash
python web_app.py
```

The server starts on `http://localhost:5001`. Open it in a browser.

## Usage

### Chat mode

1. Select a story from the sidebar and click **Load Story**. The first load parses the story via LLM (takes 10–60 seconds depending on length and model). Subsequent loads are instant from cache.
2. Use the **Checkpoint** slider to pick a point in the story.
3. Select a **Character** from the dropdown.
4. Type a message in the chat input and press Enter or click Send.

The character responds in-character, knowing only what they would know at the selected checkpoint.

### Simulation mode

1. Load a story.
2. Select the **Simulate** tab.
3. Choose a starting checkpoint.
4. Click **Start Simulation**, then **Step** (one turn at a time) or **Run** (multiple turns).

The simulation panel shows narrative prose, dialogue exchanges, travel beats, and reflection segments as they are generated.

### Story Tree mode

1. Load a story.
2. Select the **Story Tree** tab.
3. Choose a starting checkpoint and the number of parallel branches (e.g. 4).
4. Click **Generate Tree**. This runs all simulations and then analyzes their divergence.
5. The resulting tree visualization shows how the story forked, which simulations followed which branch, and a summary of each branch.

## Settings

| Setting | Default | Description |
|---|---|---|
| Model | `gpt-4.1` | Any model name supported by OpenAI, Anthropic, or Google. Provider is auto-detected from the prefix. |
| Temperature | `0.3` | Controls randomness. Lower = more consistent; higher = more creative. Simulations default to `0.7–0.8`. |
| Words per Checkpoint | `250` | How many words each checkpoint covers. Smaller = more granular checkpoints; larger = fewer, broader ones. Changing this invalidates the cache for that story. |

## API Reference

All endpoints accept and return JSON.

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/load-story` | Parse or load from cache a story file |
| `GET` | `/api/stories` | List available story files |
| `POST` | `/api/chat` | Send a message to a character at a checkpoint |
| `POST` | `/api/clear-history` | Reset conversation history for a character/checkpoint |
| `POST` | `/api/checkpoint-info` | Get checkpoint summary and conversation history |
| `POST` | `/api/debug-story` | Return the full parsed story data |
| `POST` | `/api/simulation/start` | Initialize a single simulation |
| `POST` | `/api/simulation/step` | Execute one simulation step |
| `POST` | `/api/simulation/run` | Execute multiple simulation steps |
| `POST` | `/api/simulation/state` | Get current simulation state |
| `POST` | `/api/simulation/reset` | Clear a simulation |
| `POST` | `/api/simulation/parallel/start` | Start N parallel simulations from one checkpoint |
| `POST` | `/api/simulation/parallel/step` | Step one simulation in a batch |
| `POST` | `/api/simulation/parallel/run-all` | Run all simulations in a batch to completion |
| `POST` | `/api/simulation/parallel/analyze` | Analyze completed simulations into a story tree |
| `POST` | `/api/simulation/parallel/reset` | Clean up a batch |

## Notes

- Parsing a story for the first time makes several LLM calls proportional to the number of checkpoints. A 5,000-word story at 250 words/checkpoint = ~20 checkpoint calls plus 3 setup calls.
- Parse results are cached as hidden files (e.g. `.gift_of_the_magi.txt.wpc250.cache.json`) in `story_artifacts/`. Delete a cache file or click **Re-parse** in the UI to force a fresh parse.
- The simulation's `max_turns` parameter (default 20 for single simulations, 10 for parallel branches) caps how long a simulation runs before it writes a closing paragraph.
- LLM clients implement exponential back-off with up to 5 retries on rate-limit and server errors.
