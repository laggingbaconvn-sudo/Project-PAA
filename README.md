# Project PAA (v0.9) (WIP)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Status: v0.9](https://img.shields.io/badge/Status-v0.9_Pre--v1-orange.svg)](#current-status--whats-next)

**Project PAA** is a local-first autonomous AI companion built around simulating the human brain (how we remember something, forget something, and how we find those memories) at its core.

Instead of treating every conversation as a stateless chat log or dumping everything into a flat vector store, we separate reasoning, feature extraction, memory linking, and storage so the assistant can remember, connect, decay, study from the web (by browsing), and forget, on purpose.

---

## Core Architecture (4-Tier)

```text
ProjectPAA/
├── cli.py / server.py / run.bat / PAA.cmd   # Entry points
├── tier1_orchestrators/                     # HTTP/SSE server, CLI, background scheduler
├── tier2_domain_logic/                      # Core engines & domain rules
│   ├── chat/                                # Slash command tree & flow-control router
│   ├── engines/                             # Local GGUF, Cloud APIs, TTS, Browser, Personas
│   ├── linking/                             # LinkTaker graph & cluster dynamics
│   ├── memory/                              # 4-Vault storage, dual indexers, retriever, decay, gatekeeper
│   └── training/                            # Dataset generation & SLM training scripts
├── tier3_libraries/                         # Pure utilities (atomic I/O, math, security, text, logging)
└── tier4_storage/                           # Runtime data (memory, chats, prompts, models, voices, web, keys)
```

*(Legacy compatibility shims `core/`, `LinkingEngine/`, and `MemoryModule/` remain at root for backward-compatible imports.)*

---

## How It Works

### 1. SLM Feature Extractor & `[REFLECT]`
- Every response from the assistant begins with a hidden `[REFLECT]...[/REFLECT]` block—containing summaries, entities, and dates (formatted as `DD-MM-YYYY` in English)—before the actual content is presented to the user. This serves not only to help Small Language Models (SLMs) better understand the prompt but also to facilitate the operation of the "gatekeeper" mechanism.
- The **SLM Feature Extractor** (the "gatekeeper") processes interactions in the background; it converts raw summaries into standardized feature tags and stores this information in the appropriate memory vault, all without impacting conversational latency. We recommend using a CPU or NPU for this task; however, if the system has sufficient VRAM, a GPU would be the optimal choice.

### 2. 4 Memory Vaults + Dual Indexers
Information is stored as flat JSON nodes across four distinct domains within the `tier4_storage/memory/` directory:
- **`user`** — User profiles, habits, preferences, and personal context. (Helps the Assistant better understand you.)
- **`knowledge`** — Objective facts, technical notes, and accumulated knowledge. (Instead of requiring the Assistant to memorize vast amounts of information, we externalize this knowledge and retrieve it only when necessary.)
- **`environment`** — Context regarding the external world (people, places, events).
- **`self`** — The Assistant’s own logs and self-observations (stored in a dedicated index space via `self_indexer`, separate from the `external_indexer`). (This feature ensures that switching between models does not disrupt the way the Assistant interacts with you.) (Note: This feature is currently unavailable due to concerns regarding high token consumption, which could negatively impact the user experience—and potentially cause the tokens you’ve just purchased to vanish entirely after only a few turns; I mean, seriously, what were you expecting?)

### 3. LinkTaker & The Ebbinghaus Memory Decay Mechanism
- **LinkTaker** (`tier2_domain_logic/linking/link_taker.py`) builds and maintains `cluster_links` between related nodes. This process involves a two-stage self-formation mechanism, the sharing or borrowing of nodes across clusters, the application of "attention decay," and shortcut optimization (facilitated by `graph_optimizer.py`).
- **DecayEngine** (`tier2_domain_logic/memory/decay_engine.py`) periodically reviews and removes nodes that are outdated or no longer in use, based on the Ebbinghaus forgetting curve. Conversely, information or memories that are accessed frequently are reinforced and strengthened.
(These features are currently being updated to improve memory retention and information retrieval capabilities.)

### 4. Multi-Engine Support, Voice, and Web UI
- **Engines**: Run local GGUF models (via `llama-cpp`) or switch between 5 cloud API providers (`gemini`, `openai`, `huggingface`, `grok`, `qwen`) directly within the interface. API keys are stored locally in the file `tier4_storage/api_keys/keys.txt`.
- **Voice**: Utilizes local neural network-based text-to-speech (TTS) technology via Piper (located in the `tier4_storage/voices/` directory).
- **Web UI** (`tier4_storage/web/index.html`): Features flexible identifiers (`{{Name_}}`, `{{User}}`), a settings window with 5 tabs, personality cards, manual renaming, bulk deletion, and a **"Lazy Draft Sessions"** mechanism—when *New Chat* is selected, the system does not immediately create an empty file; instead, it only does so once the first message is sent. The chat title is then automatically generated based on the draft content or via the language model (LLM).

(With these features, we aim to provide an experience akin to a dedicated application rather than just a standard webpage. Regarding the engines, we currently support a limited number of API providers as we are still in the development phase; we plan to add more API options in the future to offer users greater flexibility. Furthermore, we have placed a strong emphasis on creating a user-friendly design.)

### 5. Autonomous Tools & Slash Commands
- **Memory Recall**: `[RECALL: query="...", vault="..."]`
- **Web Search**: `[SEARCH: query="...", range="once"|"all"]` — retrieves and cleanses content from public websites (`browser_channel.py`) as unverified evidence, kept entirely separate from long-term memory.
- **Autonomous Loop**: `[/NEXT/]["<goal>"]` allows the model to integrate tool-derived results into a subsequent turn before generating a final response.
- **Inline Slash Commands** (`tier2_domain_logic/chat/`):
- `/time` (`;`, `{exact = true}`, `clockset <duration>`) via `TrustedClock`.
- `/file temp`, `/file push <path>`, `/file edit <path>`, `/file replace <path>` (version v0.9 allows access to general file paths while blocking `Windows` and `System32` directories; future updates will refine rules for these directories and introduce a command hierarchy to help you manage your Assistant more effectively).

---



## Quick Start Guide

### System Requirements
- Python 3.10 or higher
- Local GGUF models placed in the `tier4_storage/models/` directory, and/or cloud API keys configured via the web interface (or the `tier4_storage/api_keys/keys.txt` file).

### How to Run
```bash
# Quick launch on Windows
run.bat

# Or run via the command-line interface (CLI)
python cli.py start
```

Open `http://127.0.0.1:8787` in your web browser. Technically, it should open automatically, but you might want to double-check just to be sure.

---

## Current Status (v0.9) & Next Steps

Version v0.9 has established the core 4-tier system, the Web UI, the slash command engine, and the SLM (Small Language Model) feature extraction pipeline; however, this is **not yet version v1**. Key tasks planned for the near future include:
- **Post-training tuning**: Optimizing memory usage, improving gate accuracy, and refining the workflow for task/stream orchestration.
- **Studying Mode**: Enabling the LLM to evaluate the reliability of information sources and summarize web content before passing the data to the SLM feature extractor.
- **Hybrid Forget mechanism**: Combining SLM feature lookups with the TF-IDF ranking algorithm to thoroughly remove specific memories. Regarding future updates, we plan to make the following improvements:
- **Knowledge storage**: Developing more efficient methods for storing knowledge; we are currently exploring various solutions for this.
- **Focus selection**: At present, the process of selecting which memories to focus on is somewhat random; we intend to standardize this procedure and are considering several new approaches.
- **Enhanced User Interface (UI)**: The current interface is not as user-friendly as we would like; we aim to create a more intuitive and functional design.
- **Application (App)**: Rather than relying on a web-based interface—which is not yet fully optimized—we are considering the development of a dedicated application to provide a superior user experience.

---

## Requirements
**Storage**: Approximately 10–12 GB

**GPU**: Whether you are using an API or running a model locally (on-device), we recommend using an RTX-series GPU rather than a GTX-series one. Any amount of VRAM is acceptable (though if running locally, it must be greater than 0 — seriously, are you really expecting an integrated Intel GPU to handle this?).

**Model (optional)**: We strongly recommend models with over 2 billion parameters (2B+), capable of a processing speed of approximately 15 tokens per second (tps). Alternatively, you may choose to use an API.

**CPU**: A standard configuration is sufficient.

**RAM**: 16 GB of RAM is recommended to ensure other tasks run smoothly.

## License

Copyright © 2026 laggingbaconvn-sudo.
Licensed under the **Apache License 2.0**. See [LICENSE](LICENSE) for details.


### Author sayin' something

Honestly, working on this project has been a blast. Even though it shares some vibes with Hermes and isn't at OpenClaw's level yet, the features that truly set it apart are on the way.

Not gonna lie, this is still a heavy WIP, so you'll probably run into a few bugs along the way. Some mechanics took a lot of math and tuning, and I had to temporarily disable a few features to keep things from breaking on your end—I'm actively working on bringing them all back smoothly. Did you expect a v0.9 pre-release to do everything flawlessly? Poor you, never gonna happen until v1 (just kidding).

*(Btw, there's no "Buy Me a Coffee" link yet—it'll show up right down here soon :/)*

My vibe is pretty chill, so you won't find a 100% dead-serious corporate README here—just enough real info to get you started ;)

A few heads-up before you dive in:
1. **The UI:** Right now, the interface is a bit rough around the edges and you might not love the theme either. We're actively overhauling it.
2. **WIP Bugs:** Expect some rough spots. That's literally why we use Git—to track what's breaking and fix it step by step.
3. **Not Hermes or OpenClaw (Yet):** It's still early, but big architectural differences are coming. Hope you stick around until that day arrives.

Thanks for visiting—and maybe give it a spin.
