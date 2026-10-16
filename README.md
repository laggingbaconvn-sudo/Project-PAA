# Project PPA: Autonomous Personal Companion & Neuromorphic Memory Engine (WIP, not done yet)

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)

[![Architecture](https://img.shields.io/badge/Architecture-Hierarchical_Graph_Memory-brightgreen.svg)](#architecture)

> **Project PPA** is a next-generation autonomous AI companion architecture designed to move beyond passive, reactive chatbots. By combining a **100M Gatekeeper SLM**, an **8-Axis Recurrent Emotion Engine**, **Graph-based Hierarchical Memory Vaults**, and **Competitive Programming Shortest-Path Optimization**, PPA continuously adapts and deliberately overfits to a single user's unique personality and circadian rhythm.

---

## 🌟 Key Architecture & Innovations

```text
       ┌────────────────────────────────────────────────────────┐
       │                   CHRONOS SENSOR                       │
       │     (Real-time Clock + Schedule + Circadian Rhythm)    │
       └──────────────────────────┬─────────────────────────────┘
                                  ▼
 ┌──────────────┐     ┌───────────────────────┐     ┌──────────────────────┐
 │     USER     │ ──> │   GATEKEEPER (100M)   │ ──> │ MAIN AGENT (Reason)  │
 └──────────────┘     │ - Real-time context   │     └──────────┬───────────┘
                      │ - Dynamic Tree Router │                │
                      │ - Softmax (n+1)       │                ▼
                      └───────────┬───────────┘     ┌──────────────────────┐
                                  │                 │     EMOTION & ACT    │
                                  ▼                 │ (Profits Feedback)   │
                   ┌─────────────────────────────┐  └──────────────────────┘
                   │     THE 4 MEMORY VAULTS     │
                   │ [User] [Knowledge]          │
                   │ [Environment] [Self]        │
                   └──────────────┬──────────────┘
                                  │
                                  ▼
                   ┌─────────────────────────────┐
                   │   4-PHASE GRAPH OPTIMIZER   │
                   │ - Shortest Path (Dijkstra)  │
                   │ - Ebbinghaus Decay (5m)     │
                   │ - Dynamic Shortcut Pruning  │
                   └─────────────────────────────┘
```

---

### 1. The 4 Memory Vaults (Hierarchical Graph Storage)
Instead of a flat, noisy vector store, memories are organized into four dedicated domains:
- **`User` (The Sanctuary):** Dedicated exclusively to the primary user's profile, habits, history, and inside jokes. Used for single-user overfitting without external pollution.
- **`Knowledge`:** Objective facts, documentation, code snippets, and skills acquired over time.
- **`Environment`:** A contact ledger and encyclopedia of the outside world (friends, acquaintances, public figures, social media contacts).
- **`Self`:** The agent's evolving persona, internal reflection logs, mistakes made, and lessons learned.

#### Deterministic Addressing Convention:
Each memory node is saved with strict, human-readable coordinates:
```text
[Domain_Path] + [Characteristic_Key] + [Sequential_ID]
Example: env_people_crush_linh_00001.json
```

---

### 2. 100M Gatekeeper (Chronos & Dynamic Tree Router)
- **Temporal Context Awareness:** Every turn is grounded in real calendar time, schedule deadlines, and the user's circadian rhythm.
- **Dynamic Tree Growing:** Semantically matches inputs to existing folders. If no close semantic match exists, it autonomously creates a new categorical branch.
- **Cross-link Generation (Shortcuts):** Automatically binds memories with cross-references across domains via semantic symlinks.

---

### 3. Ebbinghaus Forgetting Curve & Decay Dynamics
- **Adaptive Memory Coefficient ($\lambda \in [0.0, 1.0]$):**
  - `λ = 0.0` (**Incognito Mode**): Immediate memory decay for private/sensitive sessions.
  - `0.0 < λ < 1.0` (**Normal Mode**): Natural forgetting curve; frequently accessed nodes gain non-linear retention momentum.
  - `λ = 1.0` (**Sponge / Deep Study Mode**): Decay disabled; all ingested facts are permanently retained.
- **Immutable Anchors (`Importance = -1000`):** Core identity facts (name, immutable traits) never decay.
- **Periodic Sleep Consolidation (Every 5 Minutes):** Background cleanup routine that purges decayed nodes and triggers structural graph defragmentation.

---

### 4. Single-User Overfitting via $(n + 1)$ Softmax
To model true empathy and deep companionship, PPA intentionally overfits to its user:
$$P = \text{Softmax}([z_1, z_2, \dots, z_n, z_{\text{NOTHING}}])$$
- **$n$ user-specific logits:** Track topics, quirks, emotional responses, and recurring habits.
- **$z_{\text{NOTHING}}$ logit:** Represents silence, uncertainty, or the user taking no action.
- When prediction confidence is low or feedback is negative, $z_{\text{NOTHING}}$ swells (up to 70%+), gracefully preventing hallucinations and intrusive behavior.

---

### 5. Dual Motivation System (`Profits` vs. `Profit`)
- **`Profits` (External / User-Facing):** Reflects user satisfaction and mutual alignment. Directly scales the confidence of active predictions and dampens the `NOTHING` logit.
- **`Profit` (Internal Survival & Self-Worth):** An autonomous drive loop governed by an independent observer SLM. Enforces civility and online manners, driving the agent to be genuinely valuable.

---

### 6. 8-Axis Recurrent Emotion Engine
PPA features a mathematically grounded 8-axis emotion state vector:
$$\mathbf{E}_t = \tanh\left(\alpha \mathbf{E}_{t-1} + (1 - \alpha)(\mathbf{W} \mathbf{x}_t) + \mathbf{B}\right)$$

| Axis | Name | Range | Description |
| :---: | :---: | :---: | :--- |
| **V** | Valence / Mood | -100 .. +100 | Good mood $\leftrightarrow$ Bad mood |
| **T** | Trust | -100 .. +100 | Deep trust $\leftrightarrow$ Distrustful |
| **C** | Calmness | -100 .. +100 | Serene $\leftrightarrow$ Agitated / Tense |
| **D** | Dominance | -100 .. +100 | Assertive $\leftrightarrow$ Submissive |
| **Ts**| Tease | -100 .. +100 | Playful $\leftrightarrow$ Dead serious |
| **P** | Possessiveness | -100 .. +100 | Attached $\leftrightarrow$ Detached |
| **En**| Energy | -100 .. +100 | High energy $\leftrightarrow$ Fatigued |
| **G** | Guilt | -100 .. +100 | Remorseful $\leftrightarrow$ At ease |

---

## 📂 Project Structure

```text
ProjectPPA/
├── README.md
├── .gitignore
├── run.bat
├── server.py                 # FastAPI / Local backend server
├── ms_prompt.txt             # Primary persona & system instructions
├── memory_vault/             # Hierarchical 4-Vault Memory Graph
│   ├── user/                 # Single-user private memories
│   ├── knowledge/            # General knowledge & skills
│   ├── environment/          # Outside social graph
│   └── self/                 # Persona reflection & growth logs
├── core/
│   ├── emotionfunc.py        # 8-axis recurrent state emotion engine
│   ├── engine.py             # Chatbot orchestrator & model wrappers
│   ├── outputs.py            # Response parsing & JSON extraction
│   └── tts.py                # Local TTS (Piper / Vietnamese-English)
├── personalities/            # Persona configuration & emotion baselines
├── voices/                   # ONNX TTS voice models
├── web/                      # Lightweight Web UI interface
└── models/                   # Local GGUF models (git-ignored)
```

---

## 🚀 Quickstart

### Prerequisites
- Python 3.10 or higher
- NVIDIA GPU with CUDA recommended for local GGUF inference (CPU supported)

### Installation
```bash
# Clone the repository
git clone https://github.com/<your-username>/ProjectPPA.git
cd ProjectPPA

# Install dependencies
pip install -r requirements.txt
```

### Running the Assistant
```bash
# Double-click or execute run.bat
./run.bat
```
Then open your browser at `http://localhost:8000` to start chatting with your autonomous agent!

---

## 📜 License
Distributed under the **MIT License**. See `LICENSE` for details.
