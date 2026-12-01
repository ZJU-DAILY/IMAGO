# IMAGO: An Intent-Adaptive Multimodal Graph Memory System for Agents

Multimodal agents need long-term memory of user preferences and experiences for personalized assistance. Existing multimodal memory methods typically use uniform similarity retrieval over loosely linked dialogue and images, so plausible matches can still omit related background or specific cross-session facts. We present IMAGO, an intent-adaptive multimodal graph memory system. It organizes memory around a multimodal graph, augmented with episodic hyperedges and image decomposition trees. Based on query intent, it selects community-level, fact-level, or combined retrieval. For community-level retrieval, IMAGO applies query-guided attention to local features and performs cross-modal and semantic–structural fusion. It then identifies a connected community to retrieve associated memories as background. For fact-level retrieval, IMAGO maps query entities consistently across episodes via joint hypergraph matching. Using the matched entities as seeds, it runs query-guided personalized propagation on the graph to retrieve specific facts. We demonstrate IMAGO through interactive tasks, showing its effectiveness in enabling personalized multimodal interactions.

---

## Repository Structure

```text
.
├── src/
│   ├── mira_mem/        # Core IMAGO memory store, extraction, retrieval, insights, CLI & web bridge
│   │   └── _vendor/     # Bundled Long-CLIP-B model & BPE tokenizer
│   ├── echo/            # ECHO multimodal community search (training & inference)
│   ├── hsgm/            # C++17 / pybind11 SAHC sub-hypergraph matching kernel (mira_mem._hsgm)
│   └── baselines/       # Unified baseline adapters, local OpenAI-compatible gateway & job runners
├── frontend/            # Next.js 15 + React 19 + Tailwind CSS interactive web console
├── third_party/         # Pinned baseline submodules (SimpleMem, MMA, M2A, VisualMem)
├── requirements.txt     # Python dependencies for IMAGO and the main environment
├── .gitmodules          # Git submodule definitions
└── LICENSE              # MIT License
```

---

## Prerequisites

- **Python**: `>= 3.12`
- **GPU**: NVIDIA CUDA-capable GPU (recommended `>= 12 GB` free VRAM)
- **C++ Toolchain**: C++17-compatible compiler (`g++` / `clang++`) 
- **Node.js**: `>= 18.18` and `npm`

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/ZJU-DAILY/IMAGO.git && cd IMAGO
```

If you would like to run the baselines, add `--recurse-submodules`.

### 2. Install backend dependencies

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

### 3. Build the sub-hypergraph matcher

Compile the native pybind11 extension in `src/hsgm/` directly into `src/mira_mem/`:

```bash
EXT_SUFFIX=$(.venv/bin/python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
PYBIND_INC=$(.venv/bin/python -m pybind11 --includes)

c++ -O3 -shared -std=c++17 -fPIC -Wno-unknown-pragmas $PYBIND_INC -Isrc/hsgm/include src/hsgm/python/binding.cc src/hsgm/src/hypergraph.cc src/hsgm/src/matcher.cc -o "src/mira_mem/_hsgm${EXT_SUFFIX}"
```

### 4. Install frontend dependencies

```bash
cd frontend && npm install
```

---

## Configuration & Model Assets

### 1. LLM & Embedding API (`llm.json` and `llm-models/`)

Create `llm.json` in the repository root for the default vision-capable OpenAI-compatible chat model and text embedding endpoint:

```json
{
  "name": "Default Model",
  "model": "gpt-6.1-sol",
  "base-url": "https://api.openai.com/v1",
  "api-key": "YOUR_API_KEY",
  "vision": true,
  "json-mode": true,
  "thinking": false
}
```

To enable runtime backbone LLM switching in the web console, place additional JSON config files in `llm-models/<model-id>.json` using the same schema.

### 2. Local Model Checkpoints

Download the required checkpoints from their official repositories and place them under `models/`:

- `models/SAM3/sam3.pt` — [SAM3](https://huggingface.co/facebook/sam3) for multi-granularity image region segmentation.
- `models/LongCLIP-B/longclip-B.pt` — [Long-CLIP-B](https://huggingface.co/BeichenZhang/LongCLIP-B) weights.
- `models/ECHO/memgallery-full20-v1/` — Trained ECHO community-search checkpoint directory (default path in `src/echo/__init__.py`; trained via [Train ECHO Community Search](#3-train-echo-community-search)).
- `models/Qwen3-VL-Embedding-8B/` *(optional)* — [Unified 4096-d multimodal embedding model](https://huggingface.co/Qwen/Qwen3-VL-Embedding-8B) when `embedding_backend="qwen3-vl"` is configured in `Settings` (`src/mira_mem/config.py`).

---

## Start Using the Memory

### 1. Launch the Web Console

```bash
cd frontend && npm run build && npm run start -- --port 3000
```

Open `http://localhost:3000` in your browser to use the system.

### 2. Run via CLI (`mira_mem.cli`)

```bash
# Full benchmark: construct memory across all turns, then evaluate all scenario QA
PYTHONPATH=src .venv/bin/python -u -m mira_mem.cli benchmark --scenario <SCENARIO_NAME> --output runs/<RUN_NAME>

# Construct memory
PYTHONPATH=src .venv/bin/python -u -m mira_mem.cli replay --scenario <SCENARIO_NAME> --output runs/<RUN_NAME>

# Evaluate QA on an already constructed memory
PYTHONPATH=src .venv/bin/python -u -m mira_mem.cli evaluate --scenario <SCENARIO_NAME> --output runs/<RUN_NAME>

# Ask a single question (add --persist to append the exchange to memory)
PYTHONPATH=src .venv/bin/python -m mira_mem.cli ask --output runs/<RUN_NAME> --question "Help me plan our family tea this weekend."
```

### 3. Train ECHO Community Search

To train an ECHO checkpoint from constructed memories (`<MEMORY_ROOT>/<scenario>/memory.sqlite3`):

```bash
# 1. Generate labeled community-search training queries
PYTHONPATH=src .venv/bin/python -m echo label --memory runs/<MEMORY_ROOT> --out runs/echo_data/labels.jsonl

# 2. Extract SAHC's seed entities using IMAGO's query planner
PYTHONPATH=src .venv/bin/python -m echo seeds --memory runs/<MEMORY_ROOT> --labels runs/echo_data/labels.jsonl --out runs/echo_data/seeds --scenario <SCENARIO_NAME>

# 3. Train the dual-track MoE model and save checkpoint
PYTHONPATH=src .venv/bin/python -m echo train --memory runs/<MEMORY_ROOT> --labels runs/echo_data/labels.jsonl --seeds runs/echo_data/seeds --out models/ECHO/<CHECKPOINT_NAME> --val <VAL_SCENARIO_1>,<VAL_SCENARIO_2> 
```

### 4. Optional: Baseline Comparison Adapters (`src/baselines/`)

The console supports side-by-side comparison with four multimodal memory baselines using pinned submodules under `third_party/`:

- **Omni-SimpleMem** (`src/baselines/omni.py`, `third_party/SimpleMem`): Runs in the main `.venv` and shares IMAGO's configured chat and embedding models.
- **MMA** (`src/baselines/mma.py`, `third_party/MMA`), **M2A** (`src/baselines/m2a.py`, `third_party/M2A`), and **VisualMem** (`src/baselines/visualmem.py`, `third_party/VisualMem` + `third_party/MemOS`): Because these upstream frameworks have mutually incompatible dependency pins, install each in its own virtual environment under `.venvs/mma`, `.venvs/m2a`, and `.venvs/visualmem` (plus PostgreSQL with `pgvector` under `.venvs/memos-pg` and `runs/console-memories/memos/memos.env` for MemOS). `src/baselines/services.py` starts the local OpenAI-compatible model gateway (`127.0.0.1:8721`) and MemOS server (`127.0.0.1:8731`) on demand.

---

## License & Acknowledgments

This repository is released under the [MIT License](LICENSE). IMAGO builds upon and interfaces with open-source components including **SAM3** [[1]](https://arxiv.org/abs/2511.16719), **Long-CLIP** [[2]](https://arxiv.org/abs/2403.15378), **ECHO** [[3]](https://doi.org/10.1145/3770855.3817876), and pinned baseline submodules (**Omni-SimpleMem** [[4]](https://arxiv.org/abs/2604.01007), **MMA** [[5]](https://arxiv.org/abs/2602.16493), **M2A** [[6]](https://arxiv.org/abs/2602.07624), **VisualMem** [[7]](https://arxiv.org/abs/2605.28806), and **MemOS** [[8]](https://arxiv.org/abs/2507.03724)).
