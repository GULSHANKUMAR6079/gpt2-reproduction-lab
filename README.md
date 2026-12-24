# GPT-2 Reproduction Lab

An educational, research-oriented project to independently implement **GPT-2 Small (124M parameters)** from absolute scratch, verify every architectural and mathematical component, load the original pretrained checkpoint, validate numerical parity against a trusted reference implementation, and implement autoregressive generation with KV caching.

---

## Project Status

**Current Stage: Task 1 — Project Initialization**

- Clean, modular repository layout established.
- Canonical GPT-2 Small configuration defined in `configs/gpt2_small.json`.
- Directory layout and configuration reference documented in `docs/project_structure_and_config.md`.
- Minimal configuration validation tests added in `tests/test_config.py`.
- Model layers, attention, embeddings, Transformer blocks, and checkpoint downloads are intentionally deferred to subsequent tasks.

---

## Target Environment & Hardware Philosophy

This repository is designed for **CPU-first local development** on Windows (e.g., 16 GB RAM, integrated graphics) without any CUDA-specific configuration:

- **Local CPU development**: Authoring clean modules, verifying tensor shapes and mathematical derivations, running unit tests, and validating FP32 forward-pass parity (GPT-2 Small's ~124.44M FP32 weights occupy ~475 MiB in RAM).
- **Cloud GPU offloading (`notebooks/`)**: Longer training runs, ablations, or profiling benchmarks can be executed cleanly on free Google Colab or Kaggle GPUs using the same modular `src/gpt2/` codebase.

---

## Directory Structure

```text
gpt2-reproduction-lab/
├── configs/                 # Model and experiment hyperparameter specifications (JSON)
│   └── gpt2_small.json      # Canonical GPT-2 Small (124M) architectural hyperparameters
├── src/
│   └── gpt2/                # Core Python package for the GPT-2 implementation
│       ├── layers/          # Atomic neural layers (LayerNorm, Attention, MLP, Embeddings)
│       ├── training/        # Training loop, loss, optimizer, and LR schedule utilities
│       └── utils/           # Configuration loading, seeding, and numerical helpers
├── tests/                   # Unit and numerical-parity test suite
│   └── test_config.py       # Validation tests for configs/gpt2_small.json
├── experiments/             # Reproducible experiment configs, notes, and lightweight metrics
├── notebooks/               # Interactive study notebooks and Colab/Kaggle GPU runners
├── docs/                    # Architecture specs, math derivations, and design documentation
│   └── project_structure_and_config.md
├── scripts/                 # Standalone CLI scripts (checkpoint conversion, parity, generation)
├── checkpoints/             # Local storage for downloaded/saved weights (Git-ignored)
├── requirements.txt         # Minimal, CPU-safe project dependencies
├── .gitignore               # Ignores caches, virtualenvs, and binary checkpoints
└── README.md                # Project overview and usage guide
```

For a complete explanation of every directory and every field in `configs/gpt2_small.json`, see [`docs/project_structure_and_config.md`](docs/project_structure_and_config.md).

---

## Quick Start

### 1. Create a Virtual Environment (Windows PowerShell)

```powershell
cd "d:\GPT 2\gpt2-reproduction-lab"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Install Lightweight Initialization Dependencies

```powershell
python -m pip install -r requirements.txt
```

> **Note:** Task 1 tests use only Python's standard library (`unittest`, `json`, `pathlib`) and also run cleanly under `pytest`. Heavier ML libraries are intentionally commented out in `requirements.txt` until needed in later tasks.

### 3. Run the Configuration Tests

Using Python's built-in test runner (no third-party packages required):

```powershell
python -m unittest discover -s tests -v
```

Or using `pytest` (if installed):

```powershell
python -m pytest -v
```

---

## Planned Research Roadmap

1. **Task 1 — Project Initialization** *(current)*: Directory structure, GPT-2 Small config, documentation, config validation tests, Git setup.
2. **Core Architectural Primitives**: Token/positional embeddings, LayerNorm, GELU, causal multi-head self-attention, MLP block, Transformer decoder block.
3. **Full GPT-2 Model Assembly**: Weight tying, causal masking, forward pass, and exact parameter count verification (124,439,808 parameters).
4. **Pretrained Checkpoint Loading & Parity**: Mapping original OpenAI/Hugging Face GPT-2 Small weights into our implementation and verifying logit parity on CPU.
5. **Autoregressive Generation & KV Caching**: Greedy/top-k/top-p sampling and incremental Key-Value caching with strict equivalence tests against uncached decoding.
