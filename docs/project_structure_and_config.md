# Project Structure and GPT-2 Small Configuration Guide

This document defines the responsibilities of every directory in **GPT-2 Reproduction Lab** and explains the mathematical and architectural role of every field in `configs/gpt2_small.json`.

---

## 1. Directory Structure Reference

Every directory in `gpt2-reproduction-lab/` has a single, well-defined responsibility so the repository stays clean, modular, and easy to inspect as the implementation grows.

| Directory | Purpose | What Belongs Here | What Does Not Belong Here |
| --- | --- | --- | --- |
| `configs/` | Declarative model and experiment configurations | JSON hyperparameter files such as `gpt2_small.json` | Executable code, secrets, or binary artifacts |
| `src/gpt2/` | Root installable Python package for the reproduction | Package exports, high-level model assembly (later tasks), config dataclasses | Scratch scripts, notebooks, or unit tests |
| `src/gpt2/layers/` | Reusable neural network building blocks | LayerNorm, GELU, token/positional embeddings, causal self-attention, MLP, Transformer block (later tasks) | Training loops, CLI entrypoints, or dataset loaders |
| `src/gpt2/training/` | Optimization and training infrastructure | Loss functions, AdamW setup, learning-rate schedules, mini-batch training utilities (later tasks) | Core inference-only layer definitions |
| `src/gpt2/utils/` | Shared supporting utilities | Config loading/validation helpers, deterministic seeding, tensor shape & parity diagnostics | Heavy model architecture classes |
| `tests/` | Automated verification suite | Unit tests for config invariants, individual layers, numerical parity, and KV-cache equivalence | Large binary fixtures or downloaded weights |
| `experiments/` | Structured research logs and ablation records | Experiment specs, lightweight Markdown/JSON metric summaries, parity reports | Raw checkpoint binaries (ignored via `.gitignore`) |
| `notebooks/` | Interactive exploration and cloud GPU runners | Educational derivation notebooks and Google Colab / Kaggle GPU execution notebooks | Production library modules (import from `src/gpt2/` instead) |
| `docs/` | Long-form technical documentation | Architecture specifications, math derivations, weight-mapping tables, parity notes | Executable source code |
| `scripts/` | Standalone command-line entrypoints | Checkpoint inspection/conversion scripts, parity verification runners, text generation CLIs | Reusable library internals (keep those in `src/gpt2/`) |
| `checkpoints/` | Local storage for downloaded or saved model weights | Pretrained GPT-2 checkpoints and locally saved state dicts (Git-ignored except `.gitkeep`) | Source code or tracked repository files |

---

## 2. GPT-2 Small Configuration Reference (`configs/gpt2_small.json`)

The canonical GPT-2 Small (124M) specification lives in `configs/gpt2_small.json`:

```json
{
  "vocab_size": 50257,
  "context_length": 1024,
  "embedding_dim": 768,
  "num_layers": 12,
  "num_heads": 12,
  "head_dim": 64,
  "mlp_dim": 3072,
  "dropout": 0.1,
  "layer_norm_epsilon": 0.00001
}
```

### Field-by-Field Specification

| Field | GPT-2 Small Value | Type | Architectural & Mathematical Meaning |
| --- | --- | --- | --- |
| `vocab_size` | `50257` | `int` | Total number of discrete tokens in GPT-2's byte-level BPE vocabulary: 256 raw byte tokens + 50,000 learned BPE merges + 1 special `<\|endoftext\|>` token. Defines the row count of the token embedding matrix $W_e \in \mathbb{R}^{50257 \times 768}$ and the output vocabulary projection (weight-tied with $W_e^\top$). |
| `context_length` | `1024` | `int` | Maximum sequence length $T_{\max}$ (in tokens) the model can attend over in a single forward pass. Defines the row count of the learned absolute positional embedding table $W_p \in \mathbb{R}^{1024 \times 768}$ and the upper bound of the causal attention mask. |
| `embedding_dim` | `768` | `int` | Width of the residual stream ($d_{\text{model}}$). Every token representation entering and leaving each Transformer block is a vector in $\mathbb{R}^{768}$. |
| `num_layers` | `12` | `int` | Number of stacked pre-LayerNorm Transformer decoder blocks ($L$). Each block applies masked multi-head self-attention followed by a position-wise feed-forward MLP, each wrapped in a residual connection. |
| `num_heads` | `12` | `int` | Number of parallel attention heads ($H$) inside each causal self-attention layer. Multiple heads allow the model to attend simultaneously to distinct syntactic and semantic subspaces. |
| `head_dim` | `64` | `int` | Feature dimension per attention head ($d_k = d_v$). Scaled dot-product attention scales query-key inner products by $1 / \sqrt{d_k} = 1 / 8$ before the causal mask and softmax. Must satisfy `embedding_dim == num_heads * head_dim`. |
| `mlp_dim` | `3072` | `int` | Hidden width ($d_{\text{ff}}$) of the two-layer position-wise feed-forward network (MLP) inside each Transformer block. In GPT-2, the MLP expands the residual stream by a factor of 4 (`768 -> 3072`), applies GELU nonlinearity, and projects back (`3072 -> 768`). Must satisfy `mlp_dim == 4 * embedding_dim`. |
| `dropout` | `0.1` | `float` | Dropout probability $p \in [0, 1)$ applied to embedding sums, attention weights, and residual sublayer outputs during training to reduce overfitting. Disabled (`eval` mode) during deterministic inference and numerical parity checks. |
| `layer_norm_epsilon` | `0.00001` ($10^{-5}$) | `float` | Small positive constant $\varepsilon$ added to the feature variance inside Layer Normalization, $\frac{x - \mu}{\sqrt{\sigma^2 + \varepsilon}} \odot \gamma + \beta$, to prevent division by zero and preserve numerical parity with the original GPT-2 implementation. |

---

## 3. Structural Invariants & Exact Parameter Count

Two key dimensional invariants are enforced automatically by `tests/test_config.py`:

1. **Multi-head partitioning invariant**:
   $$\text{embedding\_dim} = \text{num\_heads} \times \text{head\_dim} \quad (768 = 12 \times 64)$$
2. **Feed-forward expansion invariant**:
   $$\text{mlp\_dim} = 4 \times \text{embedding\_dim} \quad (3072 = 4 \times 768)$$

From these configuration values alone, we can analytically predict the exact parameter count of GPT-2 Small (using weight tying between the token embedding matrix and the language-modeling head):

| Component | Formula | Parameter Count |
| --- | --- | ---: |
| Token Embeddings ($W_e$) | $50{,}257 \times 768$ | `38,597,376` |
| Positional Embeddings ($W_p$) | $1{,}024 \times 768$ | `786,432` |
| Per Block — Pre-Attention LayerNorm | $768 + 768$ | `1,536` |
| Per Block — Causal Self-Attention (QKV + Out proj, with biases) | $(768 \times 2{,}304 + 2{,}304) + (768 \times 768 + 768)$ | `2,362,368` |
| Per Block — Pre-MLP LayerNorm | $768 + 768$ | `1,536` |
| Per Block — Feed-Forward MLP (Up + Down proj, with biases) | $(768 \times 3{,}072 + 3{,}072) + (3{,}072 \times 768 + 768)$ | `4,722,432` |
| **Subtotal per Transformer Block** | | `7,087,872` |
| **All 12 Transformer Blocks** | $12 \times 7{,}087{,}872$ | `85,054,464` |
| Final LayerNorm | $768 + 768$ | `1,536` |
| Output LM Head | Weight-tied to $W_e^\top$ | `0` |
| **Total GPT-2 Small Parameters** | | **`124,439,808`** |

---

## 4. CPU-First Memory & Execution Considerations

- **Weight memory in FP32**: $124{,}439{,}808 \times 4\text{ bytes} = 497{,}759{,}232\text{ bytes} \approx 474.7\text{ MiB}$.
- **Local parity feasibility**: Loading both our implementation and a reference implementation side-by-side in FP32 requires roughly ~1 GiB for weights plus modest activation memory for short test prompts—well within a 16 GB RAM CPU-only Windows laptop.
- **No CUDA coupling**: All configurations and code remain device-agnostic so unit tests and parity checks run deterministically on CPU locally and scale to Colab/Kaggle GPUs without code rewrites.
