# MiniLLaMA: High-Performance Character-Level LLaMA Transformer

MiniLLaMA is an engineered, modular, character-level implementation of the modern LLaMA architecture trained on the Tiny Shakespeare dataset. It faithfully incorporates the state-of-the-art architectural advancements powering modern open-weight LLMs (such as LLaMA 2/3 and Mistral), including **Grouped Query Attention (GQA)**, **Rotary Position Embeddings (RoPE)**, **Root Mean Square Normalization (RMSNorm)**, **SwiGLU activation**, **weight tying**, and an autoregressive **Key-Value (KV) Cache** with verified numerical correctness and measured generation speedup.

---

## Table of Contents
1. [Executive Summary & Key Metrics](#1-executive-summary--key-metrics)
2. [Verified Model Specifications](#2-verified-model-specifications)
3. [Parameter Count & Tensor Breakdown](#3-parameter-count--tensor-breakdown)
4. [Dataset & Character-Level Tokenizer](#4-dataset--character-level-tokenizer)
5. [Architectural Deep Dive](#5-architectural-deep-dive)
   - [RMSNorm (Root Mean Square Normalization)](#rmsnorm-root-mean-square-normalization)
   - [Rotary Position Embeddings (RoPE)](#rotary-position-embeddings-rope)
   - [Grouped Query Attention (GQA) & Compact Caching](#grouped-query-attention-gqa--compact-caching)
   - [SwiGLU Feed-Forward Network](#swiglu-feed-forward-network)
   - [Weight Tying](#weight-tying)
   - [Residual Stream & Layer Stacking](#residual-stream--layer-stacking)
6. [The Complete Training & Learning Process](#6-the-complete-training--learning-process)
   - [What "Learning" Means (Weights vs. Architecture)](#what-learning-means-weights-vs-architecture)
   - [Weight Initialization](#weight-initialization)
   - [Input Sequence & Shifted Target Formulation](#input-sequence--shifted-target-formulation)
   - [Batching & Parallelism](#batching--parallelism)
   - [Forward Pass & Tensor Dataflow](#forward-pass--tensor-dataflow)
   - [Logits vs. Probabilities & Softmax](#logits-vs-probabilities--softmax)
   - [Cross-Entropy Loss Across All 16,384 Tokens](#cross-entropy-loss-across-all-16384-tokens)
   - [Backpropagation & PyTorch Autograd Graph](#backpropagation--pytorch-autograd-graph)
   - [Gradients & Vector Calculus](#gradients--vector-calculus)
   - [Gradient Clipping (Max Norm = 1.0)](#gradient-clipping-max-norm--10)
   - [AdamW Optimizer & Decoupled Weight Decay](#adamw-optimizer--decoupled-weight-decay)
   - [Gradient Zeroing (`optimizer.zero_grad`)](#gradient-zeroing-optimizerzero_grad)
   - [The Parameter Update (`optimizer.step`)](#the-parameter-update-optimizerstep)
   - [Training Loop Master Dataflow](#training-loop-master-dataflow)
7. [Training History, Loss Dynamics & Empirical Results](#7-training-history-loss-dynamics--empirical-results)
   - [Loss Convergence Table](#loss-convergence-table)
   - [Loss Curves](#loss-curves)
   - [Overfitting Analysis](#overfitting-analysis)
   - [Next-Character Accuracy (54.80%)](#next-character-accuracy-5480)
   - [Perplexity (4.60)](#perplexity-460)
   - [Training Throughput & Hardware Performance](#training-throughput--hardware-performance)
8. [Autoregressive Inference & KV Cache System](#8-autoregressive-inference--kv-cache-system)
   - [Complexity Analysis: $\mathcal{O}(T^2)$ vs. $\mathcal{O}(T)$](#complexity-analysis-mathcalot2-vs-mathcalot)
   - [Prefill Phase vs. Decode Phase](#prefill-phase-vs-decode-phase)
   - [Compact KV Cache Storage (2 Heads vs. 8 Heads)](#compact-kv-cache-storage-2-heads-vs-8-heads)
   - [RoPE Offset Handling in Cached Attention](#rope-offset-handling-in-cached-attention)
   - [Context Window Boundary Management](#context-window-boundary-management)
   - [Numerical Correctness Verification](#numerical-correctness-verification)
9. [Decoding Strategies & Qualitative Outputs](#9-decoding-strategies--qualitative-outputs)
   - [Greedy Decoding](#greedy-decoding)
   - [Temperature Sampling](#temperature-sampling)
   - [Top-K Filtering](#top-k-filtering)
   - [Shakespeare Generation Samples Across Temperatures](#shakespeare-generation-samples-across-temperatures)
10. [Inference Benchmarks & Measured Speedups](#10-inference-benchmarks--measured-speedups)
    - [KV Cache vs. Non-Cached Generation](#kv-cache-vs-non-cached-generation)
    - [Forward-Pass Latency vs. Context Length](#forward-pass-latency-vs-context-length)
11. [Checkpointing & Resumable Training](#11-checkpointing--resumable-training)
12. [Codebase Architecture & File-by-File Reference](#12-codebase-architecture--file-by-file-reference)
13. [Installation, Testing & CLI Usage](#13-installation-testing--cli-usage)
14. [Interview Mastery & Mental Model Reference](#14-interview-mastery--mental-model-reference)

---

## 1. Executive Summary & Key Metrics

MiniLLaMA is designed as an educational and engineering benchmark demonstrating modern LLM primitives on a character-level task. Despite having only **2.76M parameters**, it achieves high character prediction accuracy and fast generation speeds through efficient architectural design.

| Dimension | Primary Metric | Details |
|---|---|---|
| **Model Size** | **2,763,264 parameters** | 100% trainable; 11.05 MB in FP32 weights |
| **Validation Loss** | **1.5224 (best) / 1.5259 (eval)** | Achieved at step 500 (evaluated over 50 batches) |
| **Perplexity** | **4.60** | Reduced from initial $\approx 47.92$ ($e^{3.8696}$) |
| **Next-Char Accuracy** | **54.80%** | Top-1 accuracy over 65 character classes |
| **KV Cache Speedup** | **1.46x faster** | 56.96 tok/s $\to$ **83.40 tok/s** (17.55 ms/tok $\to$ 11.99 ms/tok) |
| **KV Cache Accuracy** | **$3.57 \times 10^{-7}$ max diff** | Numerically indistinguishable from full quadratic forward pass |
| **Training Throughput**| $\mathbf{\approx 76,000\text{ tokens/sec}}$ | Ran 502 steps (8.22M tokens) in $\approx 1.8$ minutes on Apple Silicon MPS |
| **Checkpoint** | `MiniLLaMA_best.pt` (**31.71 MB**) | Full state: weights, optimizer momentum/variance, step, RNG |

---

## 2. Verified Model Specifications

MiniLLaMA adopts the architectural conventions established in modern LLMs:

```
Token IDs X ∈ ℤ^(B × T)
       │
       ▼
Token Embedding Table [65 × 256] ─── (Tied to LM Head Output)
       │
       ▼  Activations A_0 ∈ ℝ^(B × T × 256)
┌────────────────────────────────────────────────────────┐
│  TRANSFORMER BLOCK (Repeated × 4 Layers)               │
│                                                        │
│  Residual Input ──────────────────────────────────┐    │
│    │                                              │    │
│    ▼                                              │    │
│  RMSNorm [256]                                    │    │
│    │                                              │    │
│    ▼                                              │    │
│  Grouped Query Attention (GQA)                    │    │
│    • Q Proj: [256 → 256] (8 heads × 32 dim)       │    │
│    • K Proj: [256 → 64]  (2 heads × 32 dim)       │    │
│    • V Proj: [256 → 64]  (2 heads × 32 dim)       │    │
│    • Rotary Position Embeddings (RoPE)            │    │
│    • Autoregressive KV Cache (Compact 2 heads)    │    │
│    • Scaled Dot-Product Attention + Causal Mask   │    │
│    • Output Projection: [256 → 256]               │    │
│    │                                              │    │
│    ▼                                              │    │
│  (+) Residual Addition ◄──────────────────────────┘    │
│    │                                                   │
│  Residual Midpoint ───────────────────────────────┐    │
│    │                                              │    │
│    ▼                                              │    │
│  RMSNorm [256]                                    │    │
│    │                                              │    │
│    ▼                                              │    │
│  SwiGLU Feed-Forward Network (FFN)                │    │
│    • Gate Proj: [256 → 680] (SiLU activation)     │    │
│    • Up Proj:   [256 → 680] (Linear activation)   │    │
│    • Elementwise Hadamard Product (Gate ⊙ Up)     │    │
│    • Down Proj: [680 → 256]                       │    │
│    │                                              │    │
│    ▼                                              │    │
│  (+) Residual Addition ◄──────────────────────────┘    │
└──────────────────────────┬─────────────────────────────┘
                           │
                           ▼  Repeats through Layer 1, 2, 3, 4
Final RMSNorm [256]
       │
       ▼
LM Head Linear Projection [256 → 65] (Shares weights with Token Embedding)
       │
       ▼
Logits Z ∈ ℝ^(B × T × 65)
```

### Complete Hyperparameter Reference

| Configuration Key | Value | Description |
|---|---|---|
| `vocab_size` | **65** | All unique characters extracted from Tiny Shakespeare |
| `d_model` | **256** | Hidden embedding and residual stream dimension |
| `n_layers` | **4** | Number of stacked Transformer blocks |
| `n_heads` | **8** | Number of query attention heads ($d_{\text{head}} = 256 / 8 = 32$) |
| `n_kv_heads` | **2** | Number of key/value heads for GQA (Group ratio = 4:1) |
| `ffn_hidden_dim` | **680** | Intermediate hidden dimension for SwiGLU ($\approx \frac{8}{3} d_{\text{model}}$) |
| `max_seq_len` | **256** | Maximum context window length |
| `dropout` | **0.0** | Dropout probability (disabled during training & inference) |
| `norm_eps` | **$10^{-6}$** | Epsilon numerical stabilizer for RMSNorm |
| `rope_base` | **10,000.0** | RoPE geometric base frequency $\theta$ |
| `weight_tying` | **True** | LM Head weight identical to Token Embedding weight |
| `optimizer` | **AdamW** | Adaptive moment estimation with decoupled weight decay |
| `learning_rate` | **$3 \times 10^{-4}$** | Peak learning rate ($0.0003$) |
| `weight_decay` | **0.01** | Decoupled $L_2$ regularization coefficient |
| `batch_size` | **64** | Number of sequences processed in parallel |
| `grad_clip` | **1.0** | Maximum global Euclidean gradient norm |
| `precision` | **FP32** | 32-bit floating point precision |
| `device` | **Apple Silicon MPS** | Metal Performance Shaders backend on macOS |
| `seed` | **1337** | Global pseudo-random number generator seed |

---

## 3. Parameter Count & Tensor Breakdown

MiniLLaMA contains exactly **2,763,264 trainable parameters**. All parameters are stored as FP32 tensors (4 bytes per parameter), taking **11,053,056 bytes ($\approx 11.05\text{ MB}$)** in memory.

### Exact Parameter Inventory

```
┌────────────────────────────────────────────────────────────────────────────┐
│                    MiniLLaMA PARAMETER INVENTORY                           │
├──────────────────────────────────┬─────────────────┬───────────────────────┤
│ Module / Tensor Name             │ Tensor Shape    │ Total Parameters      │
├──────────────────────────────────┼─────────────────┼───────────────────────┤
│ token_emb.weight                 │ [65, 256]       │ 16,640                │
│                                  │                 │                       │
│ Transformer Layers (× 4):        │                 │                       │
│   ├── layers.i.attn_norm.weight  │ [256]           │ 256   (x4 = 1,024)    │
│   ├── layers.i.attention.q_proj  │ [256, 256]      │ 65,536 (x4 = 262,144) │
│   ├── layers.i.attention.k_proj  │ [64, 256]       │ 16,384 (x4 = 65,536)  │
│   ├── layers.i.attention.v_proj  │ [64, 256]       │ 16,384 (x4 = 65,536)  │
│   ├── layers.i.attention.o_proj  │ [256, 256]      │ 65,536 (x4 = 262,144) │
│   ├── layers.i.ffn_norm.weight   │ [256]           │ 256   (x4 = 1,024)    │
│   ├── layers.i.ffn.w_gate        │ [680, 256]      │ 174,080 (x4 = 696,320)│
│   ├── layers.i.ffn.w_up          │ [680, 256]      │ 174,080 (x4 = 696,320)│
│   └── layers.i.ffn.w_down        │ [256, 680]      │ 174,080 (x4 = 696,320)│
│                                  │                 │                       │
│ final_norm.weight                │ [256]           │ 256                   │
│ lm_head.weight (Tied to emb)     │ [65, 256]       │ 0 (Shared memory)     │
├──────────────────────────────────┴─────────────────┴───────────────────────┤
│ Total Unique Trainable Parameters:                 │ 2,763,264             │
└────────────────────────────────────────────────────┴───────────────────────┘
```

*Formula Verification:*
$$\text{Per-Layer Parameters} = 256 + (65536 + 16384 + 16384 + 65536) + 256 + (174080 + 174080 + 174080) = 686,592$$
$$\text{Total Parameters} = 16,640 + (4 \times 686,592) + 256 = 16,640 + 2,746,368 + 256 = \mathbf{2,763,264}$$

---

## 4. Dataset & Character-Level Tokenizer

### The Corpus: Tiny Shakespeare
- **Total Characters:** 1,115,394 characters
- **Training Set (90%):** 1,003,854 characters
- **Validation Set (10%):** 111,540 characters
- **Domain:** Plays, poetry, and stage directions by William Shakespeare (*First Citizen, Coriolanus, Menenius, Romeo, Juliet, etc.*).

### The Tokenizer (`CharTokenizer`)
MiniLLaMA employs a deterministic character-level tokenizer. Rather than relying on subword merges (such as BPE or SentencePiece), character-level modeling maps each unique character directly to a single integer token ID:

```python
DEFAULT_VOCAB = "\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
```

- **Vocabulary Size ($V$):** 65 characters
- **Mapping:**
  - Token ID `0`: `'\n'` (Newline)
  - Token ID `1`: `' '` (Space)
  - Token ID `2`: `'!'`
  - Token ID `10`: `':'`
  - Token ID `13`: `'A'` $\dots$ Token ID `38`: `'Z'`
  - Token ID `39`: `'a'` $\dots$ Token ID `64`: `'z'`
- **Deterministic Encoding:** Characters outside the 65-character vocabulary are omitted during `encode()`, and `decode()` directly reconstructs the UTF-8 string without decode artifacts.

---

## 5. Architectural Deep Dive

### RMSNorm (Root Mean Square Normalization)
LayerNorm enforces zero mean and unit variance:
$$\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \odot \gamma + \beta$$

Zhang & Sennrich (2019) demonstrated that the shift-invariance property ($\mu = 0$) contributes negligible regularization, while the scaling property ($\frac{1}{\text{RMS}}$) provides the numerical stability. **RMSNorm** discards mean-centering and the bias term $\beta$, reducing computation time:

$$\text{RMSNorm}(x) = \frac{x}{\text{RMS}(x)} \odot \gamma = \frac{x}{\sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}} \odot \gamma$$

In MiniLLaMA, $\epsilon = 10^{-6}$, and $\gamma$ is a learnable vector of size $[256]$ initialized to ones (`torch.ones(dim)`).

```
Vector x:  [ 2.0, -1.0, 3.0, -2.0 ]  (dim = 4)
Squares:   [ 4.0,  1.0, 9.0,  4.0 ]
Mean:      (4 + 1 + 9 + 4) / 4 = 4.5
RMS:       sqrt(4.5 + 1e-6) = 2.1213
Normalized: [ 0.9428, -0.4714, 1.4142, -0.9428 ] * gamma
```

---

### Rotary Position Embeddings (RoPE)
Instead of adding absolute positional embeddings ($x = \text{emb} + \text{pos}$), RoPE (Su et al., 2021) encodes positional information by **rotating query and key vectors in complex 2D vector planes**.

Given head dimension $d_k = 32$, the coordinates are split into 16 coordinate pairs $(x_{2i}, x_{2i+1})$. For sequence position $m$, frequencies are precomputed as:
$$\theta_i = 10000^{-2i / d_k}, \quad i \in \{0, 1, \dots, 15\}$$

Each pair is rotated by angle $m \theta_i$:
$$\begin{pmatrix} q_{2i}^{(m)} \\ q_{2i+1}^{(m)} \end{pmatrix} = \begin{pmatrix} \cos(m \theta_i) & -\sin(m \theta_i) \\ \sin(m \theta_i) & \cos(m \theta_i) \end{pmatrix} \begin{pmatrix} q_{2i} \\ q_{2i+1} \end{pmatrix}$$

#### Critical Mathematical Property: Relative Distance
When computing the attention score between query at position $m$ and key at position $n$:
$$\langle \mathbf{R}_m \mathbf{q}, \mathbf{R}_n \mathbf{k} \rangle = \mathbf{q}^T \mathbf{R}_m^T \mathbf{R}_n \mathbf{k} = \mathbf{q}^T \mathbf{R}_{n - m} \mathbf{k}$$

The dot product depends **strictly on the relative displacement $(n - m)$**, not absolute positions.
- RoPE is applied **only to Query ($Q$) and Key ($K$) vectors**, never to Values ($V$).
- Base frequency: $\theta = 10,000.0$.
- Precomputed buffers: `rope_cos` and `rope_sin` of shape `[256, 16]`.

---

### Grouped Query Attention (GQA) & Compact Caching
Standard Multi-Head Attention (MHA) creates an identical number of Query, Key, and Value heads ($H_Q = H_{KV} = 8$). During autoregressive generation, reading 8 KV heads from memory for every single generated token creates a memory-bandwidth bottleneck.

MiniLLaMA implements **Grouped Query Attention (GQA)**:
- **Query Heads ($H_Q$):** 8 heads (head dimension = 32, total = 256)
- **Key/Value Heads ($H_{KV}$):** 2 heads (head dimension = 32, total = 64)
- **Group Ratio ($n_{\text{rep}}$):** $8 / 2 = 4$ query heads share each Key/Value head.

```
Query Heads (8):   [ Q0   Q1   Q2   Q3 ]   [ Q4   Q5   Q6   Q7 ]
                         │                       │
                         ▼                       ▼
KV Heads (2):         [ KV 0 ]                [ KV 1 ]
```

#### Compact Cache Architecture
During generation, MiniLLaMA caches **only the original 2 KV heads** (`[B, 2, seq_len, 32]`), **never the expanded 8 heads**.
The repeating operation (`repeat_kv`) is executed on-the-fly inside the attention kernel:
```python
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    b, n_kv, seq, hd = x.shape
    return x[:, :, None, :, :].expand(b, n_kv, n_rep, seq, hd).reshape(b, n_kv * n_rep, seq, hd)
```
This slashes KV memory footprint and cache transfer bandwidth by **75%** compared to standard MHA.

---

### SwiGLU Feed-Forward Network
Standard Transformers use a two-matrix MLP with ReLU or GELU:
$$\text{FFN}(x) = \text{GELU}(x \mathbf{W}_1) \mathbf{W}_2$$

MiniLLaMA uses **SwiGLU (Swish Gated Linear Unit)** (Shazeer, 2020):
$$\text{SwiGLU}(x) = \left( \text{SiLU}(x \mathbf{W}_{\text{gate}}) \odot (x \mathbf{W}_{\text{up}}) \right) \mathbf{W}_{\text{down}}$$

Where $\text{SiLU}(z) = z \cdot \sigma(z) = \frac{z}{1 + e^{-z}}$.
- $\mathbf{W}_{\text{gate}} \in \mathbb{R}^{256 \times 680}$ (Gates information flow via non-linear Swish)
- $\mathbf{W}_{\text{up}} \in \mathbb{R}^{256 \times 680}$ (Linear projection)
- $\mathbf{W}_{\text{down}} \in \mathbb{R}^{680 \times 256}$ (Contracts back to model dimension)
- Intermediate dimension: $680 \approx \frac{8}{3} \times 256$, following LLaMA standard scaling.

---

### Weight Tying
In language models, the token embedding matrix maps Token IDs to hidden vectors ($\mathbb{Z} \to \mathbb{R}^{d}$), and the LM Head maps final hidden vectors back to character vocabulary logits ($\mathbb{R}^{d} \to \mathbb{R}^{V}$).

MiniLLaMA ties these two matrices:
```python
self.token_emb = nn.Embedding(vocab_size, d_model)
self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
self.lm_head.weight = self.token_emb.weight
```
**Benefits:**
1. Eliminates 16,640 redundant parameters.
2. Ensures the geometric representations learned for character inputs directly align with the dot-product representations used to output next-character predictions.
3. Accelerates convergence and regularizes the embedding space.

---

### Residual Stream & Layer Stacking
Each of the 4 blocks implements **pre-normalization** with dual residual additions:
$$x_1 = x + \text{GQA}(\text{RMSNorm}(x))$$
$$x_2 = x_1 + \text{SwiGLU}(\text{RMSNorm}(x_1))$$

Pre-normalization maintains a clean gradient highway through the residual stream, preventing gradient vanishing or explosion without requiring warm-up schedules.

---

## 6. The Complete Training & Learning Process

### What "Learning" Means (Weights vs. Architecture)
Training does **not** alter the neural wiring, layer count, head dimension, or mathematical operations of MiniLLaMA. 

- **Architecture (Fixed):** The 4 transformer blocks, GQA projections, and SwiGLU equations remain static.
- **Weights (Dynamic):** The 2,763,264 FP32 numbers inside those matrices are iteratively updated.
- **Goal:** Shift the 2.76M weights so that when fed Shakespeare text, the output probability distribution over the 65 characters places maximum probability mass on the ground-truth next character.

```
UNTRAINED WEIGHTS  ──► Forward Pass ──► Random Output ──► High Loss (3.8655)
                                                                 │
                                                                 ▼ Backpropagation
IMPROVED WEIGHTS   ◄── Weight Update ◄── Scaled Gradient ◄── Calculated Gradients
```

---

### Weight Initialization
MiniLLaMA uses explicit normal initialization across all linear projections and embeddings:
```python
def _init_weights(self, module: nn.Module):
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
```
- Standard deviation $\sigma = 0.02$ ensures that initial activation variances do not vanish or explode through the 4 transformer layers.
- RMSNorm weights are initialized to $1.0$ (`torch.ones(dim)`).
- Biases are initialized to $0.0$ (most projections use `bias=False`).

---

### Input Sequence & Shifted Target Formulation
Training operates over context window $T = 256$. For any randomly sampled slice of text, the target sequence $Y$ is **the exact input sequence $X$ shifted forward by 1 character**:

```
Sampled Text: "ROMEO: What lady is that..."
Input  (X):  [ 'R', 'O', 'M', 'E', 'O', ':', ' ' ... ]  (Length = 256)
Target (Y):  [ 'O', 'M', 'E', 'O', ':', ' ', 'W' ... ]  (Length = 256)
```

Within a single sequence, 256 parallel prediction tasks are performed:
- Position 0: Given `['R']` $\to$ Predict `'O'`
- Position 1: Given `['R', 'O']` $\to$ Predict `'M'`
- Position 2: Given `['R', 'O', 'M']` $\to$ Predict `'E'`
- $\dots$
- Position 255: Given `['R' ... 255 tokens]` $\to$ Predict next character

#### Causal Masking
Because all 256 positions are evaluated simultaneously in parallel matrix operations, future tokens are blocked using an upper-triangular causal mask:
$$\mathbf{M}_{i, j} = \begin{cases} 0 & \text{if } j \le i \\ -\infty & \text{if } j > i \end{cases}$$
$$\text{Attention Weights} = \text{Softmax}\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}} + \mathbf{M}\right)$$
Since $e^{-\infty} = 0$, position $i$ cannot access information from tokens at $j > i$.

---

### Batching & Parallelism
MiniLLaMA processes $B = 64$ independent sequences per training step:
- **Input Tensor Shape ($X$):** `[64, 256]` (16,384 tokens)
- **Target Tensor Shape ($Y$):** `[64, 256]` (16,384 target character IDs)
- **Hardware Acceleration:** Apple Silicon MPS executes matrix operations across all 16,384 tokens simultaneously.

---

### Forward Pass & Tensor Dataflow

```
1. Input IDs X: [64, 256]
   │
2. Token Embedding: x = token_emb(X) ──► Shape: [64, 256, 256]
   │
3. Transformer Blocks 1 to 4:
   ├── RMSNorm: [64, 256, 256]
   ├── Q Projection: [64, 8, 256, 32]
   ├── K Projection: [64, 2, 256, 32]
   ├── V Projection: [64, 2, 256, 32]
   ├── Apply RoPE to Q and K
   ├── Repeat KV heads (2 -> 8): [64, 8, 256, 32]
   ├── Causal Attention: (Q @ K^T / sqrt(32)) masked_fill -> Softmax @ V
   ├── Output Projection & Residual Addition: [64, 256, 256]
   ├── RMSNorm: [64, 256, 256]
   ├── SwiGLU: (SiLU(x @ W_gate) * (x @ W_up)) @ W_down
   └── Residual Addition: [64, 256, 256]
   │
4. Final RMSNorm: [64, 256, 256]
   │
5. LM Head Projection (Tied): [64, 256, 65]
   └── Total computed logits per step: 64 × 256 × 65 = 1,064,960 logits
```

---

### Logits vs. Probabilities & Softmax
- **Logits ($z$):** Unbounded real numbers $(-\infty, +\infty)$ output by the linear projection.
- **Probabilities ($P$):** Bounded $[0, 1]$ numbers that sum to $1.0$.

$$\text{Softmax}(z_i) = \frac{e^{z_i}}{\sum_{j=1}^{65} e^{z_j}}$$

*Numerical Example:*
```
Logits:        [ 'A': 2.10,   'B': -0.50,   'C': 3.80,   'D': 0.20 ]
Exponentials:  [ e^2.1 = 8.17, e^-0.5 = 0.61, e^3.8 = 44.70, e^0.2 = 1.22 ]  (Sum = 54.70)
Probabilities: [ 'A': 14.93%, 'B': 1.11%,  'C': 81.72%, 'D': 2.23% ]
```

PyTorch's `F.cross_entropy` operates directly on logits using the Log-Sum-Exp trick to avoid numerical underflow.

---

### Cross-Entropy Loss Across All 16,384 Tokens
For a single character prediction where target index is $y^*$:
$$\ell(b, t) = -\log(P(y^*)) = -\log\left(\frac{e^{z_{y^*}}}{\sum_{j=1}^{65} e^{z_j}}\right)$$

The batch scalar loss is the arithmetic mean across all 64 sequences and 256 positions:
$$\mathcal{L} = \frac{1}{64 \times 256} \sum_{b=1}^{64} \sum_{t=1}^{256} \ell(b, t)$$

```
Target Character: 'C'
Good Prediction:  P('C') = 0.85  ──► Loss = -ln(0.85) = 0.1625
Poor Prediction:  P('C') = 0.05  ──► Loss = -ln(0.05) = 2.9957
```

---

### Backpropagation & PyTorch Autograd Graph
When `loss.backward()` is called, PyTorch navigates backward through the dynamically constructed Directed Acyclic Graph (DAG) of tensor operations:

```
Loss (Scalar)
  │
  ▼  dL / dLogits = (P - Y_target) / 16384
LM Head / Embedding Projection (Computes dL / dW_tied)
  │
  ▼
Final RMSNorm (Computes dL / dGamma)
  │
  ▼
Block 4 ──► Block 3 ──► Block 2 ──► Block 1
  ├── SwiGLU FFN (Computes dL / dW_down, dL / dW_up, dL / dW_gate)
  ├── Dual Residual Additions (Branches gradient identically)
  └── GQA Attention (Computes dL / dW_O, dL / dW_V, dL / dW_K, dL / dW_Q)
```
At the end of backpropagation, every parameter tensor `p` has its `.grad` attribute populated with its exact partial derivative $\frac{\partial \mathcal{L}}{\partial p}$.

---

### Gradients & Vector Calculus
A gradient $\frac{\partial \mathcal{L}}{\partial w}$ denotes the rate and direction of change:
- **Positive Gradient ($+0.20$):** Increasing the weight *increases* the loss. The optimizer must *decrease* the weight.
- **Negative Gradient ($-0.20$):** Increasing the weight *decreases* the loss. The optimizer must *increase* the weight.

---

### Gradient Clipping (Max Norm = 1.0)
MiniLLaMA enforces global Euclidean gradient clipping:
```python
nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
```
The total norm across all 2.76M gradients is computed:
$$\|g\| = \sqrt{\sum_{i=1}^{2,763,264} g_i^2}$$

If $\|g\| > 1.0$, all gradients are rescaled:
$$g \leftarrow g \times \frac{1.0}{\|g\|}$$
This preserves the exact directional heading of the update while preventing gradient spikes from destabilizing the model.

---

### AdamW Optimizer & Decoupled Weight Decay
MiniLLaMA uses **AdamW** with $\eta = 3\times 10^{-4}$ and $\lambda = 0.01$.
For every parameter $w_t$, AdamW tracks two running statistics:
1. **First Moment ($m_t$):** Moving average of gradients (momentum):
   $$m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t \quad (\beta_1 = 0.9)$$
2. **Second Moment ($v_t$):** Moving average of uncentered squared gradients (variance/scale):
   $$v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2 \quad (\beta_2 = 0.999)$$

Bias-corrected moments:
$$\hat{m}_t = \frac{m_t}{1 - \beta_1^t}, \quad \hat{v}_t = \frac{v_t}{1 - \beta_2^t}$$

**Decoupled Weight Decay Update:**
$$w_t \leftarrow w_{t-1} - \eta \lambda w_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}$$
- **Weight Decay ($\lambda = 0.01$):** Continuously shrinks weights toward zero independently of gradient magnitude, preventing overgrowth and overfitting.
- **Adaptive Step:** Freqently updated weights with large variance are damped; rarely updated weights are accelerated.

---

### Gradient Zeroing (`optimizer.zero_grad`)
In PyTorch, gradients accumulate by default (`param.grad += grad`). MiniLLaMA executes:
```python
optimizer.zero_grad(set_to_none=True)
```
Setting gradients to `None` frees tensor memory buffers rather than filling them with zeros, reducing memory overhead on Apple Silicon MPS.

---

### The Parameter Update (`optimizer.step`)
Calling `optimizer.step()` modifies the actual `.data` values of all 2,763,264 parameters in MPS memory:
$$\text{weight}_{\text{new}} = \text{weight}_{\text{old}} + \Delta w$$
This floating-point modification is where learning physically manifests.

---

### Training Loop Master Dataflow

```
========================================================================================
                      MINILLAMA STEP-BY-STEP EXECUTION
========================================================================================
1. Sample Batch:       xb, yb = get_batch(train_data, batch_size=64, seq_len=256)
2. Zero Gradients:     optimizer.zero_grad(set_to_none=True)
3. Forward Pass:       logits, loss = model(xb, yb)
4. Backward Pass:      loss.backward()  ──► Populates .grad across 2.76M weights
5. Clip Gradients:     torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
6. Optimizer Step:     optimizer.step() ──► Updates weights via AdamW
7. Step Counter:       step += 1
8. Periodic Eval:      Every 250 steps, compute Val Loss over 50 batches.
                       If val_loss < best_val_loss: Save MiniLLaMA_best.pt
========================================================================================
```

---

## 7. Training History, Loss Dynamics & Empirical Results

MiniLLaMA's current training run reached **502 steps**, completing $\approx 8.22\text{M}$ token evaluations.

### Loss Convergence Table

| Step | Train Loss | Validation Loss | Perplexity ($\text{PPL}$) | Next-Char Accuracy | Milestone Description |
|---|---:|---:|---:|---:|---|
| **0** | 3.8655 | 3.8696 | 47.92 | 14.61% | Fresh initialization (uniform character noise) |
| **250** | 1.5292 | 1.6757 | 5.34 | 50.34% | Vowels, spaces, and frequent n-grams learned |
| **500** | 1.2952 | **1.5224** | **4.58** | **54.89%** | **Best model saved (`MiniLLaMA_best.pt`)** |
| **502** | 1.2685 | 1.5308 | 4.62 | 54.59% | Final executed training step |
| **Eval (50 batches)** | — | **1.5259** | **4.60** | **54.80%** | Standardized evaluation metric |

### Historical Baseline Comparison (3,000 Step Extended Run)
*Recorded in `historical_training_history.json` on Colab T4:*
- Step 1,500: Train Loss: 1.1703 | Val Loss: 1.4885 | PPL: 4.43
- Step 2,999: Train Loss: 1.0162 | Val Loss: 1.5172 | PPL: 4.56 (Demonstrating eventual plateau)

---

### Loss Curves

Below is the plotted loss curve recorded during training:

![MiniLLaMA Training Loss Curve](loss_curve.png)

1. **Initial Convergence (Steps 0–250):** Rapid descent as basic English character frequencies and common punctuation patterns are encoded.
2. **Intermediate Optimization (Steps 250–500):** Steady reduction in cross-entropy as dialogue structures, character names (`ROMEO:`, `JULIET:`), and Shakespearean lexicon are captured.
3. **Plateau & Generalization (Step 500+):** Validation loss stabilizes between $1.52$ and $1.53$.

---

### Overfitting Analysis
- **Train Loss:** Descends from $3.8655 \to 1.2685$.
- **Validation Loss:** Reaches a minimum of $1.5224$ at step 500, with a minor tick to $1.5308$ at step 502.
- **Diagnosis:** The model exhibits **mild, expected specialization** to the training split. Because the validation loss remains stable near its minimum (within $0.008$ of the best loss), the model is **not severely overfit**. Checkpointing at step 500 ensures optimal generalization.

---

### Next-Character Accuracy (54.80%)
Measured over 50 validation batches ($50 \times 64 \times 256 = 819,200$ evaluation instances):
$$\text{Next-Char Accuracy} = \frac{\sum \mathbb{I}(\arg\max(\text{logits}) = y)}{\text{Total Tokens}} = \mathbf{54.80\%}$$

*Context:* In a 65-class classification task where random guessing yields $1 / 65 \approx 1.54\%$, predicting the exact single next character with 54.80% accuracy represents strong predictive structure.

---

### Perplexity (4.60)
Perplexity measures the effective branching factor:
$$\text{PPL} = \exp(\mathcal{L}_{\text{val}}) = e^{1.5259} \approx \mathbf{4.60}$$
At any given character position, the model is as uncertain as if choosing uniformly among **$\approx 4.6$ character candidates**, down from $\approx 48$ at step 0.

---

### Training Throughput & Hardware Performance
- **Hardware Backend:** Apple Silicon MPS (Metal Performance Shaders)
- **Total Executed Steps:** 502 steps
- **Tokens per Step:** $64 \times 256 = 16,384\text{ tokens}$
- **Total Tokens Processed:** $502 \times 16,384 = \mathbf{8,224,768\text{ tokens}}$
- **Total Training Wall-Clock Time:** $\approx 108\text{ seconds}$ ($\mathbf{\approx 1.8\text{ minutes}}$)
- **Throughput:** $\mathbf{\approx 76,000\text{ tokens/second}}$

---

## 8. Autoregressive Inference & KV Cache System

### Complexity Analysis: $\mathcal{O}(T^2)$ vs. $\mathcal{O}(T)$

```
WITHOUT KV CACHE (Quadratic O(T^2)):
Generating token 1:   Forward([x0])             ──► Computes 1 token
Generating token 2:   Forward([x0, x1])         ──► Computes 2 tokens
Generating token 3:   Forward([x0, x1, x2])     ──► Computes 3 tokens
Generating token N:   Forward([x0, ..., xN-1])  ──► Computes N tokens
Total Attention Operations = 1 + 2 + 3 + ... + N = O(N^2)

WITH KV CACHE (Linear O(T)):
Prefill:              Forward([x0])             ──► Caches K_0, V_0
Generating token 2:   Forward([x1] + Past_KV)   ──► Caches K_1, V_1
Generating token 3:   Forward([x2] + Past_KV)   ──► Caches K_2, V_2
Generating token N:   Forward([xN-1] + Past_KV) ──► Caches K_N-1, V_N-1
Total Attention Operations = 1 + 1 + 1 + ... + 1 = O(N)
```

---

### Prefill Phase vs. Decode Phase
MiniLLaMA's `generate_with_cache` bifurcates inference into two optimized stages:
1. **Prefill Stage:**
   - Evaluates the entire prompt sequence `[1, P]` in one parallel forward pass.
   - Computes and stores the initial $(K, V)$ tensors across all 4 transformer layers.
   - Emits the first generated token.
2. **Decode Stage:**
   - Evaluates strictly a single token `[1, 1]`.
   - Concatenates new keys and values to the cache along dimension 2.
   - Computes attention across past cached tokens.

---

### Compact KV Cache Storage (2 Heads vs. 8 Heads)
MiniLLaMA stores the compact GQA Key/Value representations:
- **Cached Tensor Shape (per layer):** `[batch_size, 2, seq_len, 32]`
- **Avoided Redundancy:** MiniLLaMA does not cache 8 heads. Expansion to 8 heads occurs dynamically in tensor memory during the scaled dot-product attention calculation.

---

### RoPE Offset Handling in Cached Attention
When decoding token $P + 1$ with a cache of length $L$, passing a 1-token tensor `[B, 1]` would mistakenly receive position index $0$ under standard RoPE.
MiniLLaMA inspects the cache length and shifts the RoPE slicing window:
```python
if past_kv is not None:
    position_offset = past_kv[0].shape[2]
else:
    position_offset = 0

cos = rope_cos[position_offset : position_offset + seq]
sin = rope_sin[position_offset : position_offset + seq]
q = apply_rope(q, cos, sin)
k = apply_rope(k, cos, sin)
```
This ensures query and key coordinates rotate with exact relative rotational geometry.

---

### Context Window Boundary Management
When the sequence length reaches `max_seq_len` (256 tokens), continuing to append would exceed the precomputed RoPE tables. MiniLLaMA automatically detects this boundary and rebuilds the cache from the most recent sliding window:
```python
if cached_len + 1 > max_seq_len:
    recent_context = idx[:, -(max_seq_len - 1):]
    _, _, past_key_values = model(recent_context, use_cache=True)
```

---

### Numerical Correctness Verification
Automated unit tests in `tests/test_kv_cache.py` verify that cached generation produces identical mathematical outputs to non-cached forward execution:
- **Tested Context Lengths:** 8, 16, 32, 64, 128
- **Maximum Absolute Logit Difference:** $\mathbf{3.57 \times 10^{-7}}$
- **Test Status:** **PASS (100% verified)**

---

## 9. Decoding Strategies & Qualitative Outputs

### Decoding Strategies

MiniLLaMA implements three decoding strategies in `generate.py`:
1. **Greedy Decoding (`temperature=0.0`):**
   $$t_{i} = \arg\max_{c} z_c$$
   Deterministic. Selects the highest-probability character at every step.
2. **Temperature Sampling:**
   Scales logits before softmax:
   $$P(c) = \frac{\exp(z_c / T)}{\sum_j \exp(z_j / T)}$$
   - $T < 1.0$: Sharpens distribution (more focused, conservative).
   - $T > 1.0$: Flattens distribution (more diverse, exploratory).
3. **Top-K Filtering:**
   Restricts candidate tokens to the $K$ highest-probability logits, setting all other logits to $-\infty$ before re-normalizing.

---

### Shakespeare Generation Samples Across Temperatures

Generated from prompt: `'ROMEO:'`

```
[ Greedy Decoding (temperature=0.0) ]
ROMEO:
And the season of the season of the sea,
And the seas of the seas, and the seas of the sea,
And the season of the season of the sea...
(Deterministic repetition of dominant phonetic loops)

[ Temperature = 0.7 (Balanced / Recommended) ]
ROMEO:
Romeo, my gracious proud and glorious worth.

KING HENRY VI:
Why, my lord, I will not speak and stroke!
To me this woman tempest him that he lost.
(Strong Shakespearean syntax, dialogue turns, poetic meter, clean vocabulary)

[ Temperature = 1.0 (Standard) ]
ROMEO:---y gentle put my purchase. You maid,
Or, that the point of theness unharm'd,Churchy is
The blood of this my heart, and to our state.
(Higher lexical variety, occasional creative phrasing)

[ Temperature = 1.3 (High Entropy) ]
ROMEO:-royan, kick.
Come, use shall gleed hate&BPBus move.
QUEEN Uknowned...
(Exploratory, occasional rare characters and punctuation)

[ Top-K = 10 (Controlled Variety) ]
ROMEO:---
As it to the time of saluction that the wormt?

Lord:
But thy mother; how art in pillar, and stroke...
(Filters tail probability noise while preserving variability)
```

---

## 10. Inference Benchmarks & Measured Speedups

### KV Cache vs. Non-Cached Generation
*Benchmark configuration: Generating 200 tokens from prompt `'ROMEO:'`, 3 warmup runs, 5 benchmark repetitions, Apple Silicon MPS backend, PyTorch 2.8.0.*

| Metric | Without KV Cache | With KV Cache | Performance Delta |
|---|---:|---:|---|
| **Total Generation Time** | 3.5110 s | **2.3981 s** | **-1.1129 s (-31.7%)** |
| **Generation Throughput** | 56.96 tok/s | **83.40 tok/s** | **+46.4% faster** |
| **Per-Token Latency** | 17.55 ms/tok | **11.99 ms/tok** | **-5.56 ms/token** |
| **Measured Speedup Ratio** | 1.00x | **1.46x** | **1.46x generation speedup** |
| **MPS Memory Footprint** | 10.59 MB | 10.59 MB | Identical memory footprint |

---

### Forward-Pass Latency vs. Context Length
*Latency measured for a single batch-1 forward pass across context lengths:*

| Context Length ($T$) | Historical Baseline (Colab T4) | Current Measured (Apple Silicon MPS) |
|---|---:|---:|
| **32 tokens** | 6.07 ms | **5.39 ms** |
| **64 tokens** | 5.60 ms | **4.23 ms** |
| **128 tokens** | 5.46 ms | **4.10 ms** |
| **256 tokens** | 5.76 ms | **5.78 ms** |

---

## 11. Checkpointing & Resumable Training

MiniLLaMA's checkpointing architecture is defined in `checkpoint.py`:

```
┌────────────────────────────────────────────────────────┐
│         MiniLLaMA_best.pt  (File Size: 31.71 MB)        │
├────────────────────────────────────────────────────────┤
│ • model_state_dict:      2,763,264 FP32 weights        │
│ • optimizer_state_dict:  AdamW momentum (m) & var (v)  │
│ • step:                  500                           │
│ • best_val_loss:         1.5224                        │
│ • train_losses:          List of recorded losses       │
│ • val_losses:            List of recorded losses       │
│ • config:                MiniLLaMAConfig dictionary    │
│ • training_config:       Training parameters           │
│ • rng_state:             PyTorch RNG seed state        │
└────────────────────────────────────────────────────────┘
```

- **Resumability:** Restoring optimizer moments ($m$ and $v$) prevents cold-start gradient surges when continuing training.
- **Backward Compatibility:** `load_checkpoint()` automatically detects whether a file is a full metadata dictionary or a raw PyTorch `state_dict` OrderedDict.

---

## 12. Codebase Architecture & File-by-File Reference

```
MiniLLaMA/
├── config.py                 # Centralized configuration dataclass (MiniLLaMAConfig)
├── tokenizer.py              # CharTokenizer: mapping 65 characters to IDs
├── model.py                  # Authoritative model: RMSNorm, RoPE, GQA, SwiGLU, MiniLLM
├── checkpoint.py             # Save/load manager for model and optimizer states
├── generate.py               # Decoding strategies (Greedy, Temp, Top-K, Cached generation)
├── train.py                  # Training pipeline with history logging and loss plotting
├── evaluate.py               # Evaluation script: Loss, Perplexity, Next-Char Accuracy
├── benchmark_inference.py    # Benchmarking suite for latency, throughput, and speedup
├── tests/
│   ├── test_model.py         # Shape consistency, forward pass, and loss verification
│   ├── test_kv_cache.py      # Numerical correctness of KV cache (max diff < 1e-4)
│   ├── test_checkpoint.py    # Checkpoint serialization, deserialization, and loading
│   └── test_generation.py    # Decoding validation and string outputs
├── shakespeare.txt           # Tiny Shakespeare dataset (1,115,394 characters)
├── training_history.json     # Recorded historical and current run loss metrics
├── loss_curve.png            # Visual plot of training and validation loss progression
├── MiniLLaMA_best.pt         # Best validation checkpoint (step 500, val_loss: 1.5224)
├── requirements.txt          # Minimal Python dependencies (torch, matplotlib, pytest)
└── README.md                 # Complete system documentation
```

### Detailed Component Summary
- **`config.py`**: Defines `MiniLLaMAConfig` dataclass encapsulating all architectural parameters (dimensions, head counts, layer counts) and training hyperparameters.
- **`model.py`**:
  - `RMSNorm`: Custom implementation with learnable scaling $\gamma$ and $\epsilon=10^{-6}$.
  - `precompute_rope_freqs` & `apply_rope`: Vectorized complex coordinate rotation.
  - `GroupedQueryAttention`: Supports both training (parallel masked attention) and inference (with autoregressive `past_kv` caching).
  - `SwiGLU`: Three-projection gated MLP.
  - `MiniLLM`: Top-level module tying token embeddings to the LM head and orchestrating residual layers.
- **`generate.py`**: Contains `sample_next_token`, `generate_no_cache`, `generate_with_cache`, and `generate_text`.
- **`train.py`**: Manages the training loop, gradient clipping, evaluation steps, and saves `loss_curve.png`.
- **`evaluate.py`**: Computes validation cross-entropy loss, perplexity, and character accuracy with a fixed random seed.

---

## 13. Installation, Testing & CLI Usage

### 1. Environment Setup
```bash
# Clone and enter directory
cd MiniLLaMA

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Automated Test Suite
Execute the full pytest suite:
```bash
pytest tests/
```
*Expected output: 4 passed test files (`test_model.py`, `test_kv_cache.py`, `test_checkpoint.py`, `test_generation.py`).*

### 3. Evaluate the Trained Model
Evaluate the best checkpoint on the validation split:
```bash
python evaluate.py --checkpoint MiniLLaMA_best.pt --eval_steps 50 --device auto
```

### 4. Run Inference Benchmarks
Benchmark KV cache generation speedup and forward latency:
```bash
python benchmark_inference.py --checkpoint MiniLLaMA_best.pt --gen_len 200 --device auto
```

### 5. Generate Text from Prompt
Run generation via Python interactive shell or script:
```python
import torch
from config import MiniLLaMAConfig
from model import MiniLLM
from tokenizer import CharTokenizer
from checkpoint import load_checkpoint
from generate import generate_text

device = "mps" if torch.backends.mps.is_available() else "cpu"
tokenizer = CharTokenizer()

cfg = MiniLLaMAConfig()
model = MiniLLM(**cfg.model_dict())
load_checkpoint("MiniLLaMA_best.pt", model=model, device=device)

output = generate_text(
    model=model,
    tokenizer=tokenizer,
    prompt="ROMEO:\n",
    max_new_tokens=250,
    temperature=0.7,
    top_k=10,
    use_cache=True,
    device=device
)
print(output)
```

### 6. Training & Resuming
```bash
# Train from scratch
python train.py --steps 3000 --batch_size 64 --learning_rate 3e-4 --device auto

# Resume from existing checkpoint
python train.py --resume MiniLLaMA_best.pt --steps 3000 --device auto
```

---

## 14. Interview Mastery & Mental Model Reference

### The Core Conceptual Mappings
```
┌────────────────────────────────────────────────────────────────────────┐
│                        CORE SYSTEM MAPPINGS                            │
├─────────────────────────────┬──────────────────────────────────────────┤
│ Concept                     │ Exact Mechanism in MiniLLaMA             │
├─────────────────────────────┼──────────────────────────────────────────┤
│ What learns?                │ The 2,763,264 numerical FP32 weights     │
│ What measures error?        │ Cross-Entropy Loss: -log(P(target))      │
│ What computes directions?   │ Backpropagation (Multivariable chain rule│
│ What updates the weights?   │ AdamW optimizer                          │
│ What curbs giant spikes?    │ Gradient clipping (max norm = 1.0)       │
│ What enforces causality?    │ Upper-triangular causal attention mask   │
│ What encodes positions?     │ RoPE complex 2D coordinate rotations     │
│ What speeds up generation?  │ Compact Key-Value (KV) caching           │
│ Does KV Cache learn?        │ NO. Ephemeral activation storage only    │
└─────────────────────────────┴──────────────────────────────────────────┘
```

### Common Technical Questions & Answers

#### Q: "What is the difference between backpropagation and the optimizer?"
- **Backpropagation** is the calculation step. It applies the calculus chain rule in reverse through the autograd computational graph to determine the gradient ($\frac{\partial \mathcal{L}}{\partial w}$) for each parameter. It modifies **zero** weights.
- The **Optimizer (AdamW)** is the execution step. It consumes the gradients computed by backpropagation, factors in momentum and variance running statistics, applies decoupled weight decay, and updates the parameter values.

#### Q: "Why use GQA instead of standard Multi-Head Attention?"
Standard MHA pairs every query head with an individual key and value head. For 8 heads, this requires caching 8 key and 8 value heads per token, creating a memory bandwidth bottleneck during autoregressive decoding. MiniLLaMA's GQA groups 4 query heads to share a single key/value head (2 KV heads total). This reduces KV cache memory consumption and memory bandwidth by **75%** while retaining multi-head representational capacity.

#### Q: "Why is weight tying used between the token embedding and LM head?"
Token embedding maps character IDs to hidden vectors ($\mathbb{Z}_{65} \to \mathbb{R}^{256}$), and the LM head maps final hidden vectors back to logits ($\mathbb{R}^{256} \to \mathbb{R}^{65}$). Sharing parameters between these matrices saves 16,640 parameters, regularizes training, and aligns input and output representations in the same geometric space.

#### Q: "Why does training loss decrease while validation loss eventually plateaus?"
Training loss measures optimization performance on data seen during parameter updates. As the model trains, it begins fitting sample-specific nuances in the training text. Validation loss evaluates unseen data; once the model has extracted generalizable linguistic patterns, further training reductions reflect dataset memorization rather than transferrable language modeling. Checkpointing at the validation loss minimum (step 500, loss: 1.5224) prevents saving an overfitted model.

---

*MiniLLaMA is an open-source educational implementation demonstrating modern Transformer engineering.*
