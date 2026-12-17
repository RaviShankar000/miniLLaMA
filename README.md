# MiniLLaMA

A small character-level language model built the way LLaMA is built: RMSNorm, rotary position embeddings (RoPE), grouped query attention (GQA), a SwiGLU feed-forward block, tied input/output embeddings, and a KV cache for generation. I trained it on Tiny Shakespeare.

I wrote it to understand how these pieces fit together, so the code is plain PyTorch with no external model libraries. It is not a good text generator. With 2.76M parameters and about 500 training steps it learns the shape of a play (speaker names, line breaks, verse rhythm) but the sentences don't make much sense.

All numbers below were measured on my machine (Apple M1, macOS, Python 3.9.6, PyTorch 2.8.0) unless I say otherwise.

## Results at a glance

| | |
|---|---|
| Parameters | 2,763,264 (11.05 MB of FP32 weights) |
| Checkpoint | `MiniLLaMA_best.pt`, step 500, 33.2 MB (includes AdamW state) |
| Validation loss | 1.5259 (`evaluate.py`, 50 batches of 64 x 256) |
| Perplexity | 4.60 |
| Next-character accuracy | 54.80% (random guessing would be about 1.5%) |
| KV cache speedup, M1 CPU | 3.7x (182 to 682 tokens/s) |
| KV cache speedup, M1 GPU (MPS) | 1.3x to 1.5x, varies between runs |
| Training speed, M1 GPU (MPS) | about 830 ms per step, roughly 19,700 tokens/s |

## Model

| Setting | Value |
|---|---|
| Vocabulary | 65 characters |
| d_model | 256 |
| Layers | 4 |
| Query heads | 8 (head dim 32) |
| Key/value heads | 2 (each shared by 4 query heads) |
| SwiGLU hidden size | 680 (about 8/3 x 256) |
| Context length | 256 |
| Dropout | 0 |
| RMSNorm eps | 1e-6 |
| RoPE base | 10,000 |

Each block is pre-norm:

```
x = x + Attention(RMSNorm(x))
x = x + SwiGLU(RMSNorm(x))
```

The token embedding and the output layer share one weight matrix, so the 65 x 256 table is only counted once.

### Where the parameters are

| Tensor | Shape | Count |
|---|---|---:|
| token_emb (shared with lm_head) | 65 x 256 | 16,640 |
| per layer: attn_norm + ffn_norm | 2 x 256 | 512 |
| per layer: q_proj, o_proj | 2 x (256 x 256) | 131,072 |
| per layer: k_proj, v_proj | 2 x (64 x 256) | 32,768 |
| per layer: w_gate, w_up, w_down | 3 x (680 x 256) | 522,240 |
| one layer total | | 686,592 |
| 4 layers | | 2,746,368 |
| final_norm | 256 | 256 |
| **Total** | | **2,763,264** |

Most of the model (76%) is in the SwiGLU layers. Because there are only 2 KV heads instead of 8, the K and V projections are 4x smaller and the KV cache stores 4x less than plain multi-head attention would.

## Data and tokenizer

`shakespeare.txt` is Tiny Shakespeare: 1,115,394 characters with 65 unique ones. The first 90% (1,003,854 characters) is used for training and the last 10% (111,540) for validation.

The tokenizer just maps each character to its index in the sorted character list:

```
\n !$&',-.3:;?ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz
```

Any character outside that list is dropped by `encode()`.

## Training

Settings (from the saved checkpoint):

- AdamW, lr 3e-4 (constant, no warmup or decay), betas (0.9, 0.999), weight decay 0.01
- batch size 64, sequence length 256, so 16,384 tokens per step
- gradient clipping at norm 1.0
- FP32 on Apple MPS, seed 1337
- evaluated every 250 steps on 20 validation batches; the checkpoint is saved when validation loss improves

The run in `training_history.json` was configured for 3,000 steps but was stopped after step 502. The best checkpoint is from step 500.

| Step | Train loss | Val loss | Perplexity | Accuracy |
|---:|---:|---:|---:|---:|
| 0 | 3.8655 | 3.8696 | 47.92 | 14.61% |
| 250 | 1.5292 | 1.6757 | 5.34 | 50.34% |
| 500 | 1.2952 | 1.5224 | 4.58 | 54.89% |
| 502 | 1.2685 | 1.5308 | 4.62 | 54.59% |

Re-running `evaluate.py` on the checkpoint with 50 batches instead of 20 gives 1.5259 / 4.60 / 54.80%. That is the number I'd quote, since it uses more data.

![Training and validation loss](loss_curve.png)

### The earlier 3,000-step run

`historical_training_history.json` has an earlier, longer run with the same model (done on Colab). Its validation loss was lowest at step 1,500 (1.4885) and then slowly got worse, ending at 1.5172 at step 2,999 while training loss kept falling to 1.0162. So the model starts overfitting after about 1,500 steps. The 500-step checkpoint I kept is only 0.034 behind that run's best validation loss.

### Training speed

I timed 40 training steps on the M1 GPU after a short warmup: about 834 ms per step, which is around 19,700 tokens/s. At that rate 502 steps take about 7 minutes, not counting the evaluation passes.

## Generation and the KV cache

`generate.py` supports greedy decoding, temperature, and top-k, each with and without the KV cache.

With the cache, the prompt is run through the model once (prefill) and the keys and values for every layer are stored. After that each new character only needs a forward pass for one token. The cache stores the 2 KV heads as they are, `[batch, 2, seq, 32]` per layer, and repeats them to 8 heads only inside the attention computation.

RoPE needs the absolute position of each token, so a cached forward pass takes its position offset from the cache length.

When the context fills up (256 tokens), the cache is rebuilt from the last 255 tokens before the next step. In an earlier version this rebuild included the newest token, which was then fed in again. The cached output drifted from the uncached output after character 256. That is fixed now, and there is a test for it (`test_cache_matches_no_cache_past_context_window`).

### Is the cache correct?

On the trained checkpoint (CPU), feeding a validation sequence one token at a time through the cache and comparing against a single full forward pass gives these maximum logit differences:

| Length | Max abs difference |
|---:|---:|
| 8 | 5.7e-6 |
| 32 | 6.2e-6 |
| 128 | 7.9e-6 |
| 256 | 1.1e-5 |

That is float32 rounding noise. The tests check it against a tolerance of 1e-4. Greedy generation of 400 characters gives identical text with and without the cache.

### Speed

`benchmark_inference.py`, prompt `ROMEO:`, 200 new characters, greedy, 3 warmup runs, average of 5:

| Device | No cache | With cache | Speedup |
|---|---:|---:|---:|
| M1 CPU | 182 tok/s (5.49 ms/tok) | 682 tok/s (1.47 ms/tok) | 3.74x |
| M1 GPU (MPS), run 1 | 56.5 tok/s | 76.0 tok/s | 1.34x |
| M1 GPU (MPS), run 2 | 50.9 tok/s | 78.1 tok/s | 1.54x |
| M1 GPU (MPS), run 3 | 46.4 tok/s | 63.7 tok/s | 1.37x |

Two things surprised me here. First, for one sequence at a time the CPU is much faster than the GPU. The model is so small that each step is dominated by the overhead of launching GPU work, not by the math. That's also why the cache helps less on MPS: it removes computation, but the launch overhead stays. Second, the MPS numbers move around a lot from run to run, so I've listed all three runs rather than picking one.

One more limitation: past 256 characters the cache has to be rebuilt on every step. RoPE positions are baked into the cached keys, so they can't just be shifted. So for long outputs the cached path is no faster than the uncached one.

### Samples

Prompt `ROMEO:\n`, 200 characters, `seed=1337`. These are unedited.

Greedy (no sampling). It falls into a loop straight away:
```
ROMEO:
And the season of the season of the sea,
And the seas of the seas, and the seas,
And the seas of the sease of the seas,
```

Temperature 0.7:
```
ROMEO:
Come, here's now you lies up the mind;
Lest with the wisdom to the singer of sees
As the fair presence and the rest is all
By thought of your hands, if you all this face
```

Temperature 1.0:
```
ROMEO:
Carllan thee, passage rolence when thou poor plain.

First G HENRY VI:
Take not, my counterman; that my mouths, so,
As all Bosomofger when what stand's blood;
```

Temperature 1.3 (too random, made-up words and stray symbols):
```
ROMEO:
Cprulan thede.' Eivingrzes nate wail, for any this.

Firstiu HENORPE$BUL$zy,nozeimes, sir;
```

Top-k 10, temperature 1.0:
```
ROMEO:
Then an the peers and boldly heaven,
That answer-boe and bid with this bastand
Times to your haste, thy more shake so land
```

Around 0.7 or top-k 10 is where it looks most like real verse. `decoding_samples.json` has a few more from an earlier session.

## Checkpoints

`checkpoint.py` saves the model weights, AdamW state, step, best validation loss, loss history, config, and the CPU RNG state. `load_checkpoint()` also accepts a plain `state_dict`. It loads with `weights_only=True`, so a checkpoint file can't run arbitrary code when loaded.

During training two files are written:

- `MiniLLaMA_best.pt`: only when validation loss improves
- `MiniLLaMA_best_last.pt`: at every evaluation (git-ignored)

To continue a run from where it stopped, resume from the `_last` file. Resuming restores the optimizer state and the RNG.

## Usage

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

pytest tests/            # 26 tests
python evaluate.py --checkpoint MiniLLaMA_best.pt --eval_steps 50 --device auto
python benchmark_inference.py --checkpoint MiniLLaMA_best.pt --gen_len 200 --device cpu

python train.py --steps 3000 --device auto
python train.py --resume MiniLLaMA_best_last.pt --steps 3000 --device auto
```

Generating text from Python:

```python
import torch
from config import MiniLLaMAConfig
from model import MiniLLM
from tokenizer import CharTokenizer
from checkpoint import load_checkpoint
from generate import generate_text

model = MiniLLM(**MiniLLaMAConfig().model_dict())
load_checkpoint("MiniLLaMA_best.pt", model=model, device="cpu")

print(generate_text(model, CharTokenizer(), "ROMEO:\n",
                    max_new_tokens=250, temperature=0.7, top_k=10, seed=1337))
```

## Files

```
config.py                 model and training settings
tokenizer.py              character tokenizer
model.py                  RMSNorm, RoPE, GQA, SwiGLU, MiniLLM
generate.py               sampling, cached and uncached generation
train.py                  training loop, eval, checkpointing, loss plot
evaluate.py               validation loss, perplexity, accuracy
benchmark_inference.py    cache vs no-cache timing
checkpoint.py             save/load
tests/                    model, KV cache, checkpoint, generation tests
shakespeare.txt           Tiny Shakespeare
training_history.json     current run (and the earlier run)
historical_training_history.json   the earlier 3,000-step run
decoding_samples.json     older generation samples
loss_curve.png            loss plot for the current run
MiniLLaMA_best.pt         best checkpoint (step 500)
```

## What I'd do next

- Train for about 1,500 steps with a cosine learning-rate schedule and some dropout, since that's where the earlier run stopped improving.
- Use a preallocated KV cache instead of `torch.cat` on every step.
- Batch generation, which is where the GPU should actually beat the CPU.
