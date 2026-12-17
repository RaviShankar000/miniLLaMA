# MiniLLaMA: A Small LLaMA-Style Language Model in PyTorch

MiniLLaMA is a 2.76M-parameter character-level language model, built from the same parts as LLaMA and trained on Tiny Shakespeare. Give it the start of a line and it keeps writing, one character at a time:

```
ROMEO:
The man that weary lies found when thou dost please
This birthsome singer winded me to the man
The damned of thy souls and do those arms
To shall power the wife to come.
```

In short:

- **Every part is written out in plain PyTorch.** RMSNorm, rotary position embeddings, grouped query attention, SwiGLU, tied embeddings and the KV cache are all in `model.py`, with no model library behind them.
- **It learned more than letter frequencies.** It predicts the next character correctly 54.8% of the time on held-out text. A trigram table built from the same training data gets 38.1%.
- **Honest speed numbers.** The KV cache makes generation about 3.5x faster on the CPU, only 1.3x to 1.5x on the Mac's GPU, and hardly helps at all once the output is much longer than 256 characters. Section 6 explains why.
- **26 automated tests**, including one that compares cached and uncached generation at every step.

It is not a good writer. It picks up speaker names, line breaks and the rhythm of verse, but the sentences don't mean much.

## Quick start

You need Python 3.9+. The trained checkpoint and the dataset are in the repo, so nothing has to be trained first:

```bash
git clone https://github.com/RaviShankar000/miniLLaMA.git && cd miniLLaMA
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python evaluate.py
```

Things to try:

| Run | What you should see |
|---|---|
| `python evaluate.py` | Validation loss 1.5259, perplexity 4.60, accuracy 54.80% |
| `python benchmark_inference.py --device cpu` | Generation speed with and without the KV cache |
| `python -m pytest tests/` | 26 passed |
| The Python snippet in [section 7](#7-setup-and-running) | The ROMEO text above |

---

## Contents

1. [What I built](#1-what-i-built)
2. [Architecture](#2-architecture)
3. [How each step is done](#3-how-each-step-is-done)
4. [Training](#4-training)
5. [Testing and results](#5-testing-and-results)
6. [The KV cache: is it correct, and is it faster?](#6-the-kv-cache-is-it-correct-and-is-it-faster)
7. [Setup and running](#7-setup-and-running)
8. [Project structure](#8-project-structure)
9. [Design decisions and tradeoffs](#9-design-decisions-and-tradeoffs)
10. [Problems I ran into](#10-problems-i-ran-into)
11. [Limitations and what I'd improve](#11-limitations-and-what-id-improve)

---

## 1. What I built

I wanted to understand how a modern language model works by building one small enough to train on a laptop.

| Part | Where |
|---|---|
| RMSNorm, RoPE, grouped query attention, SwiGLU, tied embeddings | `model.py` |
| KV cache | `model.py` (attention) and `generate.py` (generation loop) |
| Character tokenizer | `tokenizer.py` |
| Greedy, temperature and top-k sampling | `generate.py` |
| Training loop with evaluation, checkpoints and resume | `train.py`, `checkpoint.py` |
| Loss, perplexity and accuracy on held-out text | `evaluate.py` |
| Speed benchmark | `benchmark_inference.py` |

PyTorch does the tensors and gradients, Matplotlib draws the loss curve, and pytest runs the tests. Those are the only dependencies.

---

## 2. Architecture

```
characters
   → token ids (65-character vocabulary)
   → embedding (256 numbers per character)
   → 4 transformer blocks
   → RMSNorm
   → output layer (same weights as the embedding)
   → a score for each of the 65 possible next characters
```

Each block normalises its input first, then adds the result back:

```
x = x + attention(RMSNorm(x))     8 query heads, 2 key/value heads, RoPE
x = x + SwiGLU(RMSNorm(x))        256 → 680 → 256
```

| Setting | Value |
|---|---:|
| Embedding size | 256 |
| Layers | 4 |
| Query heads | 8 (32 numbers each) |
| Key/value heads | 2 (each shared by 4 query heads) |
| SwiGLU hidden size | 680 |
| Context length | 256 characters |
| Dropout | 0 |

Where the 2,763,264 parameters are:

| Part | Parameters | Share |
|---|---:|---:|
| Embedding and output layer (shared) | 16,640 | 0.6% |
| Attention, 4 layers | 655,360 | 23.7% |
| SwiGLU, 4 layers | 2,088,960 | 75.6% |
| RMSNorm weights | 2,304 | 0.1% |
| **Total** | **2,763,264** | |

That is 11.05 MB as 32-bit floats. The checkpoint file is 33.2 MB because it also stores the optimizer state.

---

## 3. How each step is done

### Step 1: Load and split the data

`shakespeare.txt` has 1,115,394 characters. The first 90% (1,003,854) is for training and the last 10% (111,540) for validation. I split by position, so the validation text is a separate stretch of the file.

### Step 2: Turn text into numbers

The tokenizer sorts the 65 characters that appear in the file and gives each one its position in that list. `encode()` drops any character outside the list, so digits other than 3 disappear from a prompt.

### Step 3: Normalise (RMSNorm)

RMSNorm divides each vector by its root mean square and multiplies by a learned scale. Unlike LayerNorm it doesn't subtract the mean and has no bias.

### Step 4: Give each character a position (RoPE)

Nothing is added to the embeddings. Queries and keys are rotated by an angle that depends on their position, so the score between two characters depends on how far apart they are. Values are not rotated.

### Step 5: Attention with shared key/value heads (GQA)

There are 8 query heads but only 2 key/value heads, each used by 4 query heads. A mask stops every position from looking at later characters.

### Step 6: Feed-forward (SwiGLU)

Two projections from 256 to 680: one goes through SiLU and acts as a gate on the other, then a third projection brings the result back to 256.

### Step 7: Pick the next character

The scores for the last position go through one of these:

- greedy (`temperature=0`): always the highest score,
- temperature: below 1 is safer, above 1 is more random,
- top-k: only the k highest scores can be picked.

The chosen character is added to the text and the loop repeats, using the KV cache described in [section 6](#6-the-kv-cache-is-it-correct-and-is-it-faster).

---

## 4. Training

| Setting | Value |
|---|---|
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | 3e-4, constant |
| Batch | 64 sequences of 256 characters (16,384 per step) |
| Gradient clipping | 1.0 |
| Evaluation | every 250 steps, on 20 random validation batches |
| Seed | 1337 |

The run was set to 3,000 steps, but its log ends at step 502. The checkpoint in the repo is from step 500, where validation loss was lowest:

| Step | Train loss | Validation loss | Perplexity | Accuracy |
|---:|---:|---:|---:|---:|
| 0 | 3.8655 | 3.8696 | 47.92 | 14.61% |
| 250 | 1.5292 | 1.6757 | 5.34 | 50.34% |
| **500** | **1.2952** | **1.5224** | **4.58** | **54.89%** |
| 502 | 1.2685 | 1.5308 | 4.62 | 54.59% |

![Training and validation loss over the 502 steps](loss_curve.png)

An earlier run did go to 3,000 steps (`historical_training_history.json`). Validation loss was lowest at step 1,500 (1.4885), then rose to 1.5172 by the end while training loss kept falling to 1.0162. That is overfitting, and it means the step-500 checkpoint still had a little room to improve.

On my M1's GPU a training step takes about 0.83 s (around 19,700 characters per second, timed over 40 steps), so 502 steps is roughly 7 minutes plus evaluation.

---

## 5. Testing and results

### How good is it?

54.8% accuracy doesn't say much alone, so I compared it with simple count tables built from the same training text. Each one predicts the next character from the previous 0, 1 or 2 characters:

| Model | Validation loss | Perplexity | Accuracy |
|---|---:|---:|---:|
| Letter frequencies only | 3.3473 | 28.43 | 14.90% |
| Bigram counts | 2.4819 | 11.96 | 26.98% |
| Trigram counts | 2.0684 | 7.91 | 38.05% |
| **MiniLLaMA** | **1.5272** | **4.61** | **54.82%** |

A perplexity of 4.61 means the model is about as unsure as if it were choosing between 4.6 equally likely characters.

These figures cover the validation text once from start to end. `evaluate.py` uses 50 random batches instead and gives almost the same result (1.5259, 4.60, 54.80%). The 1.5224 in the training table is a bit lower because it comes from only 20 batches, and it is the number the checkpoint was picked on.

### What the text looks like

Same prompt (`ROMEO:` and a new line) and `seed=1337` each time, first lines only:

| Setting | Output | What I see |
|---|---|---|
| Greedy | And the season of the season of the sea, / And the seas of the seas, and the seas, | Stuck in a loop straight away |
| Temperature 0.7 | Come, here's now you lies up the mind; / Lest with the wisdom to the singer of sees | Mostly real words, little meaning |
| Temperature 1.0 | Carllan thee, passage rolence when thou poor plain. | Some invented words |
| Temperature 1.3 | Cprulan thede.' Eivingrzes nate wail, for any this. | Falls apart |
| Top-k 10, temperature 1.0 | Then an the peers and boldly heaven, / That answer-boe and bid with this bastand | Close to 0.7, a bit looser |

Temperature 0.7 with top-k 10 is what I'd use. It produced the sample at the top of this page.

### Automated tests

26 pytest tests cover the model (shapes, parameter count, shared weights), the KV cache, checkpoint save and load, and generation:

```bash
python -m pytest tests/
```

---

## 6. The KV cache: is it correct, and is it faster?

Without a cache, every new character means running the whole text through the model again. With it, the prompt is processed once, each layer keeps its keys and values, and each new character needs a pass over just that character.

Only the 2 real key/value heads are stored and they are copied out to 8 when needed. A full cache is 0.5 MB; with 8 separate heads it would be 2 MB.

### Is it correct?

I fed validation text through the trained model one character at a time and compared the scores with a single full pass:

| Length | Largest difference in any score |
|---:|---:|
| 8 | 5.7e-6 |
| 32 | 6.2e-6 |
| 128 | 7.9e-6 |
| 256 | 1.1e-5 |

That is normal 32-bit rounding. Greedy output is also identical with and without the cache for 600 characters, well past the 256-character context.

### Is it faster?

200 characters from the prompt `ROMEO:`, greedy, average of 5 runs after warmup, on an Apple M1 with PyTorch 2.8.0:

| Device | Without cache | With cache | Speedup |
|---|---:|---:|---:|
| CPU | 182 char/s | 682 char/s | 3.74x |
| GPU (MPS), 1st try | 57 char/s | 76 char/s | 1.34x |
| GPU (MPS), 2nd try | 51 char/s | 78 char/s | 1.54x |
| GPU (MPS), 3rd try | 46 char/s | 64 char/s | 1.37x |

That surprised me: the CPU is about 9 times faster than the GPU here. My best explanation is that the model is so small that starting work on the GPU costs more than the work itself. A pass over 128 characters takes about as long on the GPU as one over 32, which fits, but I haven't profiled it. The GPU results also move around between runs, so I list all three instead of the best one.

**The weak spot is long output.** Once the text passes 256 characters the oldest one has to drop out, every position shifts, and the cache is rebuilt for each new character. For 600 characters on the CPU the overall speedup is only 1.06x (3.66 s without the cache, 3.44 s with it), while a 200-character run timed the same way gave 3.47x.

---

## 7. Setup and running

```bash
# 1. Clone
git clone https://github.com/RaviShankar000/miniLLaMA.git
cd miniLLaMA

# 2. Virtual environment + dependencies
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Generate text

```python
from config import MiniLLaMAConfig
from model import MiniLLM
from tokenizer import CharTokenizer
from checkpoint import load_checkpoint
from generate import generate_text

model = MiniLLM(**MiniLLaMAConfig().model_dict())
load_checkpoint("MiniLLaMA_best.pt", model=model)

print(generate_text(model, CharTokenizer(), "ROMEO:\n",
                    max_new_tokens=200, temperature=0.7, top_k=10, seed=1337))
```

### Train

Training writes over `MiniLLaMA_best.pt` by default, so give it another name to keep the one in the repo. `training_history.json` and `loss_curve.png` are overwritten either way.

```bash
python train.py --steps 1500 --checkpoint my_model.pt
python train.py --steps 3000 --checkpoint my_model.pt --resume my_model_last.pt
```

`my_model.pt` is the best checkpoint so far and `my_model_last.pt` is the one from the latest evaluation.

### Main options

| Option | Default | Used by |
|---|---|---|
| `--device` | `auto` (CUDA, then MPS, then CPU) | all three scripts |
| `--checkpoint` | `MiniLLaMA_best.pt` | all three; for `train.py` it's the output file |
| `--steps`, `--batch_size`, `--learning_rate` | 3000, 64, 3e-4 | `train.py` |
| `--eval_steps` | 50 | `evaluate.py` |
| `--prompt`, `--gen_len` | `ROMEO:`, 200 | `benchmark_inference.py` |

---

## 8. Project structure

```
miniLLaMA/
├── config.py                  # model and training settings
├── tokenizer.py               # characters ↔ ids
├── model.py                   # the model, including the cached attention
├── generate.py                # sampling, generation with and without the cache
├── train.py                   # training loop, evaluation, loss plot
├── evaluate.py                # loss, perplexity, accuracy
├── benchmark_inference.py     # speed with and without the cache
├── checkpoint.py              # save and load
├── tests/                     # pytest suite
├── shakespeare.txt            # the dataset
├── MiniLLaMA_best.pt          # trained checkpoint (step 500)
├── training_history.json      # losses from this run and the earlier one
├── historical_training_history.json   # the earlier 3,000-step run
├── loss_curve.png
├── decoding_samples.json      # older samples (no seed saved)
├── Untitled30 (1).ipynb       # notebook walking through the project
└── make_notebook.py           # generates the notebook
```

---

## 9. Design decisions and tradeoffs

| Decision | What I chose | Why, and what it costs |
|---|---|---|
| Tokens | Single characters | No tokenizer to train and a tiny output layer. The cost is that the model has to learn spelling first, and 256 tokens of context is only a few lines of text. |
| Key/value heads | 2, shared by 8 query heads | The cache is 4 times smaller. At this size that only saves 1.5 MB, so it's here because LLaMA-style models do it. I haven't compared the accuracy with 8 full heads. |
| Feed-forward size | 680 | SwiGLU has three matrices instead of two, so the usual 4x width is cut to about 8/3 to keep the parameter count similar. |
| Shared embedding and output weights | Yes | Saves 16,640 parameters, under 1% here. It matters far more with a large vocabulary. |
| Dropout | 0 | Fine for 500 steps. The longer run overfits after 1,500, so it would need some. |
| Full context | Rebuild the cache on every step | Gives exactly the same text as running without a cache. The cost is losing nearly all the speedup on long outputs. |
| Loading checkpoints | `weights_only=True` | A downloaded checkpoint can't run code on your machine. |

---

## 10. Problems I ran into

- **The KV cache went wrong after 256 characters.** When the context filled up, the cache was rebuilt from text that already included the newest character, and then that character was fed in again. The model saw it twice, and the output drifted away from the uncached version. The tests missed it because they only generated short text. The fix was one line in `generate.py`.
- **The first test for that bug didn't catch it.** It compared the greedy output of a small untrained model, and it passed on the broken code too. The test now feeds the same varied characters down both paths and compares the scores at every step. I ran it against the old code to make sure it fails there.
- **Resuming repeated old steps.** Only the best checkpoint was saved, so resuming went back to the best step instead of the last one, and the saved random state was never restored. Training now also writes a `_last.pt` file and restores the random state.
- **Some numbers in my first README were wrong.** It claimed about 76,000 characters per second for training; when I timed it again I got 19,700. I measured the speeds again for this version and dropped what I couldn't back up.

---

## 11. Limitations and what I'd improve

- The text is grammatical only in short stretches. A longer run would help a little (the earlier one reached 1.4885), but a model this small on 1 MB of text won't write sensible paragraphs.
- The checkpoint stopped early. I'd train for about 1,500 steps with some dropout and a learning rate that decays.
- The cache hardly helps on long outputs. Dropping a block of old characters at once, instead of one per step, would mean far fewer rebuilds, but the text would no longer match the uncached version exactly.
- The cache grows by copying itself on every step (`torch.cat`). Reserving the full 256 positions up front would avoid that.
- Validation text was also used to pick the checkpoint, so its loss is slightly optimistic. A separate test split would fix that.
- I checked resuming with a short run by hand; there's no automated test for it yet.
- All speeds come from one laptop. I haven't timed it on an NVIDIA GPU.
