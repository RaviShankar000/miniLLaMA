# MiniLLaMA: A Small LLaMA-Style Language Model in PyTorch

[![tests](https://github.com/RaviShankar000/miniLLaMA/actions/workflows/tests.yml/badge.svg)](https://github.com/RaviShankar000/miniLLaMA/actions/workflows/tests.yml)

MiniLLaMA is a 2.76M-parameter character-level language model that I wrote from scratch in PyTorch, with the same parts as Meta's LLaMA, and trained on 1 MB of Shakespeare on my laptop. Loaded into Hugging Face's LLaMA code, its weights give the same scores to within 0.000013, and on text it never saw it predicts the next character correctly 56.1% of the time, against 37.6% for a trigram table. Give it the start of a line and it keeps writing, one character at a time:

```
ROMEO:
The land can fear the bold as we are answer'd,
And shall be this true, thou wouldst confirm.

FRIAR LAURENCE:
I say, go to: provoke not my sovereign:
```

In short:

- **Every part is written out in plain PyTorch.** RMSNorm, rotary position embeddings, grouped query attention, SwiGLU, tied embeddings and the KV cache are all in `model.py`, with no model library behind them.
- **I tested which parts matter** by swapping each one out and retraining three times. RoPE and SwiGLU each add 1.5 to 1.6 points of accuracy; RMSNorm and grouped query attention don't help accuracy at this size ([section 6](#6-which-parts-actually-help)).
- **I measured what it writes, not just what it predicts.** It only loops when decoding is greedy, and 98.9% of its words are real at the settings I use, but it forgets which play it's in and often gives one speaker two speeches in a row ([what it gets wrong](#what-it-gets-wrong)).
- **I found out why its test score is worse than its validation score.** Most of the test text is *The Tempest*, which isn't in the training text at all, and 82% of the extra loss is on its character names, which the model has never seen ([section 5](#why-test-is-worse-than-validation-an-unseen-play-and-unseen-names)).
- **Honest speed numbers.** The KV cache makes generation about 3.4x faster on the CPU, only 1.2x to 1.4x on the Mac's GPU, and hardly helps once the output is much longer than 256 characters.
- **64 automated tests**, run by GitHub Actions on Python 3.9 and 3.12, and a script for every number in this README ([section 8](#reproduce-every-number)).

**Live app (Streamlit):** https://minillama-cx9fu22epjnt3x3vdmdskj.streamlit.app/ (last checked working on 18 December 2026)

It runs on Streamlit's free hosting, which is slower than my laptop: about 220 characters a second, and 2.4 times faster with the KV cache than without it. If nobody has opened it for a while it may be asleep, and waking it up takes a little while.

![26-second demo: an example prompt, what it wrote and how sure it was of each character, playing through its choices, the greedy loop and its fix, and the speed with and without the KV cache](assets/demo.gif)

26 seconds, recorded on my laptop: an example prompt, what it wrote and how sure it was of each character, playing through its choices one character at a time, the greedy loop and its fix, and the speed with and without the KV cache.

## Quick start

Try it in the live app above, or run it on your own machine. You need Python 3.9+. The trained checkpoint and the dataset are in the repo, so nothing has to be trained first:

```bash
git clone https://github.com/RaviShankar000/miniLLaMA.git && cd miniLLaMA
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
python evaluate.py
```

Things to try:

| Run | What you should see |
|---|---|
| `streamlit run app.py` | A page where you type a prompt and watch the model write |
| `python evaluate.py` | Test loss 1.5769, perplexity 4.84, accuracy 56.05% |
| `python benchmark_inference.py --device cpu` | Generation speed with and without the KV cache |
| The Python snippet in [section 8](#8-setup-and-running) | The ROMEO text above |

---

## Contents

1. [What I built](#1-what-i-built)
2. [Architecture](#2-architecture)
3. [How each step is done](#3-how-each-step-is-done)
4. [Training](#4-training)
5. [Testing and results](#5-testing-and-results)
6. [Which parts actually help?](#6-which-parts-actually-help)
7. [The KV cache: is it correct, and is it faster?](#7-the-kv-cache-is-it-correct-and-is-it-faster)
8. [Setup and running](#8-setup-and-running)
9. [Project structure](#9-project-structure)
10. [Design decisions and tradeoffs](#10-design-decisions-and-tradeoffs)
11. [Problems I ran into](#11-problems-i-ran-into)
12. [Limitations and what I'd improve](#12-limitations-and-what-id-improve)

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
| Comparison with Hugging Face's LLaMA | `compare_hf.py` |
| Swapping parts out to see what they do | `ablation.py` |
| Measuring the text it writes | `generation_eval.py` |
| The numbers behind the other tables in this README | `analysis.py` |
| Speed benchmark | `benchmark_inference.py` |
| Web page for trying it | `app.py` |

PyTorch does the tensors and gradients, Matplotlib draws the loss curve and Streamlit runs the page. The tests also need pytest and Hugging Face's transformers, which is only there to compare against.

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
| Dropout | 0.2, during training only |

Where the 2,763,264 parameters are:

| Part | Parameters | Share |
|---|---:|---:|
| Embedding and output layer (shared) | 16,640 | 0.6% |
| Attention, 4 layers | 655,360 | 23.7% |
| SwiGLU, 4 layers | 2,088,960 | 75.6% |
| RMSNorm weights | 2,304 | 0.1% |
| **Total** | **2,763,264** | |

That is 11.05 MB as 32-bit floats. The checkpoint file is about the same size, since it holds only the weights and settings.

---

## 3. How each step is done

### Step 1: Load and split the data

`data/shakespeare.txt` is Andrej Karpathy's Tiny Shakespeare, the `data/tinyshakespeare/input.txt` file from his char-rnn repository (I checked that the two are identical byte for byte). It has 1,115,394 characters. The first 90% (1,003,854) is for training, the next 5% (55,770) for validation and the last 5% (55,770) for testing. I split by position, so each part is a separate stretch of the file. Validation decides which checkpoint to keep. The test part is only for scoring the finished model.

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

The chosen character is added to the text and the loop repeats, using the KV cache described in [section 7](#7-the-kv-cache-is-it-correct-and-is-it-faster).

---

## 4. Training

| Setting | Value |
|---|---|
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | climbs to 1e-3 over 100 steps, then falls along a cosine curve to 1e-4 |
| Steps | 2,000 |
| Batch | 64 sequences of 256 characters (16,384 per step) |
| Dropout | 0.2 |
| Gradient clipping | 1.0 |
| Evaluation | every 250 steps, on the whole validation split |
| Seed | 1337 |

| Step | Train loss | Validation loss | Perplexity | Accuracy |
|---:|---:|---:|---:|---:|
| 250 | 1.5352 | 1.6270 | 5.09 | 51.68% |
| 500 | 1.3627 | 1.4765 | 4.38 | 55.72% |
| 750 | 1.2642 | 1.4238 | 4.15 | 57.43% |
| 1000 | 1.2047 | 1.3976 | 4.05 | 58.12% |
| 1250 | 1.1557 | 1.3863 | 4.00 | 58.60% |
| 1500 | 1.1178 | 1.3831 | 3.99 | 59.15% |
| **1750** | **1.0896** | **1.3766** | **3.96** | **59.41%** |
| 2000 | 1.0711 | 1.3794 | 3.97 | 59.39% |

The checkpoint in the repo is from step 1,750, where validation loss was lowest.

![Training and validation loss](assets/loss_curve.png)

### It took three tries

| Run | Settings | Best validation loss | What happened |
|---|---|---:|---|
| 1 | Constant 3e-4, no dropout | 1.4650 | Stopped after 502 steps, so it was undertrained |
| 2 | Warmup and cosine, dropout 0.1 | 1.4085 | Best at step 1,000, then overfitted |
| 3 | Warmup and cosine, dropout 0.2 | **1.3766** | The one I kept |

In run 2 the training loss kept falling after step 1,000 (1.13 to 0.94) while the validation loss rose from 1.4085 to 1.4631. The model had started memorising the plays, so I stopped it at about 1,900 steps and raised the dropout. The logs for all three are in `results/`, and run 1's checkpoint is `checkpoints/MiniLLaMA_500steps.pt`.

All three are scored on the 5% validation split used now. Run 1 was trained before I made that split, and its log shows 1.5224 at step 500. That was measured on 20 random batches from the old 10% holdout, which is now the validation and test parts together, so the two numbers aren't comparable. Rescored on the new split, the same checkpoint gets 1.4650.

A training step with dropout takes about 0.9 s on my M1's GPU, so 2,000 steps is roughly 30 minutes plus evaluation.

---

## 5. Testing and results

### How good is it?

An accuracy figure doesn't say much alone, so I compared the model with simple count tables built from the same training text. Each one predicts the next character from the previous 0, 1 or 2 characters. These are the scores on the validation and test splits:

| Model | Validation loss | Validation accuracy | Test loss | Test perplexity | Test accuracy |
|---|---:|---:|---:|---:|---:|
| Letter frequencies only | 3.3332 | 15.19% | 3.3620 | 28.85 | 14.60% |
| Bigram counts | 2.4746 | 26.91% | 2.4895 | 12.05 | 27.07% |
| Trigram counts | 2.0385 | 38.50% | 2.0990 | 8.16 | 37.60% |
| MiniLLaMA, run 1 (500 steps) | 1.4650 | 56.32% | 1.5915 | 4.91 | 53.16% |
| **MiniLLaMA, final** | **1.3766** | **59.41%** | **1.5769** | **4.84** | **56.05%** |

A perplexity of 4.84 means the model is about as unsure as if it were choosing between 4.8 equally likely characters.

### Why test is worse than validation: an unseen play and unseen names

The final model scores 1.3766 on validation and 1.5769 on test, a gap of 0.20. Picking the checkpoint on validation can explain only a little of that. The rest comes from what's in the test text. Splitting the test loss into tenths:

| Part of the test split | 1st | 2nd | 3rd | 4th | 5th | 6th | 7th | 8th | 9th | 10th |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Final model | 1.30 | 1.30 | 1.25 | 1.41 | 1.67 | 1.63 | 1.75 | 1.63 | 1.99 | 1.83 |
| Run 1 | 1.39 | 1.39 | 1.35 | 1.48 | 1.67 | 1.66 | 1.72 | 1.64 | 1.87 | 1.74 |

Who is speaking in each part of the file:

- **Validation and the first 38% of the test split** are *The Taming of the Shrew*. The play starts at 86.6% of the file, with the Christopher Sly scenes that frame it, well before the training text ends at 90%. So its opening acts, characters and style are in the training data.
- **The last 62% of the test split** (the last 3.1% of the file, 34,655 characters) is *The Tempest*, from the storm scene that opens it to partway through Act 2, where this copy of the file ends. None of its 14 speaker labels (Prospero, Miranda, Ariel, Caliban, Ferdinand, Gonzalo, Sebastian, Antonio, Alonso, Adrian, Francisco, Master, Boatswain, Mariners) is used as a speaker anywhere in the training text, and none of its 592 lines of 30 or more characters appears there either. The word "Antonio" does occur twice in training, both times in *Shrew*, where Petruchio names his late father. So the model has never seen any of this play.

*The Tempest* starts 80% of the way through the 4th tenth, which is why that tenth already rises, and the 5th is the first one that is all *Tempest*. To find out where the second jump, at the 9th and 10th, comes from, I split each tenth into the speaker lines (like `PROSPERO:`, the line after each blank line) and everything else:

| Tenths of the test split | Speaker names, run 1 | Speaker names, final | Everything else, run 1 | Everything else, final |
|---|---:|---:|---:|---:|
| 1 to 3 (*Shrew*) | 0.92 to 1.16 | 0.73 to 1.17 | 1.41 to 1.43 | 1.31 to 1.35 |
| 4 (*Shrew*, with *The Tempest* starting in its last 20%) | 1.63 | 1.77 | 1.47 | 1.38 |
| 5 to 10 (*Tempest*) | 3.77 to 4.03 | 5.18 to 5.60 | 1.53 to 1.58 | 1.44 to 1.53 |

In *Shrew* the speaker names are the easiest part of the text, cheaper than the dialogue. In *The Tempest*, comparing the two within each tenth, the names cost about 2.5 times as much as the dialogue for run 1 and 3.5 to 3.8 times for the final model, so the penalty grew with training. Tenths 9 and 10 are a quick back-and-forth between Sebastian, Antonio and Gonzalo, so names make up 11.9% and 9.2% of the characters there, against 3.4% to 5.9% in the rest of *The Tempest*. The second jump comes from that and not from harder dialogue.

Put together: if *The Tempest*'s speaker lines cost what its dialogue costs, the test loss would be 1.4132 instead of 1.5769, so the unseen names account for 82% of the 0.20 gap with validation.

It also changes what the test score says. On the dialogue of *The Tempest*, the final model is better than run 1. It's worse only on the new names, where it confidently guesses a name it knows.

The count tables point the same way on a smaller scale: the trigram table goes from 2.0385 on validation to 2.0990 on test.

### Right more often, but overconfident

Training properly helped less than the validation numbers suggest. Test accuracy went up by 2.9 points, but test loss improved by only about 1%. I checked where the loss comes from on the test split:

| | Run 1 | Final |
|---|---:|---:|
| Average loss when the top guess is right | 0.390 | 0.292 |
| Average loss when the top guess is wrong | 2.955 | 3.216 |
| Average confidence in its top guess | 58.4% | 65.1% |
| Accuracy | 53.16% | 56.05% |
| Calibration error (ECE, 10 bins) | 0.052 | 0.091 |

The final model is more confident overall, which pays off when it's right but costs more when it's wrong. On test, its average confidence is 9 points above its accuracy, against 5 points for run 1 (ECE, which compares confidence and accuracy within each band of confidence, is 0.091 against 0.052). The section above shows where most of that comes from: speaker names it has never seen.

### Is it really LLaMA?

`compare_hf.py` copies my weights into Hugging Face's `LlamaForCausalLM` and runs both on the same test text:

| Check | Result |
|---|---:|
| Largest difference in any score, over 16,384 characters | 1.3e-5 |
| Same top choice | 100% |
| Same 200 greedy characters | yes |

The two store RoPE differently. Mine rotates neighbouring pairs of numbers, and theirs pairs the first half of a head with the second half, so the query and key weights have to be reordered first. Without that step the scores are off by as much as 19.4, so the check does notice mistakes. It also means the losses in this README would come out the same if computed with Hugging Face's model, so they aren't the result of a bug in my forward pass.

### What the text looks like

Same prompt (`ROMEO:` and a new line) and `seed=1337` each time, first lines only:

| Setting | Output | What I see |
|---|---|---|
| Greedy | The state is the matter of the sea-side, / And then the sea of the sea of the sea, | Stuck in a loop by the second line |
| Temperature 0.7 | The land can fear the root is even and / Though thy father bid thee to be a fool | Real words, little meaning |
| Temperature 1.0 | Canst hell deny Edward's sun he was bone: | Looser, with the odd invented word later on ("forestance") |
| Temperature 1.3 | Canst helcome. / ESCALUS: / Go; get a jount: and this is it bitter, tell, | Spelling starts to fall apart |
| Top-k 10, temperature 1.0 | Nay, an hour fear is land that handled / Though thy fearful butts betwixt a fonger man, | Close to temperature 1.0 |

Temperature 0.7 with top-k 10 produced the sample at the top of this page. `python generation_eval.py --samples` prints all of these.

### Measuring what it writes

A few samples don't say much, so I also measured the writing. `generation_eval.py` takes 20 speeches spread through the validation text, gives the model each one's speaker line and first line, and lets it write 500 characters with each setting. The 500 characters that really follow in the file are scored the same way, so every column has a real reference:

| Text | Samples that loop | Repeated word 4-grams | Words found in training | Same speaker twice in a row | Samples that drift into another play | Line lengths vs training (KS) |
|---|---:|---:|---:|---:|---:|---:|
| Real text that follows | 0 of 20 | 0.1% | 95.2% | 0% | 0 of 20 | 0.10 |
| Trigram counts | 0 of 20 | 0.0% | 43.9% | 0% | 1 of 20 | 0.51 |
| Greedy | 17 of 20 | 45.6% | 99.8% | 75% | 11 of 20 | 0.24 |
| Temperature 0.7 | 0 of 20 | 0.0% | 98.8% | 26% | 20 of 20 | 0.09 |
| **Temperature 0.7, top-k 10** | 0 of 20 | 0.1% | 98.9% | 21% | 20 of 20 | 0.07 |
| Temperature 1.0 | 0 of 20 | 0.0% | 96.3% | 11% | 19 of 20 | 0.08 |
| Temperature 1.0, top-k 10 | 0 of 20 | 0.0% | 97.9% | 9% | 20 of 20 | 0.03 |
| Temperature 1.3 | 0 of 20 | 0.0% | 88.8% | 4% | 18 of 20 | 0.12 |
| Run 1, temperature 0.7, top-k 10 | 0 of 20 | 0.0% | 96.8% | 7% | 20 of 20 | 0.15 |

What the columns mean:

- A sample loops if the same 40 or more characters appear twice in it. Repeated word 4-grams is the share of four-word sequences that already appeared earlier in the same sample.
- Words found in training is the share of words that also appear somewhere in the training text. The real text scores lower than the model because it brings in names and words the model has never seen (Curtis, Licio, mustard).
- Same speaker twice in a row is how often two speeches in a row start with the same speaker line.
- All 20 prompts come from *The Taming of the Shrew*, so a sample drifts if it brings in a character the model knows from training who never speaks in that play.
- Line lengths vs training compares the lengths of the dialogue lines with those in the training text (the Kolmogorov-Smirnov distance: 0 means the same spread of lengths). The real text scores 0.10 because one play isn't exactly like the whole file.
- The trigram table rarely writes a real speaker name at all (3% of its speaker lines), so its 0% and 1 of 20 in the speaker columns mean little.

What I take from it:

- Greedy decoding loops in 17 of 20 samples. Every sampling setting I tried stops that.
- Temperature trades spelling for variety: 98.9% of words are real at 0.7 with top-k 10, and 88.8% at 1.3.
- Temperature 1.0 with top-k 10 gives the line lengths closest to the training text's (0.03, where the real continuations score 0.10) and far fewer repeated speakers than 0.7 (9% against 21%), at the cost of a few more made-up words. Temperature 0.7 with top-k 10 gives the most real words. The difference is small, and I still use 0.7 for the samples on this page.
- Against run 1 at the same setting, the final model writes about a third as many made-up words (1.1% against 3.2%) and line lengths much closer to the real ones (0.07 against 0.15), but it gives one speaker two speeches in a row three times as often (21% against 7%). That fits it being more confident, as in the calibration table above.

### What it gets wrong

| Problem | Example | How often |
|---|---|---|
| It forgets which play it's in | A *Shrew* prompt continued by GREMIO, then ANGELO, ISABELLA and DUKE VINCENTIO from *Measure for Measure* | 20 of 20 samples at temperature 0.7, top-k 10; in 17 of them the very first new speaker is from another play |
| One speaker gets two speeches in a row | GREMIO: ... GREMIO: | 21% of consecutive speeches at temperature 0.7, top-k 10 (real text: 0%) |
| Greedy decoding loops | "And then the sea of the sea of the sea," | 17 of 20 greedy samples |
| Made-up words | "downrighteous" and "twelves" at temperature 0.7, "lofks" and "intering" at 1.3 | 1.1% of words at temperature 0.7, top-k 10; 11.2% at 1.3 |
| Made-up speaker names | BMRUTUS:, BAPNFARD:, FRIAR FOBELLA: | 11% of speaker lines at temperature 1.3, none at 1.0 or below |
| It can't predict characters it hasn't seen | The speaker lines of *The Tempest* in the test text | In each tenth of *The Tempest*, they cost 3.5 to 3.8 times as much as the dialogue around them |
| Overconfident on unfamiliar text | On the test split it's 65.1% sure of its top guess on average, but right 56.05% of the time | Calibration table above |
| The sentences don't mean much | "The land can fear the bold as we are answer'd," | Not measured |

The drift into other plays is the one that surprised me most. The prompts are short (one speaker line and one line of the speech), so the model has little to go on, but it also switches plays between speeches inside one sample. The most common outsider is DUKE VINCENTIO from *Measure for Measure*, the play just before *Shrew* in the file, which has a different character called Vincentio.

### Automated tests

64 pytest tests cover the model (shapes, parameter count, shared weights), the KV cache, training and the learning rate schedule, checkpoints and resuming, generation (including that the same seed gives the same text, and empty prompts), the measurements in `generation_eval.py` and `analysis.py`, the web page (run without a browser), and the match with Hugging Face:

```bash
pip install -r requirements-dev.txt
python -m pytest tests/
```

GitHub Actions runs them on Python 3.9 and 3.12 for every push to `main`, then scores the checkpoint and does a 50-step training run.

---

## 6. Which parts actually help?

To see whether the LLaMA parts are worth it, I swapped each one for the older version it replaced and trained the model again. Every version used run 3's settings (dropout 0.2, peak learning rate 1e-3, 100 warmup steps, cosine decay to 1e-4) but trained for only 1,000 steps, with the learning rate falling over those 1,000 steps instead of 2,000. Each was trained three times, with seeds 1, 2 and 3. The numbers below are averages of the three, scored after the last step, so the full model's 1.3998 isn't the same run as the 1.3976 at step 1,000 in the training table. These are validation scores, so the test split stayed unused:

| Version | Parameters | Validation loss | Accuracy | Change in loss, per seed |
|---|---:|---:|---:|---|
| **Full model** | 2,763,264 | **1.3998** | **58.12%** | |
| 8 key/value heads instead of 2 | 3,156,480 | 1.3889 | 58.49% | -0.0083, -0.0136, -0.0107 |
| LayerNorm instead of RMSNorm | 2,765,568 | 1.3910 | 58.30% | -0.0097, -0.0077, -0.0091 |
| Learned positions instead of RoPE | 2,828,800 | 1.4538 | 56.48% | +0.0575, +0.0583, +0.0463 |
| GELU instead of SwiGLU | 2,763,264 | 1.4455 | 56.59% | +0.0422, +0.0469, +0.0479 |

The full model's three scores were within 0.0025 of each other, and every change went the same way with all three seeds, so I don't think any of this is luck.

- **RoPE and SwiGLU help the most.** Taking either one out costs about 1.5 points of accuracy. The GELU version has the same number of parameters (I made its hidden layer 1.5 times wider), so the gain comes from the gating and not from size.
- **RMSNorm and shared key/value heads don't improve accuracy here.** Both cost a little, less than half a point. That fits why LLaMA uses them: RMSNorm is cheaper to compute, and shared heads make the model and its cache smaller. With 8 full heads this model has 14% more parameters and a 4 times bigger cache.

These were short runs on one small model. A bigger model trained for longer could rank them differently.

---

## 7. The KV cache: is it correct, and is it faster?

Without a cache, every new character means running the whole text through the model again. With it, the prompt is processed once, each layer keeps its keys and values, and each new character needs a pass over just that character.

Only the 2 real key/value heads are stored and they are copied out to 8 when needed. A full cache is 0.5 MB; with 8 separate heads it would be 2 MB.

### Is it correct?

I fed validation text through the trained model one character at a time and compared the scores with a single full pass:

| Length | Largest difference in any score |
|---:|---:|
| 8 | 5.7e-6 |
| 32 | 7.9e-6 |
| 128 | 8.3e-6 |
| 256 | 1.0e-5 |

That is normal 32-bit rounding. Greedy output is also identical with and without the cache for 600 characters, well past the 256-character context.

### Is it faster?

Greedy generation from the prompt `ROMEO:`, average of 5 runs after warmup, on an Apple M1 with PyTorch 2.8.0. I ran everything twice and list both where they differ:

| Device | Length | Without cache | With cache | Speedup |
|---|---:|---:|---:|---:|
| CPU | 200 | 230 to 254 char/s | 764 to 882 char/s | 3.3x to 3.5x |
| CPU | 600 | 136 to 151 char/s | 153 to 167 char/s | 1.1x |
| GPU (MPS) | 200 | 74 to 78 char/s | 91 to 106 char/s | 1.2x to 1.4x |
| GPU (MPS) | 600 | 99 to 113 char/s | 94 to 110 char/s | about 1x, no gain |

That surprised me: the CPU is about 8 times faster than the GPU here. My best explanation is that the model is so small that starting work on the GPU costs more than the work itself. I haven't profiled it to be sure. The GPU numbers also move around more between runs.

**The weak spot is long output.** Once the text passes 256 characters the oldest one has to drop out. The keys and values in the upper layers were computed while that character was still visible, so reusing them would give different scores from a fresh pass. I rebuild the cache for each new character instead, which keeps the output exact but loses most of the speed. On the CPU the speedup drops from about 3.4x for 200 characters to 1.1x for 600, and on the GPU it disappears.

---

## 8. Setup and running

```bash
# 1. Clone
git clone https://github.com/RaviShankar000/miniLLaMA.git
cd miniLLaMA

# 2. Virtual environment + dependencies
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Use the web page

```bash
streamlit run app.py
```

Pick an example prompt or type the start of some text, set the temperature, top-k, length and seed (or tick Greedy), and press **Write**. The **Text** tab shows what it wrote, ready to copy. In the **Confidence** tab your prompt is in red and every other character is as dark as the model was sure of it, so the unsure starts of words look faded.

Under the text are its speed and how many characters the model read. **Compare with and without the cache** writes the same text again without the KV cache and shows both. Over a few tries on my laptop it was 3.0x to 3.7x faster with the cache at 200 characters (206 characters read instead of 21,300) and about 1.3x at 600. That's a little slower than the benchmark, because the page also works out the top 8 for every character.

**How it picked each character** goes through the text one character at a time, with the slider, the ◀ ▶ buttons or **Play**. The character it picked is underlined in the text so far, and below are its 8 favourites with the picked one marked. It isn't always the first choice: in the default `ROMEO:` example, 60 of the 200 characters weren't.

**Show a failure** writes from `ROMEO:` with greedy decoding, which loops on "the sea of the sea", and **Show the fix** writes the same prompt with temperature 0.7 and top-k 10. The page's colours are set in `.streamlit/config.toml`.

### Generate text from Python

```python
from evaluate import load_model
from generate import generate_text
from tokenizer import CharTokenizer

model = load_model("checkpoints/MiniLLaMA_best.pt")

print(generate_text(model, CharTokenizer(), "ROMEO:\n",
                    max_new_tokens=200, temperature=0.7, top_k=10, seed=1337))
```

### Train

Training writes over `checkpoints/MiniLLaMA_best.pt` and `assets/loss_curve.png` by default, so give it other names to keep the ones in the repo:

```bash
python train.py --checkpoint my_model.pt --plot my_loss.png
python train.py --checkpoint my_model.pt --plot my_loss.png --resume my_model_last.pt
```

`my_model.pt` is the best checkpoint so far. `my_model_last.pt` is the one from the latest evaluation, and it also stores the optimizer so an interrupted run can continue.

### Reproduce every number

Apart from the retraining commands, these only read the checkpoints, logs and saved samples in the repo, so on my laptop they give the same numbers every time. Speeds depend on the machine, and generated samples could come out slightly different on another one.

| README section | Command | Time on my M1 |
|---|---|---|
| Validation and test scores (4 and 5) | `python evaluate.py`, and `python evaluate.py --checkpoint checkpoints/MiniLLaMA_500steps.pt` for run 1 | 3 s each |
| Parameter counts (2), count tables, calibration and what the test split contains (5), cache accuracy (7) | `python analysis.py` | 15 s |
| Match with Hugging Face (5) | `python compare_hf.py` (needs `requirements-dev.txt`) | 7 s |
| Text samples (5) | `python generation_eval.py --samples` | 6 s |
| Measuring what it writes, what it gets wrong (5) | `python generation_eval.py`, or `--report` to re-score the saved samples | 7 min, or a few seconds |
| Which parts help (6) | `python ablation.py --report` prints the saved results; `python ablation.py` retrains all 15 | instant, or about 4 h |
| Speed (7) | `python benchmark_inference.py --device cpu --gen_len 200`, then with `--gen_len 600` and `--device mps` | under a minute each |
| Training table and loss curve (4) | `python train.py --checkpoint my_model.pt --plot my_loss.png --history my_history.json` | about 35 min |

I haven't checked that retraining gives exactly the same model. It trained on the Mac's GPU, where some operations aren't guaranteed to give the same result every time, so expect numbers close to these rather than identical.

### Main options

| Option | Default | Used by |
|---|---|---|
| `--device` | `auto` (CUDA, then MPS, then CPU) | `train.py`, `evaluate.py`, `benchmark_inference.py` |
| `--checkpoint` | `checkpoints/MiniLLaMA_best.pt` | the same three and `compare_hf.py`; for `train.py` it's the output file |
| `--steps`, `--batch_size`, `--learning_rate` | 2000, 64, 1e-3 | `train.py` |
| `--dropout`, `--warmup_steps`, `--seed` | 0.2, 100, 1337 | `train.py` |
| `--prompt`, `--gen_len` | `ROMEO:`, 200 | `benchmark_inference.py` |

---

## 9. Project structure

```
miniLLaMA/
├── config.py                  # model and training settings, file locations
├── tokenizer.py               # characters ↔ ids
├── model.py                   # the model, including the cached attention
├── generate.py                # sampling, generation with and without the cache
├── train.py                   # training loop, learning rate schedule, loss plot
├── evaluate.py                # data splits, loss, perplexity, accuracy
├── checkpoint.py              # save and load
├── app.py                     # Streamlit page
├── compare_hf.py              # check against Hugging Face's LLaMA
├── ablation.py                # swap parts out and retrain
├── generation_eval.py         # measure the text it writes
├── analysis.py                # the numbers behind the other tables
├── benchmark_inference.py     # speed with and without the cache
├── data/shakespeare.txt       # the dataset
├── checkpoints/
│   ├── MiniLLaMA_best.pt      # final model (step 1,750)
│   └── MiniLLaMA_500steps.pt  # first model, kept for comparison
├── results/                   # training logs, ablation scores, generated samples
├── assets/                    # loss curve and demo GIF
├── notebooks/walkthrough.ipynb  # the model step by step
├── tests/                     # pytest suite
├── .streamlit/config.toml     # the page's theme
├── .github/workflows/tests.yml
├── requirements.txt           # to run it
├── requirements-dev.txt       # to run the tests and the Hugging Face check
├── .gitignore
└── LICENSE                    # MIT
```

---

## 10. Design decisions and tradeoffs

| Decision | What I chose | Why, and what it costs |
|---|---|---|
| Tokens | Single characters | No tokenizer to train and a tiny output layer. The cost is that the model has to learn spelling first, and 256 tokens of context is only a few lines of text. |
| Key/value heads | 2, shared by 8 query heads | The cache is 4 times smaller. At this size that only saves 1.5 MB, so it's here because LLaMA-style models do it. It does cost a little accuracy ([section 6](#6-which-parts-actually-help)). |
| Feed-forward size | 680 | SwiGLU has three matrices instead of two, so the usual 4x width is cut to about 8/3 to keep the parameter count similar. |
| Shared embedding and output weights | Yes | Saves 16,640 parameters, under 1% here. It matters far more with a large vocabulary. |
| Dropout | 0.2 | With 0.1 the model overfitted after step 1,000. With 0.2 it kept improving until step 1,750 and ended lower (1.3766 against 1.4085). |
| Text longer than 256 characters | Rebuild the cache for every new character | Gives the same text as running without a cache. The cost is losing nearly all the speedup on long outputs. |
| Loading checkpoints | `weights_only=True` | A downloaded checkpoint can't run code on your machine. |

---

## 11. Problems I ran into

- **The KV cache went wrong after 256 characters.** When the context filled up, the cache was rebuilt from text that already included the newest character, and then that character was fed in again. The model saw it twice, and the output drifted away from the uncached version. The tests missed it because they only generated short text. The fix was one line in `generate.py`.
- **The first test for that bug didn't catch it.** It compared the greedy output of a small untrained model, and it passed on the broken code too. The test now feeds the same varied characters down both paths and compares the scores at every step. I ran it against the old code to make sure it fails there.
- **Resuming repeated old steps.** Only the best checkpoint was saved, so resuming went back to the best step instead of the last one, and the saved random state was never restored. Training now also writes a `_last.pt` file and restores the random state.
- **My explanation of the cache rebuild was wrong.** I wrote that the cache can't be reused past 256 characters because every position shifts. RoPE only cares about the distance between characters, so a shift alone wouldn't matter. The real reason is in [section 7](#7-the-kv-cache-is-it-correct-and-is-it-faster).
- **Some numbers in my first README were wrong.** It claimed about 76,000 characters per second for training; when I timed it again I got 19,700. I measured the speeds again for this version and dropped what I couldn't back up.

---

## 12. Limitations and what I'd improve

- It is not a good writer. It picks up speaker names, line breaks and the rhythm of verse, but the sentences don't mean much, and they're grammatical only in short stretches. With 1 MB of training text the model starts overfitting before it can learn much more, so more data would probably help more than more steps.
- Most of the improvement from better training showed up on the validation split. The test loss barely moved.
- The test split is the last 5% of one file, so it covers only two plays: the end of *Shrew* and the start of *The Tempest*. A different split could give quite a different score.
- The cache hardly helps on long outputs. Dropping a block of old characters at once, instead of one per step, would mean far fewer rebuilds, but the text would no longer match the uncached version exactly.
- The cache grows by copying itself on every step (`torch.cat`). Reserving the full 256 positions up front would avoid that.
- The part-swapping runs are short (1,000 steps) and use one model size. A bigger model could rank the parts differently.
- All speeds come from one laptop. I haven't timed it on an NVIDIA GPU.

### With more compute

In 2,000 steps the model reads 2,000 × 16,384 characters, so it sees each character of the training text about 33 times, and with dropout 0.1 it started overfitting after about 1,000 steps. The first limit is data, not model size. A rough rule from DeepMind's Chinchilla paper is about 20 training tokens per parameter, which for 2.76M parameters would be around 55M tokens, against the 1M characters here. So with more compute I'd add text first (the rest of Shakespeare's plays, then other writers of the time) and only then make the model bigger, because a bigger model on the same 1 MB would likely overfit even sooner. I haven't run any of this, so it's a plan, not a result.

## License

MIT, see [LICENSE](LICENSE). The dataset is Andrej Karpathy's Tiny Shakespeare.
