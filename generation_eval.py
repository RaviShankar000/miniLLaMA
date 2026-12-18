"""
Measure the text the model writes, not just how well it predicts.

The prompts are 20 speeches spread evenly through the validation split: a
speaker line and the first line of the speech. For each prompt every setting
writes 500 characters, and the 500 characters that really follow in the file
are scored the same way, as a reference. Sample i uses seed 1000 + i in every
setting.

python generation_eval.py             # about 4 minutes on an M1, writes results/generation.json
python generation_eval.py --report    # re-score the saved samples and print the table
python generation_eval.py --samples   # the sample table in the README (prompt "ROMEO:", seed 1337)
"""

import argparse
import json
import os
import random
import re
import statistics
import time
from collections import Counter, defaultdict
from typing import List, Optional, Sequence, Tuple

import torch

from analysis import play_bounds, read_text, speaker_labels
from config import ROOT, BEST_CHECKPOINT, RUN1_CHECKPOINT
from evaluate import load_model
from generate import generate_text, generate_with_cache
from tokenizer import CharTokenizer

LENGTH = 500
N_PROMPTS = 20
LOOP = 40  # the same 40 or more characters twice in one sample counts as a loop
RESULTS = os.path.join(ROOT, "results", "generation.json")

# label, checkpoint, temperature, top-k
SETTINGS = [
    ("Greedy", BEST_CHECKPOINT, 0.0, None),
    ("Temperature 0.7", BEST_CHECKPOINT, 0.7, None),
    ("Temperature 0.7, top-k 10", BEST_CHECKPOINT, 0.7, 10),
    ("Temperature 1.0", BEST_CHECKPOINT, 1.0, None),
    ("Temperature 1.0, top-k 10", BEST_CHECKPOINT, 1.0, 10),
    ("Temperature 1.3", BEST_CHECKPOINT, 1.3, None),
    ("Run 1, temperature 0.7, top-k 10", RUN1_CHECKPOINT, 0.7, 10),
]

# "PROSPERO:", "First Citizen:", "KING RICHARD III:", "Senators, &C:"
SPEAKER = re.compile(r"[A-Z][A-Za-z' ,&.-]*:")


def words(text: str) -> List[str]:
    """Lower-case words, keeping apostrophes inside a word ("answer'd") but not around it."""
    out = []
    for w in re.findall(r"[A-Za-z']+", text):
        w = w.strip("'").lower()
        if w:
            out.append(w)
    return out


def repeated_ngram_share(tokens: Sequence[str], n: int = 4) -> float:
    """Share of the n-grams that already appeared earlier in the same text (0 = no repeats)."""
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def longest_repeat(text: str) -> int:
    """Length of the longest stretch of characters that occurs twice (the copies may overlap)."""
    order = sorted(range(len(text)), key=lambda i: text[i:])
    best = 0
    for a, b in zip(order, order[1:]):
        k = 0
        while a + k < len(text) and b + k < len(text) and text[a + k] == text[b + k]:
            k += 1
        best = max(best, k)
    return best


def turns_and_lines(text: str) -> Tuple[List[str], List[str]]:
    """
    Split text into the first lines of turns (the line after a blank line, which
    should be a speaker line) and dialogue lines. The last line is dropped
    because a sample can stop in the middle of it.
    """
    firsts, dialogue, after_blank = [], [], False
    for line in text.split("\n")[:-1]:
        if line == "":
            after_blank = True
            continue
        (firsts if after_blank else dialogue).append(line)
        after_blank = False
    return firsts, dialogue


def ks_distance(a: Sequence[int], b: Sequence[int]) -> Optional[float]:
    """Largest gap between two cumulative distributions: 0 is the same shape, 1 no overlap."""
    if not a or not b:
        return None
    top = max(max(a), max(b)) + 1
    ca = torch.bincount(torch.tensor(a), minlength=top).cumsum(0) / len(a)
    cb = torch.bincount(torch.tensor(b), minlength=top).cumsum(0) / len(b)
    return (ca - cb).abs().max().item()


def pick_prompts(val_text: str, n: int = N_PROMPTS, length: int = LENGTH) -> List[Tuple[str, str]]:
    """n (prompt, real continuation) pairs from speeches spread evenly through the validation text."""
    usable = len(val_text) - length - 1000
    pairs = []
    for i in range(n):
        start = val_text.find("\n\n", i * usable // n) + 2  # the next speech
        first_line_end = val_text.index("\n", val_text.index("\n", start) + 1)
        pairs.append((val_text[start : first_line_end + 1],
                      val_text[first_line_end + 1 : first_line_end + 1 + length]))
    return pairs


class TrigramSampler:
    """Writes text by sampling from raw trigram counts, falling back to bigram and single-letter counts."""

    def __init__(self, text: str):
        self.tri, self.bi = defaultdict(Counter), defaultdict(Counter)
        self.uni = Counter(text)
        for a, b, c in zip(text, text[1:], text[2:]):
            self.tri[a + b][c] += 1
        for a, b in zip(text, text[1:]):
            self.bi[a][b] += 1

    def generate(self, prompt: str, length: int, seed: int) -> str:
        rng, out = random.Random(seed), prompt
        for _ in range(length):
            counts = self.tri.get(out[-2:]) or self.bi.get(out[-1:]) or self.uni
            chars, weights = zip(*counts.items())
            out += rng.choices(chars, weights)[0]
        return out[len(prompt) :]


@torch.no_grad()
def continue_prompt(model, tokenizer, prompt: str, temperature: float, top_k, seed: int) -> str:
    torch.manual_seed(seed)
    idx = torch.tensor([tokenizer.encode(prompt)])
    out = generate_with_cache(model, idx, max_new_tokens=LENGTH, temperature=temperature, top_k=top_k)
    return tokenizer.decode(out[0, idx.shape[1] :].tolist())


def scoring_context() -> dict:
    """What the samples are compared with. Everything comes from the training text,
    except the cast of The Taming of the Shrew, the play all 20 prompts come from."""
    text, a, _ = read_text()
    train_text = text[:a]
    shrew, tempest = play_bounds(text)
    _, dialogue = turns_and_lines("\n\n" + train_text)
    return {
        "words": set(words(train_text)),
        "speakers": speaker_labels(train_text),
        "shrew_speakers": speaker_labels(text[shrew:tempest]),
        "line_lengths": [len(line) for line in dialogue],
    }


def speaker_lines(sample: str) -> List[str]:
    return [f for f in turns_and_lines(sample)[0] if SPEAKER.fullmatch(f)]


def score(samples: List[str], ctx: dict) -> dict:
    train_words, train_speakers, train_lengths = ctx["words"], ctx["speakers"], ctx["line_lengths"]
    longest = [longest_repeat(s) for s in samples]
    all_words = [w for s in samples for w in words(s)]
    firsts, dialogue = [], []
    for s in samples:
        f, d = turns_and_lines(s)
        firsts += f
        dialogue += d
    speakers = [f for f in firsts if SPEAKER.fullmatch(f)]
    lengths = [len(line) for line in dialogue]
    pairs = []  # consecutive speaker lines within one sample
    for s in samples:
        names = speaker_lines(s)
        pairs += list(zip(names, names[1:]))
    # A character the model knows from training who never speaks in Shrew
    from_other_play = lambda n: n in train_speakers and n not in ctx["shrew_speakers"]
    other_play = [any(from_other_play(n) for n in speaker_lines(s)) for s in samples]
    first_other = [bool(speaker_lines(s)) and from_other_play(speaker_lines(s)[0]) for s in samples]
    return {
        "repeated_word_4grams": 100 * statistics.mean(repeated_ngram_share(words(s)) for s in samples),
        "samples_with_loop": sum(n >= LOOP for n in longest),
        "longest_repeat_median": statistics.median(longest),
        "known_words": 100 * sum(w in train_words for w in all_words) / len(all_words),
        "turns": len(firsts),
        "turns_with_speaker_line": 100 * len(speakers) / len(firsts) if firsts else None,
        "known_speakers": 100 * sum(s in train_speakers for s in speakers) / len(speakers) if speakers else None,
        "same_speaker_twice": 100 * sum(x == y for x, y in pairs) / len(pairs) if pairs else None,
        "samples_with_another_play": sum(other_play),
        "first_speaker_from_another_play": sum(first_other),
        "mean_line_length": statistics.mean(lengths) if lengths else None,
        "line_length_ks": ks_distance(lengths, train_lengths),
        "invented_words": Counter(w for w in all_words if w not in train_words).most_common(12),
        "invented_speakers": Counter(s for s in speakers if s not in train_speakers).most_common(6),
    }


def run():
    text, a, b = read_text()
    train_text, val_text = text[:a], text[a:b]
    prompts = pick_prompts(val_text)
    tokenizer = CharTokenizer()

    rows = [("Real text (what follows in the file)", [cont for _, cont in prompts])]
    trigram = TrigramSampler(train_text)
    rows.append(("Trigram counts", [trigram.generate(p, LENGTH, 1000 + i) for i, (p, _) in enumerate(prompts)]))
    models = {}
    for label, path, temperature, top_k in SETTINGS:
        t0 = time.time()
        model = models.setdefault(path, load_model(path))
        rows.append((label, [continue_prompt(model, tokenizer, p, temperature, top_k, 1000 + i)
                             for i, (p, _) in enumerate(prompts)]))
        print(f"{label}: {time.time() - t0:.0f}s", flush=True)

    return rescore({
        "length": LENGTH,
        "prompts": [p for p, _ in prompts],
        "rows": [{"text": label, "samples": samples} for label, samples in rows],
    })


def rescore(results: dict) -> dict:
    """Score the saved samples (cheap) and save the scores next to them."""
    ctx = scoring_context()
    results["rows"] = [{"text": r["text"], **score(r["samples"], ctx), "samples": r["samples"]}
                       for r in results["rows"]]
    with open(RESULTS, "w") as f:
        json.dump(results, f, indent=1)
    return results


def report(results: dict):
    fmt = lambda v, spec: "n/a" if v is None else format(v, spec)
    print(f"\n{len(results['prompts'])} prompts from the validation split, {results['length']} characters each\n")
    print("| Text | Repeated word 4-grams | Samples with a loop | Words found in training | Same speaker twice in a row "
          "| Samples that drift into another play | Speaker names from training | Turns that start with a speaker line "
          "| Dialogue line length | Line lengths vs training (KS) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in results["rows"]:
        n = len(r["samples"])
        print(f"| {r['text']} | {r['repeated_word_4grams']:.1f}% | {r['samples_with_loop']} of {n} "
              f"| {r['known_words']:.1f}% | {fmt(r['same_speaker_twice'], '.0f')}% | {r['samples_with_another_play']} of {n} "
              f"| {fmt(r['known_speakers'], '.0f')}% | {fmt(r['turns_with_speaker_line'], '.0f')}% ({r['turns']} turns) "
              f"| {fmt(r['mean_line_length'], '.1f')} | {fmt(r['line_length_ks'], '.2f')} |")
    print("\nSamples whose first new speaker is from another play:")
    for r in results["rows"]:
        print(f"  {r['text']}: {r['first_speaker_from_another_play']} of {len(r['samples'])}")
    print("\nMost common words not in the training text:")
    for r in results["rows"]:
        print(f"  {r['text']}: {', '.join(w for w, _ in r['invented_words'][:8])}")
    print("\nSpeaker names not in the training text:")
    for r in results["rows"]:
        if r["invented_speakers"]:
            print(f"  {r['text']}: {', '.join(f'{s} ({n})' for s, n in r['invented_speakers'])}")


def samples():
    """The sample table in the README: prompt "ROMEO:" and a new line, seed 1337, 300 characters."""
    model, tokenizer = load_model(BEST_CHECKPOINT), CharTokenizer()
    for label, temperature, top_k in (("Greedy", 0.0, None), ("Temperature 0.7", 0.7, None),
                                      ("Temperature 1.0", 1.0, None), ("Temperature 1.3", 1.3, None),
                                      ("Top-k 10, temperature 1.0", 1.0, 10),
                                      ("Top-k 10, temperature 0.7", 0.7, 10)):
        print(f"=== {label}")
        print(generate_text(model, tokenizer, "ROMEO:\n", max_new_tokens=300,
                            temperature=temperature, top_k=top_k, seed=1337), "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--report", action="store_true", help="Only print the table from results/generation.json")
    p.add_argument("--samples", action="store_true", help="Print the README's sample table")
    args = p.parse_args()
    if args.samples:
        samples()
    elif args.report:
        with open(RESULTS) as f:
            report(rescore(json.load(f)))
    else:
        report(run())
