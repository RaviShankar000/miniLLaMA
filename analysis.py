"""
Reproduces the numbers in the README that no other script prints: where the
parameters are, the count-table baselines, calibration, the breakdown of the
test split (which plays, speaker names) and how close the KV cache is to a
full pass.

python analysis.py                  # everything, about a minute on an M1
python analysis.py baselines cache  # or any of: params baselines calibration test-split cache
"""

import argparse
import math
import re
from typing import List, Tuple

import torch
import torch.nn.functional as F

from config import BEST_CHECKPOINT, DATA_PATH, RUN1_CHECKPOINT
from evaluate import get_data_splits, load_model
from generate import generate_no_cache, generate_with_cache

CHECKPOINTS = (("run 1", RUN1_CHECKPOINT), ("final", BEST_CHECKPOINT))
SCORED = 55_552  # characters evaluate.py scores in each split (217 windows of 256)


def read_text(path: str = DATA_PATH) -> Tuple[str, int, int]:
    """The whole file, and where validation and test start (same split as evaluate.py)."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    return text, int(0.90 * len(text)), int(0.95 * len(text))


def speaker_line_spans(text: str) -> List[Tuple[int, int]]:
    """
    Start and end of every speaker line, like "PROSPERO:" or "First Citizen:".
    In this file a speaker line is the first line of the text or the line
    after a blank line, and it ends with a colon.
    """
    return [(m.start(1), m.end(1)) for m in re.finditer(r"(?:\A|\n\n)([^\n]+:)\n", text)]


def speaker_labels(text: str) -> set:
    return {text[i:j] for i, j in speaker_line_spans(text)}


def play_bounds(text: str) -> Tuple[int, int]:
    """
    Where The Taming of the Shrew and The Tempest start. Validation and test
    come from these two plays.
    """
    shrew = re.search(r"^SLY:$", text, re.M).start()  # Shrew opens with Christopher Sly
    tempest = text.find("\nMaster:\nBoatswain!") + 1  # The Tempest opens with the storm
    return shrew, tempest


def expected_calibration_error(confidence: torch.Tensor, correct: torch.Tensor, bins: int = 10) -> float:
    """Average gap between confidence and accuracy, over 10 equal-width bands of confidence."""
    band = torch.clamp((confidence * bins).long(), max=bins - 1)
    total = 0.0
    for b in range(bins):
        inside = band == b
        if inside.any():
            gap = (confidence[inside].mean() - correct[inside].float().mean()).abs()
            total += inside.float().mean().item() * gap.item()
    return total


@torch.no_grad()
def per_character(model, data: torch.Tensor):
    """Loss, probabilities and targets for every scored character, like evaluate.py."""
    T = model.max_seq_len
    n = (len(data) - 1) // T
    x, y = data[: n * T].view(n, T), data[1 : n * T + 1].view(n, T)
    logits = torch.cat([model(x[i : i + 64])[0] for i in range(0, n, 64)])
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp.gather(-1, y[..., None])[..., 0]
    return nll.flatten(), logp.exp().reshape(-1, logits.size(-1)), y.flatten(), x


def show_params():
    model = load_model(BEST_CHECKPOINT)
    groups = {"Embedding and output layer (shared)": 0, "Attention": 0, "SwiGLU": 0, "RMSNorm weights": 0}
    for name, p in model.named_parameters():  # the shared output weight is listed once
        key = ("Embedding and output layer (shared)" if "token_emb" in name or "lm_head" in name else
               "Attention" if ".attention." in name else
               "SwiGLU" if ".ffn." in name else "RMSNorm weights")
        groups[key] += p.numel()
    total = sum(groups.values())
    print("\nParameters")
    for k, v in groups.items():
        print(f"  {k:<38}{v:>11,}{100 * v / total:>7.1f}%")
    print(f"  {'Total':<38}{total:>11,}   = {total * 4 / 1e6:.2f} MB as 32-bit floats")


def show_baselines():
    """Count tables over the previous 0, 1 or 2 characters, with add-one smoothing."""
    train, val, test, _ = get_data_splits()
    V = 65
    print("\nCount-table baselines (same stretch of each split that evaluate.py scores)")
    for n, name in ((1, "letter frequencies"), (2, "bigram"), (3, "trigram")):
        def contexts(d):
            L = len(d)
            c = torch.zeros(L - n + 1, dtype=torch.long)
            for j in range(n - 1):
                c = c * V + d[j : L - n + 1 + j]
            return c, d[n - 1 :]

        c, y = contexts(train)
        counts = torch.bincount(c * V + y, minlength=V**n).view(-1, V).double() + 1
        probs = counts / counts.sum(1, keepdim=True)
        for split, d in (("validation", val), ("test", test)):
            c, y = contexts(d[: SCORED + 1])
            loss = -probs[c, y].log().mean().item()
            acc = (probs.argmax(1)[c] == y).double().mean().item() * 100
            print(f"  {name:<20}{split:<12}loss {loss:.4f}  perplexity {math.exp(loss):6.2f}  accuracy {acc:.2f}%")


def show_calibration():
    _, _, test, _ = get_data_splits()
    print("\nCalibration on the test split")
    for label, path in CHECKPOINTS:
        nll, probs, y, _ = per_character(load_model(path), test)
        confidence, guess = probs.max(-1)
        right = guess == y
        print(f"  {label:<6} loss when right {nll[right].mean():.3f}  when wrong {nll[~right].mean():.3f}  "
              f"confidence {confidence.mean() * 100:.1f}%  accuracy {right.float().mean() * 100:.2f}%  "
              f"ECE {expected_calibration_error(confidence, right):.3f}")


def show_test_split():
    text, a, b = read_text()
    train_text, test_text = text[:a], text[b:]
    _, _, test, _ = get_data_splits()

    shrew, tempest = play_bounds(text)
    print("\nWhat the test split contains")
    print(f"  The Taming of the Shrew starts at {100 * shrew / len(text):.1f}% of the file (training ends at 90%)")
    print(f"  The Tempest starts at {100 * tempest / len(text):.2f}% of the file, {100 * (tempest - b) / len(test_text):.1f}% "
          f"into the test split; {len(text) - tempest:,} characters, {100 * (len(text) - tempest) / len(test_text):.1f}% of the split")
    labels = speaker_labels(text[tempest:])
    print(f"  Its {len(labels)} speaker labels: {', '.join(sorted(labels))}")
    print(f"  ...used as speaker labels in training: {sorted(labels & speaker_labels(train_text)) or 'none'}")
    lines = {line for line in text[tempest:].split("\n") if len(line) >= 30}
    print(f"  Its lines of 30+ characters: {len(lines)}, found word for word in training: {sum(l in train_text for l in lines)}")
    for m in re.finditer("Antonio", train_text):
        print(f"  'Antonio' in training at {100 * m.start() / len(text):.1f}%: ...{train_text[m.start() - 40 : m.end() + 20]!r}")

    # Mark the characters that belong to speaker lines (the test text may start mid-line)
    is_name = torch.zeros(len(test_text), dtype=torch.bool)
    for i, j in speaker_line_spans("\n\n" + test_text):
        is_name[max(i - 2, 0) : j - 2] = True
    tenth = SCORED // 10
    start = (tempest - b - 1) // tenth
    print(f"  The Tempest starts {100 * ((tempest - b - 1) % tenth) / tenth:.0f}% of the way through tenth {start + 1}")

    for label, path in CHECKPOINTS:
        nll, _, _, _ = per_character(load_model(path), test)
        names = is_name[1 : len(nll) + 1]
        in_tempest = torch.arange(1, len(nll) + 1) + b >= tempest
        tempest_names, tempest_dialogue = in_tempest & names, in_tempest & ~names
        # Loss if The Tempest's speaker lines cost what its dialogue costs
        excess = (nll[tempest_names] - nll[tempest_dialogue].mean()).sum() / len(nll)
        val_loss = per_character(load_model(path), get_data_splits()[1])[0].mean()
        print(f"\n  {label}: test loss {nll.mean():.4f}, {nll.mean() - excess:.4f} if The Tempest's speaker lines cost "
              f"what its dialogue costs; that's {100 * excess / (nll.mean() - val_loss):.0f}% of the gap with validation ({val_loss:.4f})")
        print(f"\n  {label}: test loss per tenth, then split into speaker lines and everything else")
        for d in range(10):
            s = slice(d * tenth, (d + 1) * tenth)
            k = names[s]
            print(f"    {d + 1:>2}: {nll[s].mean():.2f} | speaker lines {nll[s][k].mean():.2f} "
                  f"({100 * k.float().mean():.1f}% of characters) | rest {nll[s][~k].mean():.2f} | "
                  f"ratio {nll[s][k].mean() / nll[s][~k].mean():.2f}")


@torch.no_grad()
def show_cache():
    _, val, _, tok = get_data_splits()
    model = load_model(BEST_CHECKPOINT)
    x = val[: model.max_seq_len].view(1, -1)
    full, _ = model(x)
    print("\nKV cache against a full pass (validation text, one character at a time)")
    for length in (8, 32, 128, 256):
        past, worst = None, 0.0
        for i in range(length):
            logits, _, past = model(x[:, i : i + 1], past_key_values=past, use_cache=True)
            worst = max(worst, (logits[:, -1] - full[:, i]).abs().max().item())
        print(f"  {length:>3} characters: largest difference {worst:.1e}")
    prompt = torch.tensor([tok.encode("ROMEO:\n")])
    same = torch.equal(generate_no_cache(model, prompt, 600, 0.0), generate_with_cache(model, prompt, 600, 0.0))
    print(f"  600 greedy characters identical with and without the cache: {same}")
    per_layer = 2 * model.n_kv_heads * model.max_seq_len * (model.d_model // model.n_heads) * 4
    print(f"  Full cache: {model.n_layers * per_layer / 2**20:.1f} MB "
          f"({model.n_layers * per_layer * model.n_heads // model.n_kv_heads / 2**20:.1f} MB with a key/value head per query head)")


SECTIONS = {
    "params": show_params,
    "baselines": show_baselines,
    "calibration": show_calibration,
    "test-split": show_test_split,
    "cache": show_cache,
}

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sections", nargs="*", help="any of: " + ", ".join(SECTIONS))
    chosen = p.parse_args().sections
    unknown = set(chosen) - set(SECTIONS)
    if unknown:
        p.error(f"unknown section {', '.join(sorted(unknown))}; choose from {', '.join(SECTIONS)}")
    for name in chosen or SECTIONS:
        SECTIONS[name]()
