import pytest
import torch

from analysis import expected_calibration_error, play_bounds, read_text, speaker_line_spans
from generation_eval import (
    SPEAKER,
    TrigramSampler,
    ks_distance,
    longest_repeat,
    pick_prompts,
    repeated_ngram_share,
    turns_and_lines,
    words,
)


def test_words_keep_apostrophes_inside():
    assert words("O, 'tis answer'd! ROMEO:") == ["o", "tis", "answer'd", "romeo"]


def test_repeated_ngram_share():
    assert repeated_ngram_share("a b c d e".split()) == 0
    # 5 four-word sequences, the last repeats the first
    assert repeated_ngram_share("a b c d a b c d".split()) == pytest.approx(0.2)
    assert repeated_ngram_share(["a"]) == 0


def test_longest_repeat():
    assert longest_repeat("abcXabcY") == 3
    assert longest_repeat("aaaa") == 3  # overlapping copies count
    assert longest_repeat("abcd") == 0


def test_turns_and_lines():
    text = "first line\n\nPETRUCHIO:\nHello there\n\nnot a name\nmore\ncut off"
    firsts, dialogue = turns_and_lines(text)
    assert firsts == ["PETRUCHIO:", "not a name"]
    assert dialogue == ["first line", "Hello there", "more"]  # the cut-off last line is dropped
    assert SPEAKER.fullmatch("First Citizen:") and SPEAKER.fullmatch("KING RICHARD III:")
    assert not SPEAKER.fullmatch("not a name")


def test_ks_distance():
    assert ks_distance([1, 2, 3], [3, 2, 1]) == 0
    assert ks_distance([1, 1], [5, 5]) == 1
    assert ks_distance([], [1]) is None


def test_prompts_are_whole_speeches_from_validation():
    text, a, b = read_text()
    val = text[a:b]
    prompts = pick_prompts(val)
    assert len({p for p, _ in prompts}) == 20
    for prompt, real in prompts:
        speaker, line, rest = prompt.split("\n")
        assert SPEAKER.fullmatch(speaker) and line and rest == ""
        assert len(real) == 500 and prompt + real in val


def test_trigram_sampler_is_repeatable():
    sampler = TrigramSampler("abcabcabd" * 10)
    first = sampler.generate("ab", 50, seed=1)
    assert first == sampler.generate("ab", 50, seed=1)
    assert len(first) == 50 and set(first) <= set("abcd")


def test_speaker_lines_and_play_bounds():
    assert speaker_line_spans("ROMEO:\nHi\n\nJULIET:\nHo\n") == [(0, 6), (11, 18)]
    text, a, b = read_text()
    shrew, tempest = play_bounds(text)
    assert shrew < a < b < tempest  # validation and test sit between the two starts
    assert text[tempest:].startswith("Master:\nBoatswain!")


def test_expected_calibration_error():
    # Always 90% sure and right 90% of the time: perfectly calibrated
    confidence = torch.full((10,), 0.9)
    correct = torch.tensor([True] * 9 + [False])
    assert expected_calibration_error(confidence, correct) == pytest.approx(0.0, abs=1e-6)
    # Always 90% sure and never right
    assert expected_calibration_error(confidence, torch.zeros(10, dtype=torch.bool)) == pytest.approx(0.9)
