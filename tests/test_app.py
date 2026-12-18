"""The Streamlit page, run without a browser."""

import pytest

from config import BEST_CHECKPOINT, DATA_PATH
from streamlit.testing.v1 import AppTest

from evaluate import load_model
from generate import generate_text
from tokenizer import CharTokenizer


@pytest.fixture
def app():
    at = AppTest.from_file("../app.py", default_timeout=120).run()
    assert not at.exception
    return at


def click(at, label):
    next(b for b in at.button if b.label == label).click().run()
    assert not at.exception, [e.value for e in at.exception]


def written(at):
    run = at.session_state["run"]
    return run["start"] + "".join(s["char"] for s in run["steps"])


def expected(prompt, temperature, top_k, length=200):
    return generate_text(load_model(BEST_CHECKPOINT), CharTokenizer(), prompt,
                         max_new_tokens=length, temperature=temperature, top_k=top_k, seed=1337)


def test_write_gives_the_same_text_as_generate_text(app):
    click(app, "Write")
    assert written(app) == expected("ROMEO:\n", 0.7, 10)


def test_failure_and_fix_presets(app):
    click(app, "Show a failure")
    assert written(app) == expected("ROMEO:\n", 0.0, None)
    assert "the sea of the sea of the sea" in written(app)
    click(app, "Show the fix")
    assert written(app) == expected("ROMEO:\n", 0.7, 10)


def test_example_button_fills_the_prompt_and_writes(app):
    click(app, "JULIET")
    assert app.text_area[0].value == "JULIET:\nO Romeo, "
    assert written(app) == expected("JULIET:\nO Romeo, ", 0.7, 10)


def test_compare_writes_the_same_text_both_ways(app):
    click(app, "Write")
    before = written(app)
    click(app, "Compare with and without the cache")
    run = app.session_state["run"]
    assert run["comparison"]["same"] and written(app) == before
    assert sum(s["processed"] for s in run["steps"]) < run["comparison"]["without_read"]


def test_step_buttons_stay_in_range(app):
    click(app, "Write")
    click(app, "◀")
    assert app.session_state["position"] == 1
    click(app, "▶")
    click(app, "▶")
    assert app.session_state["position"] == 3


def test_play_and_pause(app):
    click(app, "Write")
    click(app, "Play")
    assert app.session_state["playing"]
    click(app, "Pause")
    assert not app.session_state["playing"]


def test_unknown_characters(app):
    app.text_area[0].set_value("Hello 2026")
    click(app, "Write")
    assert app.warning[0].value.endswith(": 0 2 6")
    app.text_area[0].set_value("2026")
    click(app, "Write")
    assert "Type at least one letter" in app.error[0].value
    assert "run" not in app.session_state


def length(app, n):
    next(s for s in app.slider if s.label == "Length").set_value(n)


def test_inspector_matches_a_fresh_full_pass(app):
    import torch
    length(app, 600)
    click(app, "Write")
    steps, text = app.session_state["run"]["steps"], written(app)
    model, tokenizer = load_model(BEST_CHECKPOINT), CharTokenizer()
    with torch.no_grad():
        for k in (1, 256, 257, 600):  # including after the 256-character window is full
            context = torch.tensor([tokenizer.encode(text[: len("ROMEO:\n") + k - 1])])[:, -256:]
            probs = torch.softmax(model(context)[0][0, -1], -1)
            top = torch.topk(probs, 8)
            assert [tokenizer.decode([i]) for i in top.indices.tolist()] == [c for c, _ in steps[k - 1]["top"]]
            assert max(abs(p - q) for p, (_, q) in zip(top.values.tolist(), steps[k - 1]["top"])) < 1e-4


def test_next_at_the_last_character_stays_there(app):
    click(app, "Write")
    next(s for s in app.slider if s.label == "Character").set_value(200).run()
    click(app, "▶")
    assert app.session_state["position"] == 200


def test_greedy_ignores_temperature_and_top_k(app):
    app.checkbox[0].check()
    click(app, "Write")
    first = written(app)
    # Greedy greys out the two sliders, so untick it to change them, as a visitor would
    app.checkbox[0].uncheck().run()
    next(s for s in app.slider if s.label == "Temperature").set_value(1.4)
    next(s for s in app.slider if s.label == "Top-k").set_value(3)
    app.checkbox[0].check()
    click(app, "Write")
    assert written(app) == first == expected("ROMEO:\n", 0.0, None)


def test_long_prompt_matches_uncached_generation(app):
    with open(DATA_PATH) as f:
        prompt = f.read()[1_003_854:1_004_254]  # 400 characters of validation text
    app.text_area[0].set_value(prompt)
    click(app, "Write")
    assert written(app) == generate_text(load_model(BEST_CHECKPOINT), CharTokenizer(), prompt,
                                         max_new_tokens=200, temperature=0.7, top_k=10, seed=1337,
                                         use_cache=False)


def test_confidence_view_has_one_shaded_character_per_step(app):
    click(app, "Write")
    view = next(m.value for m in app.markdown if 'class="mono scroll"' in m.value)
    assert view.count('<span title="') == 200
    assert sum(m.value.count("← picked") for m in app.markdown) == 1


def test_writing_again_clears_the_comparison(app):
    click(app, "Write")
    click(app, "Compare with and without the cache")
    click(app, "Write")
    assert app.session_state["run"]["comparison"] is None


def test_model_that_cannot_be_loaded_shows_a_message(monkeypatch):
    import streamlit as st
    import evaluate

    def broken(*args, **kwargs):
        raise FileNotFoundError("no checkpoint")

    st.cache_resource.clear()
    monkeypatch.setattr(evaluate, "load_model", broken)
    try:
        at = AppTest.from_file("../app.py", default_timeout=120).run()
        assert not at.exception
        assert "The model couldn't be loaded (FileNotFoundError)" in at.error[0].value
    finally:
        monkeypatch.undo()
        st.cache_resource.clear()
