"""The Streamlit page, run without a browser."""

import pytest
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
    return generate_text(load_model("MiniLLaMA_best.pt"), CharTokenizer(), prompt,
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
