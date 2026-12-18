"""
Streamlit page for trying MiniLLaMA: type a prompt, watch it write, and see
which characters it was choosing between at every step.

Run with: streamlit run app.py
"""

import html
import os
import time

import streamlit as st
import torch

from evaluate import load_model as load_from_checkpoint
from generate import sample_next_token
from tokenizer import CharTokenizer

# Next to this file, so the page also works when started from another folder
CHECKPOINT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "checkpoints", "MiniLLaMA_best.pt")
REPO = "https://github.com/RaviShankar000/miniLLaMA"
TOP_N = 8
INK = "31, 27, 22"  # text colour, #1F1B16 in .streamlit/config.toml
ACCENT = "140, 59, 46"  # brick red, the theme's primaryColor
EXAMPLES = {
    "ROMEO": "ROMEO:\n",
    "JULIET": "JULIET:\nO Romeo, ",
    "To be or not": "HAMLET:\nTo be, or not to be, ",
    "KING RICHARD": "KING RICHARD III:\nNow is the ",
}
DEFAULTS = {"prompt": "ROMEO:\n", "temperature": 0.7, "top_k": 10, "length": 200, "seed": 1337,
            "greedy": False, "playing": False}

CSS = """
<style>
header[data-testid="stHeader"], #MainMenu, footer { display: none; }
[data-testid="stMainBlockContainer"] { padding-top: 2.5rem; }
.meta { color: rgba(INK, 0.6); font-size: 0.85rem; margin: -0.8rem 0 0.4rem; }
.quiet { color: rgba(INK, 0.6); font-size: 0.8rem; }
.mono { font-family: ui-monospace, Menlo, monospace; font-size: 0.9rem; white-space: pre-wrap; line-height: 1.65;
  padding: 0.8rem 1rem; border: 1px solid #DDD3C2; border-radius: 0.4rem; background: #EFE8DA; }
.scroll { max-height: 340px; overflow-y: auto; }
.legend { font-size: 0.8rem; color: rgba(INK, 0.65); margin: 0.5rem 0 0; }
.legend .bar { display: inline-block; width: 140px; height: 9px; margin: 0 8px; border-radius: 5px;
  vertical-align: middle; background: linear-gradient(to right, rgba(INK, 0.15), rgba(INK, 1)); }
.cursor { color: rgb(ACCENT); font-weight: 700; border-bottom: 3px solid rgb(ACCENT); }
.choice { display: grid; grid-template-columns: 5rem 1fr 3.6rem 5rem; align-items: center; gap: 0.7rem;
  font-size: 0.9rem; padding: 1px 0; }
.choice .track { height: 8px; background: rgba(ACCENT, 0.12); border-radius: 4px; }
.choice .fill { height: 100%; background: rgb(ACCENT); border-radius: 4px; }
.choice .pct { text-align: right; font-variant-numeric: tabular-nums; }
.choice .tag { color: rgb(ACCENT); font-weight: 600; }
.cmp tr, .cmp td { border: none !important; background: none !important; }
.cmp td { padding: 2px 18px 2px 0; font-variant-numeric: tabular-nums; }
.cmp { border-collapse: collapse; margin: 0.3rem 0; }
</style>
""".replace("INK", INK).replace("ACCENT", ACCENT)


@st.cache_resource
def load_model():
    # CPU on purpose: for one sequence at a time it is faster than MPS here
    return load_from_checkpoint(CHECKPOINT), CharTokenizer()


def show_char(c: str) -> str:
    return {"\n": "new line", " ": "space"}.get(c, c)


@torch.no_grad()
def stream(model, tokenizer, ids, max_new, temperature, top_k, use_cache, generator=None):
    """Same loop as generate.py, but yields after every character."""
    idx = torch.tensor([ids], dtype=torch.long)
    limit = model.max_seq_len
    past = None
    for _ in range(max_new):
        if not use_cache:
            fed = idx[:, -limit:]
            logits, _ = model(fed)
        else:
            if past is None or past[0][0].shape[2] >= limit:
                # First step, or the context is full: process the whole window
                fed, past = idx[:, -limit:], None
            else:
                fed = idx[:, -1:]
            logits, _, past = model(fed, past_key_values=past, use_cache=True)

        last = logits[:, -1, :]
        token = sample_next_token(last, temperature=temperature, top_k=top_k, generator=generator)
        idx = torch.cat([idx, token], dim=1)

        probs = torch.softmax(last[0], dim=-1)
        top = torch.topk(probs, TOP_N)
        yield {
            "char": tokenizer.decode([token.item()]),
            "prob": probs[token.item()].item(),
            "top": [
                (tokenizer.decode([i]), p)
                for i, p in zip(top.indices.tolist(), top.values.tolist())
            ],
            "processed": fed.shape[1],
        }


def generate_steps(model, tokenizer, ids, length, temperature, top_k, use_cache, seed, box=None):
    """Run the whole generation and time it. Returns the steps and the seconds taken."""
    # Its own random generator, not PyTorch's global one, so two visitors writing at
    # the same moment can't change each other's text. Same numbers as torch.manual_seed.
    generator = torch.Generator().manual_seed(int(seed))
    text, steps = tokenizer.decode(ids), []
    t0 = time.perf_counter()
    for step in stream(model, tokenizer, ids, length, temperature, top_k, use_cache, generator):
        steps.append(step)
        text += step["char"]
        if box is not None and len(steps) % 5 == 0:
            box.code(text, language=None, wrap_lines=True)
    return steps, time.perf_counter() - t0


def confidence_html(start: str, steps) -> str:
    """Your prompt in red, then each new character in ink as dark as the model was sure of it."""
    parts = [f'<span style="color: rgb({ACCENT})">{html.escape(start)}</span>']
    for s in steps:
        p = s["prob"]
        parts.append(
            f'<span title="{p * 100:.0f}%" style="color: rgba({INK}, {0.15 + 0.85 * p:.2f})">'
            f"{html.escape(s['char'])}</span>"
        )
    return '<div class="mono scroll">' + "".join(parts) + "</div>"


def choices_html(step) -> str:
    """The model's 8 favourites as bars, with the one it picked marked."""
    rows, picked_listed = [], False
    for ch, p in step["top"]:
        picked = ch == step["char"]
        picked_listed |= picked
        rows.append(
            f'<div class="choice"><span>{html.escape(show_char(ch))}</span>'
            f'<div class="track"><div class="fill" style="width: {p * 100:.1f}%"></div></div>'
            f'<span class="pct">{p * 100:.1f}%</span><span class="tag">{"← picked" if picked else ""}</span></div>'
        )
    if not picked_listed:
        rows.append(
            f'<div class="choice"><span>{html.escape(show_char(step["char"]))}</span><span class="quiet">'
            f'not in its top {TOP_N}</span><span class="pct">{step["prob"] * 100:.1f}%</span>'
            f'<span class="tag">← picked</span></div>'
        )
    return "".join(rows)


def set_action(action: str):
    st.session_state["action"] = action


def use_example(prompt: str):
    st.session_state["prompt"] = prompt
    st.session_state["action"] = "write"


def show_failure():
    for k, v in {"prompt": "ROMEO:\n", "greedy": True, "length": 200, "action": "write"}.items():
        st.session_state[k] = v


def show_fix():
    for k, v in {"prompt": "ROMEO:\n", "greedy": False, "temperature": 0.7, "top_k": 10,
                 "length": 200, "action": "write"}.items():
        st.session_state[k] = v


# The inspector's position lives in "position", not in the slider's own state:
# Streamlit drops a widget's state when a run stops before the widget is drawn,
# which happens whenever Play or Pause restarts the page.
def move_step(delta: int, last: int):
    st.session_state["playing"] = False
    st.session_state["position"] = min(max(st.session_state["position"] + delta, 1), last)


def slider_moved():
    st.session_state["playing"] = False
    st.session_state["position"] = st.session_state["position_slider"]


def toggle_play(last: int):
    playing = not st.session_state["playing"]
    if playing and st.session_state["position"] >= last:
        st.session_state["position"] = 1  # start again from the beginning
    st.session_state["playing"] = playing


st.set_page_config(page_title="MiniLLaMA", layout="centered", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)
try:
    model, tokenizer = load_model()
except Exception as error:  # missing or damaged checkpoint
    st.error(
        f"The model couldn't be loaded ({type(error).__name__}). checkpoints/MiniLLaMA_best.pt should be "
        "next to app.py, as it is in the repo. If it's there, the file may be damaged: download it again."
    )
    st.stop()
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

# Header
st.title("MiniLLaMA")
st.markdown(
    f'<div class="meta">{model.get_num_params() / 1e6:.2f}M parameters · PyTorch from scratch · '
    "matches Hugging Face's LLaMA to 1.3e-5 · 56% accuracy on unseen text</div>",
    unsafe_allow_html=True,
)
st.write("A small LLaMA-style model trained on 1 MB of Shakespeare. "
         "It continues your text one character at a time. It can't answer questions.")

# Prompt and settings
examples = st.container(horizontal=True, vertical_alignment="center")
examples.markdown('<span class="quiet">Try</span>', unsafe_allow_html=True, width="content")
for label, text in EXAMPLES.items():
    examples.button(label, on_click=use_example, args=(text,))
st.text_area("Start of the text", key="prompt", height=90, label_visibility="collapsed")

greedy = st.session_state["greedy"]
c1, c2, c3 = st.columns(3)
c1.slider("Temperature", 0.1, 1.5, step=0.1, key="temperature", disabled=greedy)
c2.slider("Top-k", 1, 65, key="top_k", disabled=greedy)
c3.slider("Length", 50, 600, step=50, key="length")
st.markdown(
    '<div class="quiet">Temperature: lower is safer, higher is more random · Top-k: how many characters '
    "it may choose from · Greedy: always take its first choice</div>",
    unsafe_allow_html=True,
)
left, right = st.columns([3, 2], vertical_alignment="bottom")
row = left.container(horizontal=True, vertical_alignment="bottom")
row.number_input("Seed", min_value=0, step=1, key="seed", width=140)
row.checkbox("Greedy", key="greedy")
right.container(horizontal=True, horizontal_alignment="right").button(
    "Write", type="primary", on_click=set_action, args=("write",))
presets = st.container(horizontal=True, vertical_alignment="center")
presets.markdown('<span class="quiet">See what the settings do:</span>', unsafe_allow_html=True, width="content")
presets.button("Show a failure", type="tertiary", on_click=show_failure)
presets.button("Show the fix", type="tertiary", on_click=show_fix)

# Writing, or comparing the speed of the last text with and without the cache
action = st.session_state.pop("action", None)
if action == "write":
    st.session_state.pop("run", None)
    st.session_state["playing"] = False
    prompt = st.session_state["prompt"]
    ids = tokenizer.encode(prompt)
    dropped = sorted({c for c in prompt if c not in tokenizer.char_to_idx})
    if not ids:
        st.error("Type at least one letter the model knows (English letters and basic punctuation).")
    else:
        params = {
            "ids": ids,
            "length": st.session_state["length"],
            "temperature": 0.0 if st.session_state["greedy"] else st.session_state["temperature"],
            "top_k": None if st.session_state["greedy"] else st.session_state["top_k"],
            "seed": st.session_state["seed"],
        }
        box = st.empty()
        steps, seconds = generate_steps(model, tokenizer, params["ids"], params["length"], params["temperature"],
                                        params["top_k"], True, params["seed"], box)
        box.empty()
        st.session_state["run"] = {"start": tokenizer.decode(ids), "steps": steps, "seconds": seconds,
                                   "params": params, "dropped": dropped, "comparison": None}
        st.session_state["position"] = 1
elif action == "compare" and "run" in st.session_state:
    run = st.session_state["run"]
    p = run["params"]
    with st.spinner("Writing it again without the cache..."):
        slow, slow_seconds = generate_steps(model, tokenizer, p["ids"], p["length"], p["temperature"],
                                            p["top_k"], False, p["seed"])
        steps, seconds = generate_steps(model, tokenizer, p["ids"], p["length"], p["temperature"],
                                        p["top_k"], True, p["seed"])
    run.update(steps=steps, seconds=seconds, comparison={
        "without": len(slow) / slow_seconds,
        "without_read": sum(s["processed"] for s in slow),
        "same": [s["char"] for s in steps] == [s["char"] for s in slow],
    })

# Output
run = st.session_state.get("run")
if run:
    steps, p = run["steps"], run["params"]
    full = run["start"] + "".join(s["char"] for s in steps)
    if run["dropped"]:
        st.warning("Some characters were left out because the model doesn't know them: " + " ".join(run["dropped"]))

    st.divider()
    st.subheader("What it wrote")
    settings = "greedy" if p["top_k"] is None else f"temperature {p['temperature']}, top-k {p['top_k']}"
    st.markdown(f'<div class="quiet">{settings}, seed {p["seed"]}</div>', unsafe_allow_html=True)
    text_tab, confidence_tab = st.tabs(["Text", "Confidence"])
    with text_tab:
        st.code(full, language=None, wrap_lines=True, height=340 if full.count("\n") > 13 else "content")
    with confidence_tab:
        st.markdown(confidence_html(run["start"], steps), unsafe_allow_html=True)
        st.markdown('<div class="legend">unsure<span class="bar"></span>sure</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="quiet">Your prompt is in red. Every other character is as dark as the model was sure '
            "of it; hover over one for the number. It's often unsure at the start of a word and sure by the end.</div>",
            unsafe_allow_html=True,
        )

    read = sum(s["processed"] for s in steps)
    cmp = run["comparison"]
    if cmp:
        st.markdown(
            f'<table class="cmp"><tr><td>With the cache</td><td>{len(steps) / run["seconds"]:.0f} characters a second</td>'
            f"<td>{read:,} characters read</td></tr>"
            f'<tr><td>Without the cache</td><td>{cmp["without"]:.0f} characters a second</td>'
            f'<td>{cmp["without_read"]:,} characters read</td></tr></table>',
            unsafe_allow_html=True,
        )
        speedup = len(steps) / run["seconds"] / cmp["without"]
        st.markdown(
            f"**{speedup:.1f} times faster with the cache**"
            + (", and the same text both ways." if cmp["same"] else ", but the two texts differed.")
        )
        st.markdown(
            '<div class="quiet">Without the cache the model re-reads the text, up to its last 256 characters, '
            "for every new character. With it, it reads only the new one until the text passes 256 characters; "
            "after that the cache is rebuilt at every step, so long texts gain much less.</div>",
            unsafe_allow_html=True,
        )
    else:
        left, right = st.columns([3, 2], vertical_alignment="center")
        left.markdown(f"{len(steps) / run['seconds']:.0f} characters a second · {read:,} characters read")
        right.container(horizontal=True, horizontal_alignment="right").button(
            "Compare with and without the cache", on_click=set_action, args=("compare",))

    st.divider()
    st.subheader("How it picked each character")
    playing = st.session_state["playing"]

    @st.fragment(run_every=0.35 if playing else None)
    def inspector():
        steps = st.session_state["run"]["steps"]
        n = len(steps)
        if st.session_state["playing"] != playing:
            st.rerun()  # start or stop the timer
        position = min(max(st.session_state.get("position", 1), 1), n)
        if playing:
            if position < n:
                position += 1
            else:
                st.session_state["playing"] = False
                st.rerun()
        st.session_state["position"] = st.session_state["position_slider"] = position

        controls = st.container(horizontal=True, vertical_alignment="center")
        controls.button("◀", key="previous_step", on_click=move_step, args=(-1, n))
        controls.button("▶", key="next_step", on_click=move_step, args=(1, n))
        controls.button("Pause" if playing else "Play", key="play", on_click=toggle_play, args=(n,))
        k = controls.slider("Character", 1, n, key="position_slider", on_change=slider_moved,
                            label_visibility="collapsed")

        step = steps[k - 1]
        before = st.session_state["run"]["start"] + "".join(s["char"] for s in steps[: k - 1])
        if len(before) > 240:
            before = "..." + before[-240:]
        cursor = {"\n": "↵\n", " ": "␣"}.get(step["char"], step["char"])
        st.markdown(
            f'<div class="mono">{html.escape(before)}<span class="cursor">{html.escape(cursor)}</span></div>',
            unsafe_allow_html=True,
        )
        st.markdown(
            f"**Character {k} of {n}.** It picked **{html.escape(show_char(step['char']))}** "
            f"({step['prob'] * 100:.1f}%). Its {TOP_N} favourites were:"
        )
        st.markdown(choices_html(step), unsafe_allow_html=True)
        st.markdown(
            f'<div class="quiet">These are the model\'s own chances, before temperature and top-k are applied. '
            f"For this character it read {step['processed']} character(s).</div>",
            unsafe_allow_html=True,
        )

    inspector()

st.divider()
with st.expander("About this model and what it gets wrong"):
    st.markdown(
        "**What it is.** MiniLLaMA uses the same parts as Meta's LLaMA models (RMSNorm, rotary position "
        "embeddings, grouped query attention, SwiGLU), written from scratch in PyTorch and trained on about "
        "1 MB of Shakespeare's plays. It has never seen anything else, so it writes in that style whatever "
        "you give it.\n\n"
        "**Why it can't answer questions.** It was only trained to continue plays, one character at a time. "
        "It has never seen a question followed by an answer, so a question just gets continued like a line "
        "of a play.\n\n"
        "**Where it fails.** Measured on 20 prompts, at temperature 0.7 and top-k 10 unless stated:\n"
        "- Greedy decoding gets stuck in a loop in 17 of 20 samples (try **Show a failure**).\n"
        "- It forgets which play it's in: in 17 of 20 samples the first new speaker is from a different play.\n"
        "- One speaker gets two speeches in a row 21% of the time.\n"
        "- About 1% of its words are made up, and 11% at temperature 1.3.\n"
        "- On the test text it's 65% sure of its top guess on average, but right 56% of the time.\n\n"
        f"Code, tests and all the measurements: [github.com/RaviShankar000/miniLLaMA]({REPO})"
    )
