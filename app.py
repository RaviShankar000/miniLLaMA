"""
Streamlit page for trying MiniLLaMA: type a prompt, watch it write, and see
which characters it was choosing between at every step.

Run with: streamlit run app.py
"""

import html
import time

import streamlit as st
import torch

from evaluate import load_model as load_from_checkpoint
from generate import sample_next_token
from tokenizer import CharTokenizer

CHECKPOINT = "MiniLLaMA_best.pt"
REPO = "https://github.com/RaviShankar000/miniLLaMA"
TOP_N = 8
AMBER = "245, 158, 11"  # colour for the model's confidence
EXAMPLES = {
    "ROMEO": "ROMEO:\n",
    "JULIET": "JULIET:\nO Romeo, ",
    "To be or not": "HAMLET:\nTo be, or not to be, ",
    "KING RICHARD": "KING RICHARD III:\nNow is the ",
}
DEFAULTS = {"prompt": "ROMEO:\n", "temperature": 0.7, "top_k": 10, "length": 200, "seed": 1337, "greedy": False}

CSS = """
<style>
.badges span { display: inline-block; margin: 0 6px 6px 0; padding: 2px 10px; border-radius: 999px;
  border: 1px solid rgba(250, 250, 250, 0.2); font-size: 0.8rem; color: rgba(250, 250, 250, 0.75); }
.mono { font-family: ui-monospace, Menlo, monospace; font-size: 0.9rem; white-space: pre-wrap;
  line-height: 1.6; padding: 0.75rem 1rem; border: 1px solid rgba(250, 250, 250, 0.15); border-radius: 0.5rem; }
.scroll { max-height: 340px; overflow-y: auto; }
.legend { font-size: 0.8rem; color: rgba(250, 250, 250, 0.7); margin: 0.5rem 0 0.25rem; }
.legend .bar { display: inline-block; width: 140px; height: 10px; margin: 0 8px; border-radius: 5px;
  vertical-align: middle; background: linear-gradient(to right, rgba(ACCENT, 0.2), rgba(ACCENT, 1)); }
.picked { background: rgb(ACCENT); color: #111; border-radius: 3px; padding: 0 2px; }
</style>
""".replace("ACCENT", AMBER)


@st.cache_resource
def load_model():
    # CPU on purpose: for one sequence at a time it is faster than MPS here
    return load_from_checkpoint(CHECKPOINT), CharTokenizer()


def show_char(c: str) -> str:
    return {"\n": "new line", " ": "space"}.get(c, c)


@torch.no_grad()
def stream(model, tokenizer, ids, max_new, temperature, top_k, use_cache):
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
        token = sample_next_token(last, temperature=temperature, top_k=top_k)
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
    torch.manual_seed(int(seed))
    text, steps = tokenizer.decode(ids), []
    t0 = time.perf_counter()
    for step in stream(model, tokenizer, ids, length, temperature, top_k, use_cache):
        steps.append(step)
        text += step["char"]
        if box is not None and len(steps) % 5 == 0:
            box.code(text, language=None, wrap_lines=True)
    return steps, time.perf_counter() - t0


def confidence_html(start: str, steps) -> str:
    """The text with each new character coloured by the chance the model gave it."""
    parts = [f'<span style="color: rgba(250, 250, 250, 0.45)">{html.escape(start)}</span>']
    for s in steps:
        p = s["prob"]
        parts.append(
            f'<span title="{p * 100:.0f}%" style="color: rgba({AMBER}, {0.2 + 0.8 * p:.2f})">'
            f"{html.escape(s['char'])}</span>"
        )
    return '<div class="mono scroll">' + "".join(parts) + "</div>"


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


def move_step(delta: int, last: int):
    st.session_state["step"] = min(max(st.session_state["step"] + delta, 1), last)


st.set_page_config(page_title="MiniLLaMA", layout="centered", initial_sidebar_state="collapsed")
st.markdown(CSS, unsafe_allow_html=True)
model, tokenizer = load_model()
for key, value in DEFAULTS.items():
    st.session_state.setdefault(key, value)

# Header
st.title("MiniLLaMA")
badges = (
    f"{model.get_num_params() / 1e6:.2f}M parameters",
    "From scratch in PyTorch",
    "Matches Hugging Face's LLaMA to 1.3e-5",
    "56% accuracy on unseen text",
)
st.markdown('<div class="badges">' + "".join(f"<span>{b}</span>" for b in badges) + "</div>",
            unsafe_allow_html=True)
st.caption(
    "A small LLaMA-style model trained on 1 MB of Shakespeare. "
    "It continues your text one character at a time. It can't answer questions."
)
st.markdown(
    "1. Pick an example or type the start of some text, then press **Write**.\n"
    "2. Read what it wrote, and open **Confidence** to see how sure it was of each character.\n"
    "3. Step through how it picked each character, or compare its speed with and without the KV cache."
)

# Prompt and settings
for col, (label, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    col.button(label, on_click=use_example, args=(text,), width="stretch")
st.text_area("Start of the text", key="prompt", height=90)

c1, c2, c3, c4, c5 = st.columns([2.6, 2.6, 2.6, 2, 2], vertical_alignment="bottom")
greedy = c5.checkbox("Greedy", key="greedy",
                     help="Always take the most likely character. Temperature and top-k are ignored.")
c1.slider("Temperature", 0.1, 1.5, step=0.1, key="temperature", disabled=greedy,
          help="Higher is more random. Above 1 it starts inventing words.")
c2.slider("Top-k", 1, 65, key="top_k", disabled=greedy,
          help="Only the k most likely characters can be picked. 65 means no limit.")
c3.slider("Length", 50, 600, step=50, key="length", help="How many characters to write.")
c4.number_input("Seed", min_value=0, step=1, key="seed", help="Same seed and settings, same text.")

b1, b2, b3, b4 = st.columns([1, 1.7, 1.3, 1.2])
write_clicked = b1.button("Write", type="primary", width="stretch")
compare_clicked = b2.button("Compare KV cache speed", width="stretch",
                            help="Writes the same text twice, with and without the cache, and times both.")
b3.button("Show a failure", on_click=show_failure, width="stretch",
          help="Greedy decoding from ROMEO: gets stuck in a loop.")
b4.button("Show the fix", on_click=show_fix, width="stretch",
          help="The same prompt with temperature 0.7 and top-k 10.")

action = st.session_state.pop("action", None)
if write_clicked or compare_clicked or action:
    st.session_state.pop("run", None)
    prompt = st.session_state["prompt"]
    ids = tokenizer.encode(prompt)
    dropped = sorted({c for c in prompt if c not in tokenizer.char_to_idx})
    if not ids:
        st.error("Type at least one letter the model knows (English letters and basic punctuation).")
    else:
        greedy = st.session_state["greedy"]
        temperature = 0.0 if greedy else st.session_state["temperature"]
        top_k = None if greedy else st.session_state["top_k"]
        length, seed = st.session_state["length"], st.session_state["seed"]
        settings = ("greedy" if greedy else f"temperature {temperature}, top-k {top_k}") + f", seed {seed}"
        if compare_clicked:
            with st.spinner("Writing it twice, with and without the cache..."):
                steps, seconds = generate_steps(model, tokenizer, ids, length, temperature, top_k, True, seed)
                slow, slow_seconds = generate_steps(model, tokenizer, ids, length, temperature, top_k, False, seed)
            comparison = {
                "with": len(steps) / seconds,
                "without": len(slow) / slow_seconds,
                "with_read": sum(s["processed"] for s in steps),
                "without_read": sum(s["processed"] for s in slow),
                "same": [s["char"] for s in steps] == [s["char"] for s in slow],
            }
        else:
            box = st.empty()
            steps, seconds = generate_steps(model, tokenizer, ids, length, temperature, top_k, True, seed, box)
            box.empty()
            comparison = None
        st.session_state["run"] = {
            "start": tokenizer.decode(ids), "steps": steps, "seconds": seconds,
            "settings": settings, "dropped": dropped, "comparison": comparison,
        }
        st.session_state["step"] = 1

# Output
run = st.session_state.get("run")
if run:
    steps = run["steps"]
    full = run["start"] + "".join(s["char"] for s in steps)
    if run["dropped"]:
        st.warning("Some characters were left out because the model doesn't know them: " + " ".join(run["dropped"]))

    st.subheader("What it wrote")
    st.caption(run["settings"].capitalize())
    text_tab, confidence_tab = st.tabs(["Text", "Confidence"])
    with text_tab:
        st.code(full, language=None, wrap_lines=True, height=340 if full.count("\n") > 13 else "content")
    with confidence_tab:
        st.markdown(confidence_html(run["start"], steps), unsafe_allow_html=True)
        st.markdown('<div class="legend">unsure<span class="bar"></span>sure</div>', unsafe_allow_html=True)
        st.caption(
            "Each character it wrote is coloured by the chance the model gave it. Hover over one to see "
            "the number. It's often unsure at the start of a word and sure by the end."
        )

    cmp = run["comparison"]
    if cmp:
        a, b, c = st.columns(3)
        a.metric("Without the cache", f"{cmp['without']:.0f} char/s", border=True)
        a.caption(f"Read {cmp['without_read']:,} characters")
        b.metric("With the cache", f"{cmp['with']:.0f} char/s", border=True)
        b.caption(f"Read {cmp['with_read']:,} characters")
        c.metric("Speedup", f"{cmp['with'] / cmp['without']:.1f}x", border=True)
        c.caption("Same text both ways" if cmp["same"] else "The two texts differed")
        st.caption(
            "Without the cache, the model re-reads the text (up to its last 256 characters) for every "
            "new character. With it, it reads only the new character, until the text passes 256 "
            "characters. After that the cache has to be rebuilt at every step, so long texts gain much less."
        )
    else:
        a, b = st.columns(2)
        a.metric("Speed", f"{len(steps) / run['seconds']:.0f} char/s", border=True)
        b.metric(
            "Characters the model read", f"{sum(s['processed'] for s in steps):,}", border=True,
            help="Added up over all steps. With the KV cache it reads only the new character at each "
            "step, until the text passes 256 characters; then it re-reads the last 256 at every step.",
        )

    st.subheader("How it picked each character")
    n = len(steps)
    st.session_state["step"] = min(st.session_state.get("step", 1), n)
    left, middle, right = st.columns([1, 10, 1], vertical_alignment="center")
    left.button("◀", key="previous_step", on_click=move_step, args=(-1, n), width="stretch")
    right.button("▶", key="next_step", on_click=move_step, args=(1, n), width="stretch")
    k = middle.slider("Step", 1, n, key="step", label_visibility="collapsed")
    step = steps[k - 1]
    before = run["start"] + "".join(s["char"] for s in steps[: k - 1])
    if len(before) > 240:
        before = "..." + before[-240:]
    picked = {"\n": "↵\n", " ": "␣"}.get(step["char"], step["char"])
    st.markdown(
        f'<div class="mono"><span style="color: rgba(250, 250, 250, 0.6)">{html.escape(before)}</span>'
        f'<span class="picked">{html.escape(picked)}</span></div>',
        unsafe_allow_html=True,
    )
    st.write(
        f"**Step {k} of {n}.** It picked **{show_char(step['char'])}**, which the model gave a "
        f"{step['prob'] * 100:.1f}% chance. Its {TOP_N} favourites were:"
    )
    st.dataframe(
        {
            "Character": [show_char(ch) for ch, _ in step["top"]],
            "Chance": [p * 100 for _, p in step["top"]],
        },
        column_config={
            "Chance": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)
        },
        hide_index=True,
    )
    st.caption(
        "These are the model's own chances, before temperature and top-k are applied. "
        f"For this step it read {step['processed']} character(s)."
    )

with st.expander("About this model"):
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
