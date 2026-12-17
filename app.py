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
TOP_N = 8
EXAMPLES = {
    "ROMEO": "ROMEO:\n",
    "JULIET": "JULIET:\nO Romeo, ",
    "To be or not": "HAMLET:\nTo be, or not to be, ",
    "KING RICHARD": "KING RICHARD III:\nNow is the ",
}


@st.cache_resource
def load_model():
    # CPU on purpose: for one sequence at a time it is faster than MPS here
    return load_from_checkpoint(CHECKPOINT), CharTokenizer()


def write(model, tokenizer, ids, length, temperature, top_k, use_cache, seed, box=None):
    """Run the whole generation and time it. Returns the list of steps and the seconds taken."""
    torch.manual_seed(int(seed))
    text, steps = tokenizer.decode(ids), []
    t0 = time.perf_counter()
    for step in stream(model, tokenizer, ids, length, temperature, top_k, use_cache):
        steps.append(step)
        text += step["char"]
        if box is not None and len(steps) % 5 == 0:
            box.code(text, language=None)
    return steps, time.perf_counter() - t0


def coloured(start: str, steps) -> str:
    """The text as HTML, each new character shaded by how sure the model was of it."""
    parts = [f'<span style="opacity:0.6">{html.escape(start)}</span>']
    for s in steps:
        p = s["prob"]
        # Light for unsure, strong blue for sure
        parts.append(
            f'<span title="{p * 100:.0f}%" style="background: rgba(37, 99, 235, {0.08 + 0.6 * p:.2f})">'
            f"{html.escape(s['char'])}</span>"
        )
    return (
        '<div style="font-family: ui-monospace, Menlo, monospace; white-space: pre-wrap; '
        'line-height: 1.6; padding: 0.75rem; border: 1px solid rgba(128,128,128,0.3); '
        'border-radius: 0.5rem">' + "".join(parts) + "</div>"
    )


def use_example(prompt: str):
    st.session_state["prompt"] = prompt
    st.session_state["auto_write"] = True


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


st.set_page_config(page_title="MiniLLaMA", layout="centered")
model, tokenizer = load_model()

with st.sidebar:
    st.header("Settings")
    temperature = st.slider(
        "Creativity (temperature)", 0.0, 1.5, 0.7, 0.1,
        help="0 always takes the most likely character and soon repeats itself. "
        "Above 1 it starts inventing words.",
    )
    top_k = st.slider(
        "Choices per character (top-k)", 1, 65, 10,
        help="Only the k most likely characters can be picked. 65 means no limit.",
    )
    length = st.slider("Characters to write", 50, 600, 300, 50)
    seed = st.number_input("Seed", min_value=0, value=1337, help="Same seed and settings, same text.")
    use_cache = st.toggle(
        "Use KV cache", value=True,
        help="Remembers earlier work instead of re-reading the whole text for every new "
        "character. Same text either way, only the speed changes.",
    )

st.title("MiniLLaMA")
st.caption(
    f"A {model.get_num_params() / 1e6:.2f}M-parameter model trained on Shakespeare. "
    "It continues your text one character at a time. It can't answer questions."
)

with st.expander("What is this?"):
    st.markdown(
        "MiniLLaMA is a small version of the design behind Meta's LLaMA models, written from "
        "scratch in PyTorch and trained on about 1 MB of Shakespeare's plays. It has never "
        "seen anything else, so it writes in that style whatever you give it.\n\n"
        "It writes one character at a time. At each step it gives every possible next "
        "character a chance, picks one, adds it to the text and repeats. Below the result "
        "you can step through that process and see what it was choosing between.\n\n"
        "Code and results: [github.com/RaviShankar000/miniLLaMA](https://github.com/RaviShankar000/miniLLaMA)"
    )

st.write("Try one:")
for col, (label, text) in zip(st.columns(len(EXAMPLES)), EXAMPLES.items()):
    col.button(label, on_click=use_example, args=(text,), use_container_width=True)

st.session_state.setdefault("prompt", "ROMEO:\n")

with st.form("prompt_form"):
    prompt = st.text_area("Start of the text", key="prompt", height=100)
    submitted = st.form_submit_button("Write", type="primary")
compare = st.button(
    "Compare speed with and without the KV cache",
    help="Writes the same text twice, once each way, and times both.",
)

if st.session_state.pop("auto_write", False):
    submitted = True

if submitted or compare:
    st.session_state.pop("run", None)
    ids = tokenizer.encode(prompt)
    dropped = sorted({c for c in prompt if c not in tokenizer.char_to_idx})
    if not ids:
        st.error("Type at least one letter the model knows (English letters and basic punctuation).")
    else:
        start = tokenizer.decode(ids)
        if compare:
            with st.spinner("Writing it twice..."):
                steps, seconds = write(model, tokenizer, ids, length, temperature, top_k, True, seed)
                slow_steps, slow_seconds = write(model, tokenizer, ids, length, temperature, top_k, False, seed)
            comparison = {
                "with": len(steps) / seconds,
                "without": len(slow_steps) / slow_seconds,
                "same": [s["char"] for s in steps] == [s["char"] for s in slow_steps],
            }
            cache_used = True
        else:
            box = st.empty()
            steps, seconds = write(model, tokenizer, ids, length, temperature, top_k, use_cache, seed, box)
            box.empty()
            comparison, cache_used = None, use_cache
        st.session_state["run"] = {
            "start": start, "steps": steps, "seconds": seconds, "cache": cache_used,
            "dropped": dropped, "comparison": comparison,
        }

run = st.session_state.get("run")
if run:
    steps = run["steps"]
    if run["dropped"]:
        st.warning("The model doesn't know these characters, so they were left out: " + " ".join(run["dropped"]))

    st.markdown(coloured(run["start"], steps), unsafe_allow_html=True)
    st.caption(
        "Darker means the model was more sure of that character. Hover over one to see the "
        "number. You'll often see it unsure at the start of a word and sure by the end."
    )
    st.code(run["start"] + "".join(s["char"] for s in steps), language=None)

    cmp = run.get("comparison")
    if cmp:
        a, b, c = st.columns(3)
        a.metric("Without cache", f"{cmp['without']:.0f} char/s")
        b.metric("With cache", f"{cmp['with']:.0f} char/s")
        c.metric("Speedup", f"{cmp['with'] / cmp['without']:.1f}x")
        st.caption(
            ("Both ways wrote exactly the same text. " if cmp["same"] else "The two texts differed. ")
            + "The cache helps less once the text passes 256 characters, because it then has "
            "to be rebuilt for every new character."
        )
    else:
        a, b, c = st.columns(3)
        a.metric("Speed", f"{len(steps) / run['seconds']:.0f} char/s")
        b.metric("KV cache", "on" if run["cache"] else "off")
        c.metric("Characters processed", f"{sum(s['processed'] for s in steps):,}")

    st.subheader("How it picked each character")
    n = st.slider("Step", 1, len(steps), 1)
    step = steps[n - 1]
    before = run["start"] + "".join(s["char"] for s in steps[: n - 1])
    st.write("Text so far (the end of it):")
    st.code(before[-120:], language=None)
    st.write(
        f"It picked **{show_char(step['char'])}**, which the model gave a "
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
        f"For this step it processed {step['processed']} character(s). With the KV cache "
        "that is 1 after the first step, until the text passes 256 characters."
    )
