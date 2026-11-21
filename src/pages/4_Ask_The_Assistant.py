"""
Ask page: chat with the Claude assistant about players' points, rebounds and assists.

The assistant is a Claude tool-calling agent (src/agent.py). It looks players up,
reads their recent form, checks matchup history (P-Delta), runs the team's final
model for a prediction with an 80% range, and explains the prediction with SHAP.
Every number in an answer comes from those tools, never from Claude's memory.

Needs the ANTHROPIC_API_KEY environment variable (or a Streamlit secret of the
same name). Each question costs roughly a few cents.

Reads:   everything agent_tools reads; the Anthropic API
Writes:  nothing
"""
import os

import streamlit as st

from agent import run_agent
from app_shared import get_tools

MAX_QUESTIONS = 15          # keeps one chat from growing (and costing) without limit

st.title("Ask the Assistant")
st.caption("Ask in plain English about points, rebounds or assists, e.g. \"How many points will Curry score against "
           "Denver at home?\", \"How many rebounds will Jokic get on 2026-04-13?\", \"Why does the model predict that?\" "
           "or \"Who should I start, Edwards at DEN or Booker vs LAL?\"")


def api_key_available():
    if os.environ.get("ANTHROPIC_API_KEY"):
        return True
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:                       # no secrets file
        key = None
    if key:
        os.environ["ANTHROPIC_API_KEY"] = key
        return True
    return False


if not api_key_available():
    st.error("No API key found. Set the ANTHROPIC_API_KEY environment variable in the terminal "
             "before running `streamlit run src/app.py`.")
    st.stop()

tools = get_tools()
st.caption(f"Data runs through {tools.data_through}. Predictions are estimates: about 8 in 10 games land "
           f"inside the range shown, and one in five does not.")

if "chat" not in st.session_state:
    st.session_state.chat = []          # what is displayed: {"role", "content", "steps"}
    st.session_state.history = []       # what Claude sees (kept by run_agent)

with st.sidebar:
    if st.button("Start a new conversation"):
        st.session_state.chat, st.session_state.history = [], []
        st.rerun()

for m in st.session_state.chat:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("steps"):
            with st.expander("Tools used"):
                for s in m["steps"]:
                    st.write(f"**{s['tool']}**  {s['input']}")

asked = sum(m["role"] == "user" for m in st.session_state.chat)
question = st.chat_input("Ask about a player's points...", disabled=asked >= MAX_QUESTIONS)
if asked >= MAX_QUESTIONS:
    st.info("That is the limit for one conversation. Start a new one from the sidebar.")

if question:
    st.session_state.chat.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    before = len(st.session_state.history)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                answer, steps = run_agent(question, tools, history=st.session_state.history)
        except Exception as e:                       # network, key, rate limit...
            del st.session_state.history[before:]    # drop the half-finished exchange
            answer, steps = f"Sorry, something went wrong talking to Claude ({type(e).__name__}). Please try again.", []
        st.markdown(answer)
        if steps:
            with st.expander("Tools used"):
                for s in steps:
                    st.write(f"**{s['tool']}**  {s['input']}")
    st.session_state.chat.append({"role": "assistant", "content": answer, "steps": steps})
