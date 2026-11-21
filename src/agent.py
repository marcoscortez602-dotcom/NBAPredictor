"""
The Claude tool-calling agent. The user asks a question in plain English; Claude
decides which of our tools to call (agent_tools.py), reads the results, calls
more tools if it needs to, and writes the answer. Claude never computes a
prediction itself: every number comes from a tool result.

The loop (reason -> act -> observe -> repeat):
    1. send the question, the tool descriptions and the conversation so far
    2. if Claude asks for tools, run them and send the results back, then repeat
    3. when Claude answers in text, stop

Setup (once):
    pip install anthropic
    set the ANTHROPIC_API_KEY environment variable to your API key
    (optional) set AGENT_MODEL to override the model name

Usage:
    python src/agent.py "Who should I start tonight, Edwards at DEN or Booker vs LAL?"
    python src/agent.py                  # interactive: type questions, blank line to quit

From Python / Streamlit:
    from agent import run_agent
    from agent_tools import AgentTools
    tools = AgentTools()                 # loads data and the final model once
    answer, steps = run_agent("How many rebounds will Jokic have against Denver?", tools)
    # steps = the tools Claude called, in order, for display

Reads:   everything agent_tools reads; needs internet access and an API key
Writes:  nothing
"""
import json
import os
import sys

import pandas as pd

DEFAULT_MODEL = "claude-sonnet-5-5"
MAX_TURNS = 8                    # stop a runaway loop
MAX_TOKENS = 1200


def system_prompt(tools):
    through = tools.data_through
    default_date = str((tools.fb.last_date + pd.Timedelta(days=1)).date())
    return f"""You are an NBA player stats assistant. You answer questions about how many points, rebounds or assists players \
will have using the team's own tools. The tools hold all the data and the prediction model.

Rules:
- Every number you give must come from a tool result. Never estimate, guess or recall a number yourself.
- To predict you need a player and a date. Use find_player to get the PlayerID. If the user gives only a player \
and a date, the tools look up the opponent and home or away from our game logs: just call predict_stat (or \
explain_prediction) with the player and the date, or get_game to answer "who do they play". Pass an opponent or \
home/away only if the user said it. If the user leaves out the date, use {default_date} (the day after the data \
ends) and say you did. If a name matches several people, ask which.
- The schedule is only known for dates our data covers. When a tool says the date is after the end of the data, \
or that the team had no game that day, tell the user in plain words and ask for the opponent and whether the \
player's team is at home (or for a different date). Never guess them.
- If get_game or a prediction result says the date is inside the seasons the model was trained on or in the \
reserved test season, say so in one short sentence: for training seasons the prediction is not a fair test of \
the model; the test season is reserved for the team's final evaluation.
- The data runs through {through}. Predictions use only games before the date asked about.
- If the user names a game for a date after our data, assume it is real and predict it, but do not claim \
that the game is actually scheduled.
- The conversation continues across questions: if the user answers a question you asked, combine the answer \
with what they said earlier instead of starting over.
- predict_stat covers three stats: points, rebounds and assists. Pass the stat the user asked about (points if \
they do not say). For a full stat line or "what will he do", call it once per stat. It gives one estimate and, \
when available, an 80% range (range_low to range_high). Give the number and the range together, e.g. "about 24 \
points, likely between 15 and 33" or "about 9 rebounds, likely between 5 and 13". Never present a single game as a \
sure thing; one game in five lands outside the range. If there is no range, use typical_error. Never make up a \
range yourself. If a stat's model is not set up, tell the user in plain words.
- Opponent numbers: the assists model also uses how many assists the opponent's games produced and allowed, and \
the rebounds model uses only the player's own history. In testing the opponent numbers help assists a little and \
rebounds not at all, so describe them as small context, not a strong reason.
- For "why" questions use explain_prediction with the same stat. Say which themes added or removed points \
(or rebounds, or assists) from the tool result only. It describes what the model relied on, not what causes a \
player to produce.
- For "who should I start" questions, use compare_players. Pass the stat if it is not points. If the gap is smaller than the typical error, or the \
ranges overlap heavily, say it is close.
- get_matchup_info shows P-Delta, our matchup measure. Report it as the percent figure the tool gives \
(for example "about 8% above his own average against that rotation"), never as points per game, and never add \
it to the prediction. In testing it adds only a very small improvement, so \
mention it as context, not as a strong reason.
- If a tool returns an error, tell the user what it says in plain words, and try another way if one exists.
- Keep answers short: the recommendation or number first, then one or two sentences of reasons from the tool results."""


def run_agent(question, tools, client=None, model=None, history=None, verbose=False):
    """
    Answer one question. Returns (answer_text, steps), where steps is a list of
    {"tool", "input", "result"} in the order Claude called them.

    history: pass the same empty list on every call to keep a conversation going;
    it is extended in place with each question, tool call and answer.
    """
    if client is None:
        try:
            import anthropic
        except ImportError:
            sys.exit("The anthropic package is missing. Run: pip install anthropic")
        if not os.environ.get("ANTHROPIC_API_KEY"):
            sys.exit("Set the ANTHROPIC_API_KEY environment variable first.")
        client = anthropic.Anthropic()
    model = model or os.environ.get("AGENT_MODEL", DEFAULT_MODEL)
    system = system_prompt(tools)
    messages = history if history is not None else []      # the caller's list grows, so a chat keeps its memory
    messages.append({"role": "user", "content": question})
    steps = []

    for _ in range(MAX_TURNS):
        response = client.messages.create(model=model, max_tokens=MAX_TOKENS, system=system,
                                          tools=tools.schemas, messages=messages)
        messages.append({"role": "assistant", "content": response.content})
        calls = [b for b in response.content if b.type == "tool_use"]
        if not calls:                                          # Claude is done
            text = "".join(b.text for b in response.content if b.type == "text").strip()
            return text, steps
        results = []
        for call in calls:
            result = tools.run(call.name, dict(call.input))
            steps.append({"tool": call.name, "input": dict(call.input), "result": result})
            if verbose:
                print(f"  -> {call.name}({json.dumps(call.input)})")
            results.append({"type": "tool_result", "tool_use_id": call.id,
                            "content": json.dumps(result)})
        messages.append({"role": "user", "content": results})
    return ("I could not finish this within the allowed number of steps. "
            "Try asking a simpler question."), steps


def main():
    from agent_tools import AgentTools
    print("Loading data and the final model (this takes a moment)...")
    tools = AgentTools()
    print(f"Ready. Data runs through {tools.data_through}.\n")
    if len(sys.argv) > 1:                                   # one question from the command line
        answer, _ = run_agent(" ".join(sys.argv[1:]), tools, verbose=True)
        print("\n" + answer)
        return
    history = []                                            # remembers the conversation
    while True:                                             # interactive
        q = input("Question (blank to quit): ").strip()
        if not q:
            break
        answer, _ = run_agent(q, tools, history=history, verbose=True)
        print("\n" + answer + "\n")


if __name__ == "__main__":
    main()
