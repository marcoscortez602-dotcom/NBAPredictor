"""
Homepage of the NBA Points Predictor web app (Streamlit)

Shows the project question, the team, the headline validation and test results
(season-average baseline vs the final blended model) and a short summary
of how the model works. The other pages live in src/pages/ and appear in
the sidebar:
    1_Predict.py             predict one player's points for one game
    2_Result.py              compare the models on the validation and test seasons
    3_P_Delta.py             what P-Delta is and whether it helped
    4_Ask_the_Assistant.py   ask questions in plain English (points, rebounds, assists)

Run from the project folder:
    streamlit run src/app.py

Reads:  nothing (validation numbers are from final_fit.ipynb, season 2024-25;
        test numbers are the one-time 2025-26 scores)
Writes: nothing
"""
import streamlit as st

st.set_page_config(page_title="NBA Points Predictor", layout="wide")

st.title("NBA Player Points Predictor")
st.write("Can we predict how many points an NBA player will score "
         "in their next game, using only what we know before tip-off?")
st.caption("COMP 569 . Marcos Cortez, Kelvin Jinn, Elijah Stenberg")

st.subheader("Validation season (2024-25)")
col1, col2, col3 = st.columns(3)
col1.metric("Baseline MAE (season average)", "5.107")
col2.metric("Our model MAE", "4.997", delta="-0.110", delta_color="green")
col3.metric("Validation games scored", "19,805")

st.subheader("Held-out test season (2025-26), scored once")
t1, t2, t3 = st.columns(3)
t1.metric("Points MAE: baseline", "5.075")
t2.metric("Points MAE: our model", "4.955", delta="-0.119", delta_color="green")
t3.metric("Final model trained on", "76,134 games")
st.caption("The final model is refit on 2021-22 to 2024-25 and was scored once on 2025-26. "
           "Rebounds and assists also beat their baselines, by about 2%.")

st.markdown("""
### How it works
1. Recent form: season, career, last-5 and last-10 averages for points and minutes, plus rest days and home or away.
2. Matchup history (P-Delta): how a player has scored against the opponent's likely defenders,
with small samples shrunk toward the player's normal rate.
3. A blend of three models: Ridge regression, LightGBM and Gradient Boosting, averaged together.
4. An AI assistant answers plain-English questions for points, rebounds and assists, with an 80% range
and an explanation of what drove each prediction.
""")

st.info("Use the sidebar to predict a game, compare models, see whether matchup history helps, "
        "or ask the assistant.")
