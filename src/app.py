# frontend development using streamlit
"""
Homepage of the NBA Points Predictor web app (Streamlit)

Shows the project question, the team, the headline validation results
(season-average baseline vs the final blended model) and a short summary
of how the model works. The other pages live in src/pages/ and appear in
the sidebar:
    1_Predict.py  predict one player's points for one game
    2_Result.py   compare the models on the validation season
    3_P_Delta.py  what P-Delta is and whether it helped

Run from the project folder:
    streamlit run src/app.py

Reads:  nothing (the numbers are from final_fit.ipynb, validation season 2024-25)
Writes: nothing
"""
import streamlit as st
# to run this app, use the command: streamlit run src/app.py

st.set_page_config(page_title="NBA Points Predictor", layout="wide")

st.title("NBA Player Points Predictor")
st.write("Can we predict how many points an NBA player will score " 
"   in their next game, using only what we know before tip-off?")
st.caption("COMP 569 . Marcos Cortez, Kelvin Jinn, Elijah Stenberg")

col1, col2, col3 = st.columns(3)
col1.metric("Baseline MAE (season average)", "5.107")
col2.metric("Our model MAE", "4.997", delta="-0.110", delta_color="green")
col3.metric("Games used to train", "76,134")

st.markdown("""
### How it works
1. Recent form: season, career, last-5 and last-10 averages for points and minutes, plus rest days and home or away.
2. Matchup history (P-Delta): how a player has scored against the opponent's likely defenders, 
with small samples shrunk toward the player's normal rate.
3. A blend of three models: Ridge regression, LightGBM and Gradient Boosting, averaged together.
""")

st.info("Use the sidebar to predict a game, compare models, or see whether matchup history helps.")
