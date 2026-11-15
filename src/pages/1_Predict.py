"""
Predict page: estimate one player's points for one upcoming game.

The user searches for a player, picks the opponent, data and home or away,
and the final blended model(Ridge + LightGBM + Gradient Boosting) predicts
their points. Also shows each model's own prediction and the inputs it used.

Reads: models/ensemble_blend_final.joblib, data/raw player logs and matchups
Writes: nothing
"""
import streamlit as st
from agent_features import FeatureBuilder,predict_game, CannotPredict
from final_eval import load_final
import pandas as pd

st.title("Predict a Player's Points")

@st.cache_resource(show_spinner="Loading game data (about a minute)...")
def load_builder():
    return FeatureBuilder()

@st.cache_resource
def load_model():
    blend, meta= load_final()
    return blend

fb = load_builder()
blend = load_model()

name = st.text_input("Enter a player name: ", placeholder="e.g. Curry")

if not name.strip():
    st.stop()

found = fb.find_player(name)
if found.empty:
    st.warning("Player not found.")
    st.stop()

choice = st.selectbox("Player", found.index, 
                      format_func=lambda i: f"{found.loc[i, 'PlayerName']} ({found.loc[i, 'Team']})")
player_id = int(found.loc[choice, "PlayerID"])
opponent = st.selectbox("Opponent", sorted(fb.abbr.values()))
date = st.date_input("Game date", value=fb.last_date.date())
game_date = pd.Timestamp(date).as_unit("us")
is_home = st.toggle("Home")

if st.button("Predict"):
    try: 
        out = predict_game(fb, player_id, opponent,game_date,is_home,blend=blend)
    except CannotPredict as e:
        st.warning(str(e))
        st.stop()
    st.metric("Predicted Points", out["predicted_points"])

    st.subheader("Each model's prediction")
    c1,c2,c3 =st.columns(3)
    for col, (model, value) in zip([c1, c2, c3], out["model_predictions"].items()):
        col.metric(model, value)

    with st.expander("Features the model used"):
        st.dataframe(out["features"])

    st.caption(f"Based on {out['earlier_games_used']} earlier games. "
               f"Data through {out['data_through']}.")