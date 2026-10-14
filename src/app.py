# frontend development using streamlit

import streamlit as st
import find_players as fp
from nba_api.stats.static import players

# to run this app, use the command: streamlit run src/app.py

st.title("NBA Player Prediction")
st.write("Hello, world! This is a simple Streamlit app for NBA player prediction.")

st.header("Player Analysis")
st.write("This is just me learning Streamlit. Try typing Curry or LeBron.")

name = st.text_input("Enter a player name: ")

if name != "".strip():
    player = fp.search_player(name)
    if player:
        st.write("Found players:")
        st.dataframe(player)
    else:
        st.write("Player not found.")

selectPlayer = st.selectbox("Or Pick Player to See Matches he played", 
                            options=[p['full_name'] for p in players.get_active_players()])

seasons = {
    '1': 2020,
    '2': 2021,
    '3': 2022,
    '4': 2023,
}
selectSeason = st.selectbox("Seasons", options=seasons.values())
match = fp.get_game_log(fp.search_player(selectPlayer)[0]['id'])
st.dataframe(match)
