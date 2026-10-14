# frontend development using streamlit

import streamlit as st
import find_players as fp

# to run this app, use the command: streamlit run src/app.py

st.title("NBA Player Prediction")
st.write("Hello, world! This is a simple Streamlit app for NBA player prediction.")

st.header("Player Analysis")
st.write("This is just me learning Streamlit. Try typing Curry or LeBron.")

name = st.text_input("Enter a player name: ")
player = fp.search_player(name)
if player:
    st.write("Found players:")
    st.write(player)
else:
    st.write("Player not found.")