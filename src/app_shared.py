"""
Loaders shared by the Streamlit pages, so the game data and the final model are
loaded once per app run no matter how many pages use them. (Streamlit shares a
cached resource only when pages call the very same function.)

    from app_shared import get_builder, get_blend, get_tools

    get_builder()   the FeatureBuilder (reads the player logs and matchups; about a minute)
    get_blend()     the final blend
    get_tools()     the agent's tools, built from the two above

Reads:   data and models, through agent_features / final_eval / prediction_ranges
Writes:  nothing
"""
import streamlit as st

from agent_features import FeatureBuilder
from agent_tools import AgentTools
from final_eval import load_final


@st.cache_resource(show_spinner="Loading game data (about a minute)...")
def get_builder():
    return FeatureBuilder()


@st.cache_resource(show_spinner="Loading the model...")
def get_blend():
    blend, _ = load_final()
    return blend


@st.cache_resource(show_spinner="Starting the assistant...")
def get_tools():
    return AgentTools(fb=get_builder(), blend=get_blend())
