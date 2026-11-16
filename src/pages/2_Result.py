"""
Result page: how well do the models predict a player's points?

Compares the season-average baseline, the three models in the final blend and the
blend itself on the 2024-25 validation season (19,805 player-games), then shows
whether the differences are real (paired bootstrap) and what the numbers do not tell us.

The numbers are typed in below from the team's validation results (the blend
fit on the training seasons only). If the experiments are re-run, update them.
The 2025-26 test result is filled in once, after the one-time test run.

Reads:  nothing
Writes: nothing
"""
import pandas as pd
import streamlit as st

# ---- validation results (2024-25), model fit on 2021-22 to 2023-24 ----------
MODELS = pd.DataFrame([
    ("Season average (no model)", "none",            5.1071, 6.5798, 0.4376),
    ("Ridge, alpha=100",          "form + P-Delta v1", 4.9991, 6.4122, 0.4659),
    ("LightGBM, default",         "form + P-Delta v1 + v2 + exposure", 5.0047, 6.4237, 0.4639),
    ("Gradient boosting, shallow", "form + P-Delta v1 + v2 + exposure", 5.0055, 6.4162, 0.4652),
    ("Blend of the three (final model)", "mixed",    4.9968, 6.4083, 0.4665),
], columns=["Model", "Inputs", "MAE", "RMSE", "R2"])
BASELINE_MAE = float(MODELS.loc[0, "MAE"])
MODELS["Gain vs baseline"] = BASELINE_MAE - MODELS["MAE"]

BOOTSTRAP = pd.DataFrame([
    ("Blend vs Ridge",              0.0023, "-0.0032 to 0.0081", "Tie"),
    ("Blend vs LightGBM",           0.0079, "0.0028 to 0.0128",  "Blend clearly better"),
    ("Blend vs gradient boosting",  0.0087, "0.0052 to 0.0121",  "Blend clearly better"),
    ("Blend vs season average",     0.1103, "0.0809 to 0.1411",  "Blend clearly better"),
], columns=["Comparison", "MAE gain (points)", "95% interval", "Result"])

TEST_RESULT = None      # after the one-time test run: {"blend_mae": .., "baseline_mae": .., "gain": .., "low": .., "high": ..}

st.title("Results")
st.write("We predict a player's points in a game using only what was known before tip-off. "
         "The error measure is **MAE**: on average, how many points the prediction is off by. Lower is better.")

st.subheader("Validation season (2024-25)")
c1, c2, c3 = st.columns(3)
c1.metric("Season-average baseline MAE", f"{BASELINE_MAE:.3f}")
blend = MODELS.iloc[-1]
c2.metric("Final blend MAE", f"{blend['MAE']:.3f}", delta=f"-{blend['Gain vs baseline']:.3f}", delta_color="inverse")
c3.metric("Share of baseline error removed", f"{blend['Gain vs baseline'] / BASELINE_MAE:.1%}")

st.dataframe(MODELS.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "R2": "{:.4f}", "Gain vs baseline": "{:.4f}"}),
             hide_index=True)
st.caption("MAE and RMSE are in points. R2 is the share of game-to-game variation explained. "
           "19,805 validation player-games.")

st.subheader("How much better than the baseline?")
chart = MODELS[MODELS["Model"] != "Season average (no model)"].set_index("Model")["Gain vs baseline"]
st.bar_chart(chart, y_label="MAE improvement over the season average (points)")
st.write("Every model beats the season average, but only by about a tenth of a point. "
         "A player's own scoring history already carries most of the signal.")

st.subheader("Are the differences real?")
st.dataframe(BOOTSTRAP, hide_index=True)
st.caption("Paired bootstrap resampled by game date. If the interval does not include 0, the gain is clear.")
st.markdown("""
- The blend **ties** the best single model (Ridge). Its case is stability, not a bigger gain.
- The blend is **clearly better** than its two boosted members.
- All of them are **clearly better** than the season average, but the gain is small.
""")

st.subheader("Test season (2025-26)")
if TEST_RESULT is None:
    st.info("Not scored yet. The test season is scored exactly once, at the end, with the final model "
            "refit on 2021-22 to 2024-25. Nothing above was tuned on it.")
else:
    t1, t2, t3 = st.columns(3)
    t1.metric("Baseline MAE", f"{TEST_RESULT['baseline_mae']:.3f}")
    t2.metric("Final blend MAE", f"{TEST_RESULT['blend_mae']:.3f}",
              delta=f"-{TEST_RESULT['gain']:.3f}", delta_color="inverse")
    t3.metric("95% interval of the gain", f"{TEST_RESULT['low']:.3f} to {TEST_RESULT['high']:.3f}")

with st.expander("What these numbers do not tell us"):
    st.markdown("""
- The best validation figures are the best of about 200 trials (every model, feature set and setting we tried),
  so they are somewhat optimistic. The test season is the unbiased check.
- The blend's weights were fixed in advance (one third each), but its three members were chosen from
  validation results.
- The validation numbers come from a model fit on the training seasons only. The final model is refit on
  training plus validation, so the test score describes that refit model.
- A single game is very noisy: the 20 biggest validation misses were all games of 39 to 61 points.
""")
