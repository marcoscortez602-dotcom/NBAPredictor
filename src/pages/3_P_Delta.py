"""
P-Delta page: what the matchup feature is and whether it helped.

P-Delta is our custom matchup feature. This page explains it in plain terms and
shows the experiment that tests it: every model was run with and without the
P-Delta columns, and the paired bootstrap says whether the difference is real.

The numbers are typed in below from the team's validation results (28 model runs,
2024-25 validation season). If the experiments are re-run, update them.

Reads:  nothing
Writes: nothing
"""
import pandas as pd
import streamlit as st

# ---- paired bootstrap over 28 model runs (gain = improvement in validation MAE vs the same model's form-only version)
ABLATION = pd.DataFrame([
    ("+ P-Delta v1",                  0.0039, 18, 0),
    ("+ P-Delta v2",                  0.0014,  7, 10),
    ("+ both v1 and v2",              0.0038, 10, 0),
    ("+ both, plus exposure minutes", 0.0043, 11, 0),
], columns=["Feature set", "Average gain (points)", "Clearly better (of 28)", "Clearly worse (of 28)"])

st.title("P-Delta: does matchup history help?")

st.markdown("""
**The idea.** Some players score more against certain defenders. For a game, P-Delta looks at the
opponent's expected rotation (their previous 10 games), checks how the player has scored against those
defenders in the past, and compares that with his own usual scoring rate. Positive means he has historically
scored more than his average against that group.

**Two details that matter.**
- Small samples are noisy, so each matchup is **pulled toward the player's normal rate** (shrinkage, k = 20).
  A player who has barely faced a defender gets almost no adjustment.
- It is built only from games **before** the one being predicted, so there is no leakage.

**Versions.** v1 compares with the player's own baseline. v2 compares with a baseline scaled by how much
matchup time the player has had. A `coverage` column records how much of the rotation he has actually faced.
""")

st.subheader("The test: each model with and without P-Delta")
st.write("We ran 28 model runs, each on a form-only version (season, last-5 and last-10 averages, minutes, "
         "rest, home or away) and on versions that add P-Delta, and compared them with a paired bootstrap.")
st.dataframe(ABLATION.style.format({"Average gain (points)": "{:.4f}"}), hide_index=True)
st.bar_chart(ABLATION.set_index("Feature set")["Average gain (points)"],
             y_label="Average MAE improvement over form-only (points)")

st.subheader("What we found")
c1, c2, c3 = st.columns(3)
c1.metric("Best model with P-Delta (MAE)", "4.9991")
c2.metric("Best form-only model (MAE)", "4.9998")
c3.metric("Difference", "0.0007 points")

st.markdown("""
- **Small and uneven.** v1 was clearly better in 18 of 28 runs and never clearly worse, but the average
  gain is only about 0.004 points.
- **Helps weaker models most.** The gain is biggest for overfit or shallow models (random forest up to 0.024,
  deeper XGBoost about 0.019, shallow gradient boosting up to 0.017).
- **Disappears for the best models.** No version clearly helped any LightGBM model, and for Ridge and Lasso
  only v1 helped, by about 0.0008.
- **Not just extra columns.** Against a control that adds only the coverage column, v1 still came out ahead
  (about 0.009 points for shallow gradient boosting), so some of the gain really is matchup information.
- **v2 does not help.** It was clearly worse than form-only in 10 of 28 runs.
- **The shrinkage setting barely matters.** Trying k from 1 to 160 moved MAE by about 0.01 points or less.
""")

st.success("**Bottom line:** P-Delta carries a little real information, but for the best models it adds almost "
           "nothing beyond a player's own recent scoring. A small or null result is a valid finding.")

with st.expander("A note on importance versus benefit"):
    st.write("In the final LightGBM model, P-Delta v1 has the largest P-Delta importance (0.019) and v2 is near "
             "zero (0.002). Importance shows how much the model relies on a feature, not how much it improves "
             "accuracy, so it does not contradict the table above.")

with st.expander("Caveats"):
    st.markdown("""
- The 28 runs are not fully independent: some are near-copies of each other, so the counts overstate how much
  separate evidence we have.
- The coverage-only control was run for two models only.
- Everything uses one validation season.
""")
