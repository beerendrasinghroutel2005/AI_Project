import streamlit as st

st.set_page_config(
    page_title="Ideal C-D Nozzle Performance Analysis & ML Prediction",
    page_icon="\u2699",
    layout="wide",
    initial_sidebar_state="expanded",
)

from ui.common import apply_style

apply_style()

pages = [
    st.Page("pages/overview.py", title="1 | Project Overview", icon="\U0001F4CB"),
    st.Page("pages/physics_analysis.py", title="2 | Physics-Based Analysis", icon="\U0001F9EA"),
    st.Page("pages/flow_visualization.py", title="3 | Flow Visualization", icon="\U0001F4C8"),
    st.Page("pages/ml_prediction.py", title="4 | ML Prediction", icon="\U0001F916"),
    st.Page("pages/comparison.py", title="5 | Physics vs ML Comparison", icon="\u2696"),
    st.Page("pages/dataset_explorer.py", title="6 | Dataset Explorer", icon="\U0001F4C1"),
    st.Page("pages/model_evaluation.py", title="7 | Model Evaluation", icon="\U0001F4CA"),
    st.Page("pages/theory_documentation.py", title="8 | Theory & Documentation", icon="\U0001F4D6"),
]

nav = st.navigation(pages)
nav.run()
