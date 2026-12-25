import os

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

st.set_page_config(
    page_title="Machine Learning Toolkit",
    layout="wide"
)

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
        }
        [data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.06);
            border: 1px solid rgba(128, 128, 128, 0.18);
            border-radius: 8px;
            padding: 0.75rem 1rem;
        }
        [data-testid="stMetricLabel"] p {
            font-size: 0.85rem;
            font-weight: 500;
            opacity: 0.85;
        }
        hr {
            margin-top: 1.25rem;
            margin-bottom: 1.25rem;
            opacity: 0.35;
        }
        h1 {
            letter-spacing: -0.02em;
        }
        h2, h3 {
            letter-spacing: -0.01em;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

if not os.getenv("NVIDIA_API_KEY"):
    st.error("NVIDIA_API_KEY not found. Please add it to your .env file.")
    st.stop()


from tabs import data_summary, ai_analysis, visualization, train, chatbot
from insights import render_insights


st.title("Machine Learning Toolkit")

st.caption(
    "AI-powered dataset analysis, preprocessing, "
    "visualization and machine learning"
)


DEFAULT_STATE = {
    "df": None,
    "dataset_signature": None,
    "ai_result": None,
    "raw_plan": None,
    "ml_plan": None,
    "processed_df": None,
    "previous_target": None,
    "training_results": {},
    "preprocessing_report": None,
    "dataset_profile": None
}

for key, value in DEFAULT_STATE.items():
    if key not in st.session_state:
        st.session_state[key] = value


def reset_ai_state(reset_target=False):
    st.session_state.ai_result = None
    st.session_state.raw_plan = None
    st.session_state.ml_plan = None
    st.session_state.processed_df = None
    st.session_state.training_results = {}
    st.session_state.preprocessing_report = None
    st.session_state.dataset_profile = None
    st.session_state.chat_history = []

    if reset_target:
        st.session_state.previous_target = None


st.sidebar.header("Dataset Configuration")

uploaded_file = st.sidebar.file_uploader(
    "Upload Dataset",
    type=["csv", "json"]
)

if uploaded_file is not None:

    current_signature = (uploaded_file.name, uploaded_file.size)
    new_dataset = st.session_state.dataset_signature != current_signature

    if new_dataset:
        try:
            if uploaded_file.name.lower().endswith(".csv"):
                df = pd.read_csv(uploaded_file)
            elif uploaded_file.name.lower().endswith(".json"):
                df = pd.read_json(uploaded_file)
            else:
                st.error("Unsupported file format.")
                st.stop()

            st.session_state.df = df
            st.session_state.dataset_signature = current_signature

            # Reset AI state ONLY for a new dataset
            reset_ai_state(reset_target=True)

        except Exception as e:
            st.error(f"Could not load dataset: {e}")
            st.stop()
    else:
        df = st.session_state.df

    st.sidebar.success(f"Loaded: {uploaded_file.name}")
    st.sidebar.write(f"Rows: {df.shape[0]}")
    st.sidebar.write(f"Columns: {df.shape[1]}")

else:
    df = st.session_state.df

if df is None:
    st.info("Upload a CSV or JSON dataset from the sidebar to begin.")
    st.stop()


target = st.sidebar.selectbox("Target Column", df.columns.tolist())

if (
    st.session_state.previous_target is not None
    and st.session_state.previous_target != target
):
    # Old AI plan belongs to the old target
    reset_ai_state()

st.session_state.previous_target = target


tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "Data Summary",
        "AI Analysis",
        "Visualization",
        "Train & Evaluate",
        "Compare & Insights",
        "AI Assistant",
    ]
)

with tab1:
    data_summary.render(df)

with tab2:
    ai_analysis.render(df, target)

with tab3:
    visualization.render(df)

with tab4:
    train.render(df, target)

with tab5:
    st.header("Compare & Insights")

    plan = st.session_state.ml_plan or {}

    render_insights(
        st.session_state.training_results,
        plan.get("problem", {}).get("type")
    )

with tab6:
    chatbot.render(df, target)