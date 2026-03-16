import streamlit as st
import pandas as pd
from machine_learning_toolkit.data_loading.load_data import load_data

from machine_learning_toolkit.visualization.plot_box import plot_boxplot
from machine_learning_toolkit.visualization.plot_histogram import plot_histogram
from machine_learning_toolkit.visualization.plot_qqplot import plot_qq
from machine_learning_toolkit.visualization.before_after_scaling import plot_before_after_scaling

from machine_learning_toolkit.pipeline import run_pipeline

from machine_learning_toolkit.models.decision_tree import train_model as dt_model
from machine_learning_toolkit.models.K_nearest_neighbour import train_model as knn_model
from machine_learning_toolkit.models.linear_regression import train_model as linear_model
from machine_learning_toolkit.models.logistic_regression import train_model as logic_model
from machine_learning_toolkit.models.random_forest import train_model as rf_model

from machine_learning_toolkit.model_validation.regression_validation import regression_evaluation
from machine_learning_toolkit.model_validation.classification_metrics import classification_evaluation

st.set_page_config(page_title="ML Toolkit", layout="wide")
st.markdown("""
<style>

/* Increase TAB text size */
.stTabs [role="tab"] p {
    font-size: 22px !important;
    font-weight: 700 !important;
}

/* Reduce metric numbers */
div[data-testid="stMetricValue"] {
    font-size: 18px !important;
}

/* Reduce metric labels */
div[data-testid="stMetricLabel"] {
    font-size: 14px !important;
}

</style>
""", unsafe_allow_html=True)

st.title("🤖 Machine Learning Toolkit")

st.sidebar.header("⚙ Control Panel")

dataset = st.sidebar.text_input("Upload Dataset csv / url")
if dataset is not None:
    df = load_data(dataset)
else:
    st.warning("Please upload a dataset.")

columns = list(df.columns)
target = st.sidebar.selectbox("Target Column",columns )

models = {
    "Linear Regression": linear_model,
    "Logistic Regression": logic_model,
    "Decision Tree": dt_model,
    "KNN": knn_model,
    "Random Forest": rf_model}
model_list = list(models.keys())

train_model = st.sidebar.selectbox("Select Model",model_list)

if dataset is not None:

    tab1, tab2, tab3 = st.tabs(["📊 Data Summary","📈 Visualization","🤖 Train Model"])

    with tab1:
        st.header("Dataset Summary")
        st.dataframe(df.head())
        st.write(df.isnull().sum())
        st.write(df.shape)
        st.write(df.columns)

    with tab2:

        st.header("Visualization")

        st.title("Feature Engineering Theory")

        with open("machine_learning_toolkit/feature_engineering/feature_engineering_theory.md") as f:
            st.markdown(f.read())

        x_column = st.selectbox(
        "Select X-axis column",
        df.columns,
        key="x_column")

        y_column = st.selectbox(
        "Select Y-axis column",
        df.columns,
        key="y_column")

        plot_type = st.selectbox(
        "Select Plot Type",
        ["Histogram", "Before and After", "Box Plot" , "QQ Plot"],
        key="plot_type")

        if st.button("Generate Plot"):

            if plot_type == "Histogram":
                fig = plot_histogram(df  , x_column)

            elif plot_type == "QQ Plot":
                fig = plot_qq(df , x_column)
        
            elif plot_type == "Box Plot":
                fig = plot_boxplot(df , x_column)

            else:
                fig = plot_before_after_scaling(df , x_column)
        
            st.pyplot(fig)

    with tab3:

        st.header("Model Training")
        if st.button("Train Model"):
            selected_model = models[train_model]

            model, X_test, y_test = run_pipeline(df, target, selected_model)

            if model == "Linear Regression":

                rmse, se = regression_evaluation(model, X_test, y_test)

                st.subheader("Regression Metrics")
                col1 , col2 = st.columns(2)
                col1.metric("RMSE:", rmse)
                col2.metric("Squared Error:", se)

            else:

                acc, prec, recall, f1 = classification_evaluation(model, X_test, y_test)

                st.subheader("Classification Metrics")
                col1 , col2 , col3 , col4 = st.columns(4)
                col1.metric("Accuracy:", acc)
                col2.metric("Precision:", prec)
                col3.metric("Recall:", recall)
                col4.metric("F1 Score:", f1)

