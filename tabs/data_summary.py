import pandas as pd
import streamlit as st


def render(df):
    st.header("📊 Dataset Summary")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Rows", df.shape[0])
    col2.metric("Columns", df.shape[1])
    col3.metric("Missing Values", int(df.isnull().sum().sum()))
    col4.metric("Duplicates", int(df.duplicated().sum()))

    st.subheader("Dataset Preview")
    st.dataframe(df.head(10), width="stretch")

    st.subheader("Column Information")
    column_info = pd.DataFrame(
        {
            "Column": df.columns,
            "Data Type": [str(df[c].dtype) for c in df.columns],
            "Missing Values": [int(df[c].isnull().sum()) for c in df.columns],
            "Unique Values": [int(df[c].nunique()) for c in df.columns],
        }
    )
    st.dataframe(column_info, width="stretch")