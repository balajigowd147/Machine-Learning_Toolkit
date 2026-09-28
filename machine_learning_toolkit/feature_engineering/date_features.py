import pandas as pd


def extract_date_features(df, columns):

    df = df.copy()

    for column in columns:

        if column not in df.columns:
            continue

        date = pd.to_datetime(
            df[column],
            errors="coerce"
        )

        df[f"{column}_year"] = date.dt.year

        df[f"{column}_month"] = date.dt.month

        df[f"{column}_day"] = date.dt.day

        df[f"{column}_dayofweek"] = (
            date.dt.dayofweek
        )

        df[f"{column}_quarter"] = (
            date.dt.quarter
        )

        df[f"{column}_is_weekend"] = (
            date.dt.dayofweek >= 5
        ).astype(int)

    return df