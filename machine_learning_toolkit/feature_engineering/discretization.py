from sklearn.preprocessing import KBinsDiscretizer
import pandas as pd

def equal_width_binning(df, columns, bins=5):

    df = df.copy()

    for column in columns:

        if column not in df.columns:
            continue

        df[f"{column}_bin"] = pd.cut(
            df[column],
            bins=bins,
            labels=False,
            include_lowest=True
        )

    return df


def quantile_binning(df, columns, bins=5):

    df = df.copy()

    for column in columns:

        if column not in df.columns:
            continue

        df[f"{column}_bin"] = pd.qcut(
            df[column],
            q=bins,
            labels=False,
            duplicates="drop"
        )

    return df