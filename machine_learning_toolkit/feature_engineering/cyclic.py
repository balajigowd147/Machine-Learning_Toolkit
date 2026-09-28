import numpy as np


def cyclical_encode(
    df,
    column,
    period
):

    df = df.copy()

    if column not in df.columns:
        return df

    df[f"{column}_sin"] = np.sin(
        2 * np.pi * df[column] / period
    )

    df[f"{column}_cos"] = np.cos(
        2 * np.pi * df[column] / period
    )

    return df