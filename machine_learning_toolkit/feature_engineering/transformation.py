import numpy as np

from sklearn.preprocessing import (
    PowerTransformer,
    QuantileTransformer
)


def log_transform(df, columns):

    df = df.copy()

    for column in columns:

        if column not in df.columns:
            continue

        # log1p requires values >= 0
        if (df[column] >= 0).all():

            df[f"{column}_log"] = np.log1p(
                df[column]
            )

    return df


def sqrt_transform(df, columns):

    df = df.copy()

    for column in columns:

        if column not in df.columns:
            continue

        if (df[column] >= 0).all():

            df[f"{column}_sqrt"] = np.sqrt(
                df[column]
            )

    return df


def yeo_johnson_transform(df, columns):

    df = df.copy()

    columns = [
        col for col in columns
        if col in df.columns
    ]

    if not columns:
        return df

    transformer = PowerTransformer(
        method="yeo-johnson"
    )

    transformed = transformer.fit_transform(
        df[columns]
    )

    for i, column in enumerate(columns):

        df[f"{column}_yeojohnson"] = (
            transformed[:, i]
        )

    return df


def quantile_transform(df, columns):

    df = df.copy()

    columns = [
        col for col in columns
        if col in df.columns
    ]

    if not columns:
        return df

    transformer = QuantileTransformer(
        output_distribution="normal",
        random_state=42
    )

    transformed = transformer.fit_transform(
        df[columns]
    )

    for i, column in enumerate(columns):

        df[f"{column}_quantile"] = (
            transformed[:, i]
        )

    return df