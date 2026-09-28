import pandas as pd


def fill_numeric_mean(df, columns):

    df = df.copy()

    for column in columns:

        if column not in df.columns:
            continue

        if pd.api.types.is_numeric_dtype(
            df[column]
        ):

            df[column] = df[column].fillna(
                df[column].mean()
            )

    return df


def fill_numeric_median(df, columns):

    df = df.copy()

    for column in columns:

        if column not in df.columns:
            continue

        if pd.api.types.is_numeric_dtype(
            df[column]
        ):

            df[column] = df[column].fillna(
                df[column].median()
            )

    return df


def fill_categorical_mode(df, columns):
    df = df.copy()

    for column in columns:

        if column not in df.columns:
            continue

        if not df[column].mode().empty:

            df[column] = df[column].fillna(
                df[column].mode()[0]
            )

    return df