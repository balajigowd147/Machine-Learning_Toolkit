import pandas as pd

from sklearn.preprocessing import (
    LabelEncoder,
    OneHotEncoder,
    OrdinalEncoder
)


def label_encode(df, columns):

    df = df.copy()

    for column in columns:

        if column not in df.columns:
            continue

        encoder = LabelEncoder()

        df[column] = encoder.fit_transform(
            df[column].astype(str)
        )

    return df


def one_hot_encode(df, columns):

    df = df.copy()

    columns = [
        col for col in columns
        if col in df.columns
    ]

    if not columns:
        return df

    df = pd.get_dummies(
        df,
        columns=columns,
        drop_first=False
    )

    return df


def ordinal_encode(df, columns, categories="auto"):

    df = df.copy()

    columns = [
        col for col in columns
        if col in df.columns
    ]

    if not columns:
        return df

    encoder = OrdinalEncoder(
        categories=categories,
        handle_unknown="use_encoded_value",
        unknown_value=-1
    )

    df[columns] = encoder.fit_transform(
        df[columns].astype(str)
    )

    return df


def frequency_encode(df, columns):

    df = df.copy()

    for column in columns:

        if column not in df.columns:
            continue

        frequencies = (
            df[column]
            .value_counts(normalize=True)
        )

        df[f"{column}_frequency"] = (
            df[column].map(frequencies)
        )

    return df