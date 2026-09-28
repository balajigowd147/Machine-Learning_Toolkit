from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler
)


def standard_scale(df, columns):

    df = df.copy()

    columns = [
        col for col in columns
        if col in df.columns
    ]

    scaler = StandardScaler()

    if columns:
        df[columns] = scaler.fit_transform(
            df[columns]
        )

    return df


def minmax_scale(df, columns):

    df = df.copy()

    columns = [
        col for col in columns
        if col in df.columns
    ]

    scaler = MinMaxScaler()

    if columns:
        df[columns] = scaler.fit_transform(
            df[columns]
        )

    return df


def robust_scale(df, columns):

    df = df.copy()

    columns = [
        col for col in columns
        if col in df.columns
    ]

    scaler = RobustScaler()

    if columns:
        df[columns] = scaler.fit_transform(
            df[columns]
        )

    return df


def maxabs_scale(df, columns):

    df = df.copy()

    columns = [
        col for col in columns
        if col in df.columns
    ]

    scaler = MaxAbsScaler()

    if columns:
        df[columns] = scaler.fit_transform(
            df[columns]
        )

    return df