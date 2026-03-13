import numpy as np

def log_transform(df, column):

    df[f"{column}_log"] = np.log1p(df[column])

    return df


def sqrt_transform(df, column):

    df[f"{column}_sqrt"] = np.sqrt(df[column])

    return df