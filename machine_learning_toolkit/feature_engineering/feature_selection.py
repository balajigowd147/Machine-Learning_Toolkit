from sklearn.feature_selection import (
    VarianceThreshold
)
import pandas as pd

def remove_low_variance_features(
    df,
    columns,
    threshold=0.0
):

    df = df.copy()

    selected = df[
        columns
    ]

    selector = VarianceThreshold(
        threshold=threshold
    )

    transformed = selector.fit_transform(
        selected
    )

    selected_columns = [
        columns[i]
        for i, keep in enumerate(
            selector.get_support()
        )
        if keep
    ]

    df = df.drop(
        columns=columns
    )

    result = pd.DataFrame(
        transformed,
        columns=selected_columns,
        index=df.index
    )

    return pd.concat(
        [df, result],
        axis=1
    )