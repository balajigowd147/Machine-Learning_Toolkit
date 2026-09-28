from sklearn.preprocessing import PolynomialFeatures
import pandas as pd


def polynomial_features(
    df,
    columns,
    degree=2
):

    df = df.copy()

    columns = [
        col for col in columns
        if col in df.columns
    ]

    if not columns:
        return df

    poly = PolynomialFeatures(
        degree=degree,
        include_bias=False
    )

    transformed = poly.fit_transform(
        df[columns]
    )

    names = poly.get_feature_names_out(
        columns
    )

    transformed_df = pd.DataFrame(
        transformed,
        columns=names,
        index=df.index
    )

    # Avoid duplicate original columns
    df = df.drop(
        columns=columns
    )

    df = pd.concat(
        [
            df,
            transformed_df
        ],
        axis=1
    )

    return df