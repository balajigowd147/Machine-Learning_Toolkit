import re


def text_length_features(
    df,
    columns
):

    df = df.copy()

    for column in columns:

        if column not in df.columns:
            continue

        text = (
            df[column]
            .fillna("")
            .astype(str)
        )

        df[f"{column}_char_count"] = (
            text.str.len()
        )

        df[f"{column}_word_count"] = (
            text.str.split().str.len()
        )

        df[f"{column}_digit_count"] = (
            text.apply(
                lambda x:
                sum(c.isdigit() for c in x)
            )
        )

    return df