def create_interaction(
    df,
    column_a,
    column_b,
    operation
):

    df = df.copy()

    if (
        column_a not in df.columns or
        column_b not in df.columns
    ):
        return df

    name = (
        f"{column_a}_{operation}_{column_b}"
    )

    if operation == "multiply":

        df[name] = (
            df[column_a] *
            df[column_b]
        )

    elif operation == "add":

        df[name] = (
            df[column_a] +
            df[column_b]
        )

    elif operation == "subtract":

        df[name] = (
            df[column_a] -
            df[column_b]
        )

    elif operation == "divide":

        denominator = df[column_b].replace(
            0,
            float("nan")
        )

        df[name] = (
            df[column_a] /
            denominator
        )

    return df