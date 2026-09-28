def group_aggregate(
    df,
    group_column,
    value_column,
    aggregations
):

    df = df.copy()

    if (
        group_column not in df.columns or
        value_column not in df.columns
    ):
        return df

    grouped = (
        df.groupby(group_column)[value_column]
        .agg(aggregations)
        .reset_index()
    )

    for aggregation in aggregations:

        new_column = (
            f"{group_column}_"
            f"{value_column}_"
            f"{aggregation}"
        )

        grouped = grouped.rename(
            columns={
                value_column:
                    new_column
            }
        )

        df = df.merge(
            grouped[
                [
                    group_column,
                    new_column
                ]
            ],
            on=group_column,
            how="left"
        )

    return df