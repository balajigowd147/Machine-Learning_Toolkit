def remove_outliers_iqr(df, columns):

    df = df.copy()

    for column in columns:

        if column not in df.columns:
            continue

        if df[column].nunique() <= 2:
            continue

        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)

        iqr = q3 - q1

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr

        df = df[
            (df[column] >= lower) &
            (df[column] <= upper)
        ]

    return df