from sklearn.preprocessing import KBinsDiscretizer

def apply_binning(df, target_column):

    numeric_cols = df.select_dtypes(include=["int64","float64"]).columns.tolist()

    if target_column in numeric_cols:
        numeric_cols.remove(target_column)

    print("\nApplying Binning to Numeric Columns:")
    print(numeric_cols)

    kb = KBinsDiscretizer(
        n_bins=3,
        encode="ordinal",
        strategy="quantile"
    )

    for col in numeric_cols:

        df[f"{col}_bin"] = kb.fit_transform(df[[col]])

    return df