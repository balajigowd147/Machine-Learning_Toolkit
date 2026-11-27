import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings("ignore", category=RuntimeWarning)

def analyze_dataset(df, target_column):

    profile = {}

    profile["dataset"] = {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "column_names": df.columns.tolist()
    }

    numerical_cols = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_cols = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    profile["numerical_columns"] = numerical_cols
    profile["categorical_columns"] = categorical_cols

    column_info = {}

    for col in df.columns:

        column_info[col] = {
            "dtype": str(df[col].dtype),
            "unique_count": int(df[col].nunique()),
            "missing_count": int(df[col].isnull().sum()),
            "missing_percentage": round(
                float(df[col].isnull().mean() * 100),
                2
            )
        }

    profile["columns"] = column_info

    missing_values = {}

    for col in df.columns:

        count = int(df[col].isnull().sum())

        missing_values[col] = {
            "count": count,
            "percentage": round(
                float(df[col].isnull().mean() * 100),
                2
            )
        }

    profile["missing_values"] = missing_values

    numerical_statistics = {}

    for col in numerical_cols:

        stats = df[col].describe()

        numerical_statistics[col] = {
            "count": float(stats["count"]),
            "mean": float(stats["mean"]),
            "std": float(stats["std"]),
            "min": float(stats["min"]),
            "25%": float(stats["25%"]),
            "50%": float(stats["50%"]),
            "75%": float(stats["75%"]),
            "max": float(stats["max"])
        }

    profile["numerical_statistics"] = numerical_statistics

    categorical_statistics = {}

    for col in categorical_cols:

        value_counts = df[col].value_counts(dropna=False)

        categorical_statistics[col] = {
            "unique_count": int(df[col].nunique()),
            "top_categories": {
                str(k): int(v)
                for k, v in value_counts.head(10).items()
            }
        }

    profile["categorical_statistics"] = categorical_statistics

    skewness = {}

    for col in numerical_cols:

        if col == target_column and df[col].nunique() <= 2:
            continue

        value = df[col].skew()

        if pd.notna(value):
            skewness[col] = round(float(value), 4)

    profile["skewness"] = skewness

    outliers = {}

    for col in numerical_cols:
        if df[col].nunique() <= 2:
            continue

        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)

        iqr = q3 - q1

        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr

        mask = (
            (df[col] < lower_bound) |
            (df[col] > upper_bound)
        )

        count = int(mask.sum())

        outliers[col] = {
            "count": count,
            "percentage": round(
                float(count / len(df) * 100),
                2
            ),
            "lower_bound": float(lower_bound),
            "upper_bound": float(upper_bound)
        }

    profile["outliers"] = outliers

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    target = df[target_column]

    target_info = {
        "name": target_column,
        "dtype": str(target.dtype),
        "unique_count": int(target.nunique()),
        "missing_count": int(target.isnull().sum())
    }

    if target.dtype == "object" or str(target.dtype) == "category":
        problem_type = "classification"

    elif target.nunique() <= 10:
        problem_type = "classification"

    else:
        problem_type = "regression"

    target_info["problem_type"] = problem_type

    if problem_type == "classification":

        distribution = target.value_counts()

        target_info["classes"] = [
            str(x) for x in distribution.index.tolist()
        ]

        target_info["class_distribution"] = {
            str(k): int(v)
            for k, v in distribution.items()
        }

        target_info["class_percentages"] = {
            str(k): round(float(v / len(target) * 100), 2)
            for k, v in distribution.items()
        }

    profile["target"] = target_info

    target_relationships = {}

    if problem_type == "classification":

        if pd.api.types.is_numeric_dtype(target):

            correlations = {}

            for col in numerical_cols:

                if col == target_column:
                    continue

                try:
                    corr = df[col].corr(target)

                    if pd.notna(corr):
                        correlations[col] = round(
                            float(corr),
                            4
                        )

                except Exception:
                    pass

            correlations = dict(
                sorted(
                    correlations.items(),
                    key=lambda x: abs(x[1]),
                    reverse=True
                )
            )

            target_relationships["numeric_correlations"] = correlations

    else:

        correlations = {}

        for col in numerical_cols:

            if col == target_column:
                continue

            try:
                corr = df[col].corr(target)

                if pd.notna(corr):
                    correlations[col] = round(
                        float(corr),
                        4
                    )

            except Exception:
                pass

        target_relationships["numeric_correlations"] = dict(
            sorted(
                correlations.items(),
                key=lambda x: abs(x[1]),
                reverse=True
            )
        )

    profile["target_relationships"] = target_relationships

    suspicious_zero_columns = []

    if len(numerical_cols) <= 60:

        for col in numerical_cols:

            if col == target_column:
                continue

            series = df[col].dropna()

            if series.nunique() <= 2:
                continue

            zero_count = int((series == 0).sum())

            if zero_count == 0:
                continue

            zero_percentage = zero_count / len(series) * 100

            if zero_percentage >= 90:
                continue

            non_zero = series[series != 0]

            suspicious_zero_columns.append({
                "column": col,
                "zero_count": zero_count,
                "zero_percentage": round(float(zero_percentage), 2),
                "min_non_zero": float(non_zero.min()),
                "median_non_zero": float(non_zero.median())
            })

    suspicious_zero_columns = sorted(
        suspicious_zero_columns,
        key=lambda item: item["zero_percentage"]
    )[:15]

    profile["suspicious_zero_columns"] = suspicious_zero_columns

    profile["sample_rows"] = (
        df.head(5)
        .replace({np.nan: None})
        .to_dict(orient="records")
    )

    return profile