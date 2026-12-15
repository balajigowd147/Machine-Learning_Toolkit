import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler,
    OrdinalEncoder,
    LabelEncoder,
    PowerTransformer,
    QuantileTransformer,
    KBinsDiscretizer
)

from .data_cleaning.registry import DATA_CLEANING_REGISTRY

from .feature_engineering.registry import (
    FEATURE_ENGINEERING_REGISTRY
)

from .feature_engineering.date_features import extract_date_features
from .feature_engineering.text_features import text_length_features
from tabs.utils import zero_column_names

from .models.registry import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS
)

from .visualization.registry import PLOT_REGISTRY

from .model_validation.registry import (
    CLASSIFICATION_METRICS,
    REGRESSION_METRICS
)

def execute_data_cleaning(
    df,
    cleaning_plan
):
    """
    Execute AI-recommended data cleaning operations.
    """

    result = df.copy()

    if not cleaning_plan:
        return result

    duplicate_plan = cleaning_plan.get(
        "duplicates",
        {}
    )

    if duplicate_plan.get(
        "required",
        False
    ):

        before = len(result)

        result = result.drop_duplicates()

        after = len(result)

        print(
            f"[Cleaning] Removed "
            f"{before - after} duplicate rows."
        )

    missing_plan = cleaning_plan.get(
        "missing_values",
        {}
    )

    if missing_plan.get(
        "required",
        False
    ):

        for action in missing_plan.get(
            "actions",
            []
        ):

            operation = action.get(
                "operation"
            )

            columns = action.get(
                "columns",
                []
            )

            if isinstance(
                columns,
                str
            ):
                columns = [columns]

            if operation not in DATA_CLEANING_REGISTRY:

                raise ValueError(
                    f"Unsupported cleaning "
                    f"operation: {operation}"
                )

            function = DATA_CLEANING_REGISTRY[
                operation
            ]

            for column in columns:

                if column not in result.columns:

                    raise ValueError(
                        f"Column '{column}' "
                        f"not found."
                    )

                result = function(
                    result,
                    column
                )

    outlier_plan = cleaning_plan.get(
        "outlier_handling",
        {}
    )

    if outlier_plan.get(
        "required",
        False
    ):

        for action in outlier_plan.get(
            "actions",
            []
        ):

            operation = action.get(
                "operation"
            )

            columns = action.get(
                "columns",
                []
            )

            if isinstance(
                columns,
                str
            ):
                columns = [columns]

            if operation not in DATA_CLEANING_REGISTRY:

                raise ValueError(
                    f"Unsupported outlier "
                    f"operation: {operation}"
                )

            function = DATA_CLEANING_REGISTRY[
                operation
            ]

            for column in columns:

                if column not in result.columns:

                    raise ValueError(
                        f"Column '{column}' "
                        f"not found."
                    )

                result = function(
                    result,
                    column
                )

    return result

def execute_feature_removal(
    df,
    removal_plan
):
    """
    Remove AI-recommended columns.
    """

    result = df.copy()

    if not removal_plan:
        return result

    columns_to_remove = []

    for item in removal_plan:

        if isinstance(
            item,
            str
        ):

            columns_to_remove.append(
                item
            )

        elif isinstance(
            item,
            dict
        ):

            columns_to_remove.extend(
                item.get(
                    "columns",
                    []
                )
            )

    # Remove duplicates
    columns_to_remove = list(
        dict.fromkeys(
            columns_to_remove
        )
    )

    existing_columns = [
        column
        for column in columns_to_remove
        if column in result.columns
    ]

    if existing_columns:

        print(
            f"[Feature Removal] Removing: "
            f"{existing_columns}"
        )

        result = result.drop(
            columns=existing_columns
        )

    return result

def execute_feature_engineering(
    df,
    feature_plan
):

    result = df.copy()

    if not feature_plan:
        return result

    for action in feature_plan:

        operation = action.get(
            "operation"
        )

        columns = action.get(
            "columns",
            []
        )

        if isinstance(
            columns,
            str
        ):

            columns = [columns]


        if operation not in FEATURE_ENGINEERING_REGISTRY:

            raise ValueError(
                f"Unsupported feature engineering "
                f"operation: {operation}"
            )

        function = FEATURE_ENGINEERING_REGISTRY[
            operation
        ]

        print(
            f"[Feature Engineering] "
            f"{operation} -> {columns}"
        )


        if operation in {

            "label_encoding",

            "one_hot_encoding",

            "ordinal_encoding",

            "frequency_encoding",

            "standard_scaling",

            "minmax_scaling",

            "robust_scaling",

            "maxabs_scaling",

            "log_transformation",

            "sqrt_transformation",

            "yeo_johnson",

            "quantile_transformation",

            "equal_width_binning",

            "quantile_binning",

        }:

            result = function(
                result,
                columns
            )

        elif operation == "date_features":

            for column in columns:

                if column not in result.columns:

                    continue

                result = function(
                    result,
                    column
                )

        elif operation == "text_length_features":

            for column in columns:

                if column not in result.columns:

                    continue

                result = function(
                    result,
                    column
                )

        else:

            raise ValueError(
                f"No execution rule for "
                f"operation: {operation}"
            )

    return result


def execute_preprocessing(
    df,
    plan,
    feature_registry=None
):

    result = df.copy()

    

    result = execute_data_cleaning(
        result,
        plan.get(
            "data_cleaning",
            {}
        )
    )


    result = execute_feature_removal(
        result,
        plan.get(
            "feature_removal",
            []
        )
    )

    result = execute_feature_engineering(
        result,
        plan.get(
            "feature_engineering",
            []
        )
    )

    return result


def execute_visualization(
    df,
    visualization,
    plot_registry=None
):
    """
    Execute one AI-recommended visualization.
    """

    registry = (
        plot_registry
        if plot_registry is not None
        else PLOT_REGISTRY
    )

    viz_type = visualization.get(
        "type"
    )

    if viz_type not in registry:

        raise ValueError(
            f"Visualization '{viz_type}' "
            f"not found."
        )

    function = registry[
        viz_type
    ]

    if viz_type in {
        "scatter_plot",
        "regression_plot",
        "hexbin"
    }:

        return function(
            df,
            visualization["x_column"],
            visualization["y_column"]
        )

    if viz_type in {
        "category_boxplot",
        "category_violin",
        "category_bar",
        "strip_plot"
    }:

        category_column = visualization.get(
            "category_column",
            visualization.get(
                "x_column"
            )
        )

        value_column = visualization.get(
            "value_column",
            visualization.get(
                "y_column"
            )
        )

        return function(
            df,
            category_column,
            value_column
        )

    if viz_type == "pairplot":

        columns = visualization.get(
            "columns"
        )

        if columns:

            return function(
                df,
                columns
            )

        return function(
            df
        )

    if viz_type in {
        "correlation_heatmap",
        "missing_values",
        "missing_heatmap"
    }:

        return function(
            df
        )

    column = visualization.get(
        "column"
    )

    if column:

        return function(
            df,
            column
        )

    return function(
        df
    )

def execute_model(
    df,
    target,
    model_name,
    problem_type,
    classification_models=None,
    regression_models=None
):
    if target not in df.columns:

        raise ValueError(
            f"Target column '{target}' "
            f"does not exist."
        )

    classification_registry = (
        classification_models
        if classification_models is not None
        else CLASSIFICATION_MODELS
    )

    regression_registry = (
        regression_models
        if regression_models is not None
        else REGRESSION_MODELS
    )

    if problem_type == "classification":

        registry = (
            classification_registry
        )

    elif problem_type == "regression":

        registry = (
            regression_registry
        )

    else:

        raise ValueError(
            f"Unsupported problem type: "
            f"{problem_type}"
        )

    if model_name not in registry:

        raise ValueError(
            f"Model '{model_name}' "
            f"is not available for "
            f"{problem_type}."
        )

    train_model = registry[
        model_name
    ]

    X = df.drop(
        columns=[target]
    )

    y = df[target]

    non_numeric_columns = (
        X.select_dtypes(
            include=[
                "object",
                "category"
            ]
        ).columns.tolist()
    )

    if non_numeric_columns:

        raise ValueError(
            "Non-numeric columns remain "
            "after preprocessing: "
            f"{non_numeric_columns}. "
            "These columns must be encoded "
            "before model training."
        )

    if problem_type == "classification":

        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=0.20,
                random_state=42,
                stratify=y
            )
        )

    else:

        X_train, X_test, y_train, y_test = (
            train_test_split(
                X,
                y,
                test_size=0.20,
                random_state=42
            )
        )


    model = train_model(
        X_train,
        y_train
    )

    return (
        model,
        X_test,
        y_test
    )


def execute_metrics(
    model,
    X_test,
    y_test,
    problem_type,
    metrics,
    classification_metrics=None,
    regression_metrics=None
):

    if problem_type == "classification":

        registry = (
            classification_metrics
            if classification_metrics is not None
            else CLASSIFICATION_METRICS
        )

    elif problem_type == "regression":

        registry = (
            regression_metrics
            if regression_metrics is not None
            else REGRESSION_METRICS
        )

    else:

        raise ValueError(
            f"Unsupported problem type: "
            f"{problem_type}"
        )

    if not metrics:

        metrics = list(registry.keys())

    if isinstance(metrics, str):

        metrics = [metrics]

    y_pred = model.predict(X_test)

    results = {}

    for metric_name in metrics:

        if metric_name not in registry:

            print(
                f"[Metrics] Skipping unsupported "
                f"metric: {metric_name}"
            )

            continue

        metric_function = registry[
            metric_name
        ]

        if not callable(metric_function):

            raise TypeError(
                f"Metric '{metric_name}' is not callable. "
                f"Found: {type(metric_function)}"
            )

        value = metric_function(
            y_test,
            y_pred
        )

        results[
            metric_name
        ] = value

        print(
            f"[Metrics] "
            f"{metric_name}: "
            f"{value}"
        )

    return results


def execute_preprocessing_split(train_df, test_df, plan, ml_plan, target):
    """
    Fit all stateful preprocessing and cleaning steps strictly on train_df
    and transform both train_df and test_df using those fitted parameters.
    Outlier removal is applied only to train_df.
    """
    train_res = train_df.copy()
    test_res = test_df.copy()

    # 1. zero_as_missing (fit median on train, apply to both)
    zero_cols = [
        c for c in zero_column_names(ml_plan)
        if c in train_res.columns
        and c != target
        and pd.api.types.is_numeric_dtype(train_res[c])
    ]
    for col in zero_cols:
        train_res[col] = train_res[col].replace(0, np.nan)
        med = train_res[col].median()
        train_res[col] = train_res[col].fillna(med)

        test_res[col] = test_res[col].replace(0, np.nan)
        test_res[col] = test_res[col].fillna(med)

    cleaning_plan = plan.get("data_cleaning", {})

    # 2. duplicates (drop duplicates on train_res)
    if cleaning_plan.get("duplicates", {}).get("required", False):
        before = len(train_res)
        train_res = train_res.drop_duplicates()
        after = len(train_res)
        print(f"[Cleaning] Removed {before - after} duplicate rows from train set.")

    # 3. missing values (fit mean/median/mode on train, apply to both)
    missing_plan = cleaning_plan.get("missing_values", {})
    if missing_plan.get("required", False):
        for action in missing_plan.get("actions", []):
            op = action.get("operation")
            cols = action.get("columns", [])
            if isinstance(cols, str):
                cols = [cols]
            for col in cols:
                if col not in train_res.columns or col not in test_res.columns:
                    continue
                if op in ("mean_imputation", "fill_numeric_mean"):
                    if pd.api.types.is_numeric_dtype(train_res[col]):
                        val = train_res[col].mean()
                        train_res[col] = train_res[col].fillna(val)
                        test_res[col] = test_res[col].fillna(val)
                elif op in ("median_imputation", "fill_numeric_median"):
                    if pd.api.types.is_numeric_dtype(train_res[col]):
                        val = train_res[col].median()
                        train_res[col] = train_res[col].fillna(val)
                        test_res[col] = test_res[col].fillna(val)
                elif op in ("mode_imputation", "fill_categorical_mode"):
                    if not train_res[col].mode().empty:
                        val = train_res[col].mode()[0]
                        train_res[col] = train_res[col].fillna(val)
                        test_res[col] = test_res[col].fillna(val)

    # 4. outlier handling (apply ONLY to train_res)
    outlier_plan = cleaning_plan.get("outlier_handling", {})
    if outlier_plan.get("required", False):
        for action in outlier_plan.get("actions", []):
            op = action.get("operation")
            cols = action.get("columns", [])
            if isinstance(cols, str):
                cols = [cols]
            if op == "remove_outliers_iqr":
                for col in cols:
                    if col not in train_res.columns:
                        continue
                    if train_res[col].nunique() <= 2:
                        continue
                    q1 = train_res[col].quantile(0.25)
                    q3 = train_res[col].quantile(0.75)
                    iqr = q3 - q1
                    lower = q1 - 1.5 * iqr
                    upper = q3 + 1.5 * iqr
                    train_res = train_res[
                        (train_res[col] >= lower) &
                        (train_res[col] <= upper)
                    ]

    # 5. feature removal
    removal_plan = plan.get("feature_removal", [])
    cols_to_remove = []
    for item in removal_plan:
        if isinstance(item, str):
            cols_to_remove.append(item)
        elif isinstance(item, dict):
            cols_to_remove.extend(item.get("columns", []))
    cols_to_remove = list(dict.fromkeys(cols_to_remove))
    existing_remove = [c for c in cols_to_remove if c in train_res.columns]
    if existing_remove:
        train_res = train_res.drop(columns=existing_remove)
        test_res = test_res.drop(columns=[c for c in existing_remove if c in test_res.columns])

    # 6. feature engineering (fit on train, transform test)
    feature_plan = plan.get("feature_engineering", [])
    for action in feature_plan:
        op = action.get("operation")
        cols = action.get("columns", [])
        if isinstance(cols, str):
            cols = [cols]
        valid_cols = [c for c in cols if c in train_res.columns]
        if not valid_cols:
            continue

        if op == "standard_scaling":
            scaler = StandardScaler()
            train_res[valid_cols] = scaler.fit_transform(train_res[valid_cols])
            if all(c in test_res.columns for c in valid_cols):
                test_res[valid_cols] = scaler.transform(test_res[valid_cols])
        elif op == "minmax_scaling":
            scaler = MinMaxScaler()
            train_res[valid_cols] = scaler.fit_transform(train_res[valid_cols])
            if all(c in test_res.columns for c in valid_cols):
                test_res[valid_cols] = scaler.transform(test_res[valid_cols])
        elif op == "robust_scaling":
            scaler = RobustScaler()
            train_res[valid_cols] = scaler.fit_transform(train_res[valid_cols])
            if all(c in test_res.columns for c in valid_cols):
                test_res[valid_cols] = scaler.transform(test_res[valid_cols])
        elif op == "maxabs_scaling":
            scaler = MaxAbsScaler()
            train_res[valid_cols] = scaler.fit_transform(train_res[valid_cols])
            if all(c in test_res.columns for c in valid_cols):
                test_res[valid_cols] = scaler.transform(test_res[valid_cols])
        elif op == "ordinal_encoding":
            encoder = OrdinalEncoder(categories="auto", handle_unknown="use_encoded_value", unknown_value=-1)
            train_res[valid_cols] = encoder.fit_transform(train_res[valid_cols].astype(str))
            if all(c in test_res.columns for c in valid_cols):
                test_res[valid_cols] = encoder.transform(test_res[valid_cols].astype(str))
        elif op in ("label_encode", "label_encoding"):
            for col in valid_cols:
                le = LabelEncoder()
                train_res[col] = le.fit_transform(train_res[col].astype(str))
                if col in test_res.columns:
                    test_vals = test_res[col].astype(str)
                    known_classes = set(le.classes_)
                    test_vals = test_vals.map(lambda s: s if s in known_classes else le.classes_[0])
                    test_res[col] = le.transform(test_vals)
        elif op == "one_hot_encoding":
            train_res = pd.get_dummies(train_res, columns=valid_cols, drop_first=False)
            test_res = pd.get_dummies(test_res, columns=[c for c in valid_cols if c in test_res.columns], drop_first=False)
            test_res = test_res.reindex(columns=train_res.columns, fill_value=0)
        elif op == "frequency_encoding":
            for col in valid_cols:
                freqs = train_res[col].value_counts(normalize=True)
                train_res[f"{col}_frequency"] = train_res[col].map(freqs).fillna(0)
                if col in test_res.columns:
                    test_res[f"{col}_frequency"] = test_res[col].map(freqs).fillna(0)
        elif op == "log_transformation":
            for col in valid_cols:
                if pd.api.types.is_numeric_dtype(train_res[col]):
                    train_res[col] = np.log1p(train_res[col].clip(lower=0))
                    if col in test_res.columns:
                        test_res[col] = np.log1p(test_res[col].clip(lower=0))
        elif op == "sqrt_transformation":
            for col in valid_cols:
                if pd.api.types.is_numeric_dtype(train_res[col]):
                    train_res[col] = np.sqrt(train_res[col].clip(lower=0))
                    if col in test_res.columns:
                        test_res[col] = np.sqrt(test_res[col].clip(lower=0))
        elif op == "yeo_johnson":
            transformer = PowerTransformer(method="yeo-johnson", standardize=True)
            train_res[valid_cols] = transformer.fit_transform(train_res[valid_cols])
            if all(c in test_res.columns for c in valid_cols):
                test_res[valid_cols] = transformer.transform(test_res[valid_cols])
        elif op == "quantile_transformation":
            transformer = QuantileTransformer(output_distribution="normal", random_state=42)
            train_res[valid_cols] = transformer.fit_transform(train_res[valid_cols])
            if all(c in test_res.columns for c in valid_cols):
                test_res[valid_cols] = transformer.transform(test_res[valid_cols])
        elif op == "equal_width_binning":
            discretizer = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="uniform", subsample=None)
            train_res[valid_cols] = discretizer.fit_transform(train_res[valid_cols])
            if all(c in test_res.columns for c in valid_cols):
                test_res[valid_cols] = discretizer.transform(test_res[valid_cols])
        elif op == "quantile_binning":
            discretizer = KBinsDiscretizer(n_bins=5, encode="ordinal", strategy="quantile", subsample=None)
            train_res[valid_cols] = discretizer.fit_transform(train_res[valid_cols])
            if all(c in test_res.columns for c in valid_cols):
                test_res[valid_cols] = discretizer.transform(test_res[valid_cols])
        elif op == "date_features":
            for col in valid_cols:
                if col in train_res.columns:
                    train_res = extract_date_features(train_res, col)
                if col in test_res.columns:
                    test_res = extract_date_features(test_res, col)
        elif op == "text_length_features":
            for col in valid_cols:
                if col in train_res.columns:
                    train_res = text_length_features(train_res, col)
                if col in test_res.columns:
                    test_res = text_length_features(test_res, col)

    return train_res, test_res, zero_cols


def execute_model_pre_split(
    train_df,
    test_df,
    target,
    model_name,
    problem_type,
    classification_models=None,
    regression_models=None
):
    if target not in train_df.columns or target not in test_df.columns:
        raise ValueError(f"Target column '{target}' not found in train or test set.")

    classification_registry = classification_models if classification_models is not None else CLASSIFICATION_MODELS
    regression_registry = regression_models if regression_models is not None else REGRESSION_MODELS

    registry = classification_registry if problem_type == "classification" else regression_registry
    if model_name not in registry:
        raise ValueError(f"Model '{model_name}' is not available for {problem_type}.")

    train_model = registry[model_name]

    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]
    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    non_numeric = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    if non_numeric:
        raise ValueError(f"Non-numeric columns remain after preprocessing: {non_numeric}")

    model = train_model(X_train, y_train)
    return model, X_test, y_test