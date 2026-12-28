import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    FunctionTransformer,
    KBinsDiscretizer,
    MaxAbsScaler,
    MinMaxScaler,
    OneHotEncoder,
    OrdinalEncoder,
    PowerTransformer,
    QuantileTransformer,
    RobustScaler,
    StandardScaler,
)

from machine_learning_toolkit.feature_engineering.date_features import extract_date_features
from machine_learning_toolkit.feature_engineering.text_features import text_length_features
from machine_learning_toolkit.model_validation.registry import (
    CLASSIFICATION_METRICS,
    REGRESSION_METRICS,
)
from machine_learning_toolkit.models.registry import CLASSIFICATION_MODELS, REGRESSION_MODELS
from machine_learning_toolkit.visualization.registry import PLOT_REGISTRY
from tabs.utils import zero_column_names


class _IQROutlierFilter(BaseEstimator, TransformerMixin):
    """Learn IQR bounds from training data and filter rows on transform."""

    def __init__(self, column):
        self.column = column

    def fit(self, X, y=None):
        values = X[self.column]
        if values.nunique() <= 2:
            self.lower_bound_ = None
            self.upper_bound_ = None
        else:
            q1 = values.quantile(0.25)
            q3 = values.quantile(0.75)
            iqr = q3 - q1
            self.lower_bound_ = q1 - 1.5 * iqr
            self.upper_bound_ = q3 + 1.5 * iqr
        return self

    def transform(self, X):
        if self.lower_bound_ is None:
            return X.copy()
        values = X[self.column]
        return X.loc[
            (values >= self.lower_bound_) & (values <= self.upper_bound_)
        ].copy()


class _FrequencyEncoder(BaseEstimator, TransformerMixin):
    """Map one column to proportions learned from the training split."""

    def __init__(self, column):
        self.column = column

    def fit(self, X, y=None):
        self.frequencies_ = X[self.column].value_counts(normalize=True)
        return self

    def transform(self, X):
        result = X.copy()
        result[f"{self.column}_frequency"] = (
            result[self.column].map(self.frequencies_).fillna(0)
        )
        return result


class _UnknownToFirstLabelEncoder(BaseEstimator, TransformerMixin):
    """Encode labels and map unseen values to the first training class."""

    def fit(self, X, y=None):
        self.encoder_ = OrdinalEncoder(categories="auto")
        self.encoder_.fit(X.astype(str))
        self.classes_ = self.encoder_.categories_[0]
        return self

    def transform(self, X):
        values = X.astype(str).copy()
        known_classes = set(self.classes_)
        values.iloc[:, 0] = values.iloc[:, 0].where(
            values.iloc[:, 0].isin(known_classes), self.classes_[0]
        )
        return self.encoder_.transform(values).astype(int)


def execute_visualization(df, visualization, plot_registry=None):
    """Execute one AI-recommended visualization."""
    registry = plot_registry if plot_registry is not None else PLOT_REGISTRY
    viz_type = visualization.get("type")

    if viz_type not in registry:
        raise ValueError(f"Visualization '{viz_type}' not found.")

    function = registry[viz_type]

    if viz_type in {"scatter_plot", "regression_plot", "hexbin"}:
        return function(df, visualization["x_column"], visualization["y_column"])

    if viz_type in {"category_boxplot", "category_violin", "category_bar", "strip_plot"}:
        category_column = visualization.get("category_column", visualization.get("x_column"))
        value_column = visualization.get("value_column", visualization.get("y_column"))
        return function(df, category_column, value_column)

    if viz_type == "pairplot":
        columns = visualization.get("columns")
        return function(df, columns) if columns else function(df)

    if viz_type in {"correlation_heatmap", "missing_values", "missing_heatmap"}:
        return function(df)

    column = visualization.get("column")
    return function(df, column) if column else function(df)


def execute_metrics(
    model,
    X_test,
    y_test,
    problem_type,
    metrics,
    classification_metrics=None,
    regression_metrics=None,
):
    if problem_type == "classification":
        registry = classification_metrics if classification_metrics is not None else CLASSIFICATION_METRICS
    elif problem_type == "regression":
        registry = regression_metrics if regression_metrics is not None else REGRESSION_METRICS
    else:
        raise ValueError(f"Unsupported problem type: {problem_type}")

    if not metrics:
        metrics = list(registry.keys())
    if isinstance(metrics, str):
        metrics = [metrics]

    y_pred = model.predict(X_test)
    results = {}

    for metric_name in metrics:
        if metric_name not in registry:
            print(f"[Metrics] Skipping unsupported metric: {metric_name}")
            continue

        metric_function = registry[metric_name]
        if not callable(metric_function):
            raise TypeError(
                f"Metric '{metric_name}' is not callable. Found: {type(metric_function)}"
            )

        value = metric_function(y_test, y_pred)
        results[metric_name] = value
        print(f"[Metrics] {metric_name}: {value}")

    return results


def execute_preprocessing_split(train_df, test_df, plan, ml_plan, target):
    """Fit preprocessing on the training split and apply it to both splits."""
    train_res = train_df.copy()
    test_res = test_df.copy()

    zero_cols = [
        column
        for column in zero_column_names(ml_plan)
        if column in train_res.columns
        and column != target
        and pd.api.types.is_numeric_dtype(train_res[column])
    ]
    for column in zero_cols:
        train_res[column] = train_res[column].replace(0, np.nan)
        test_res[column] = test_res[column].replace(0, np.nan)
        if not train_res[column].isna().all():
            imputer = SimpleImputer(strategy="median")
            imputer.fit(train_res[[column]])
            train_res[column] = imputer.transform(train_res[[column]]).ravel()
            test_res[column] = imputer.transform(test_res[[column]]).ravel()

    cleaning_plan = plan.get("data_cleaning", {})

    if cleaning_plan.get("duplicates", {}).get("required", False):
        before = len(train_res)
        train_res = train_res.drop_duplicates()
        print(f"[Cleaning] Removed {before - len(train_res)} duplicate rows from train set.")

    missing_plan = cleaning_plan.get("missing_values", {})
    if missing_plan.get("required", False):
        for action in missing_plan.get("actions", []):
            operation = action.get("operation")
            columns = action.get("columns", [])
            if isinstance(columns, str):
                columns = [columns]

            strategy_by_operation = {
                "mean_imputation": "mean",
                "fill_numeric_mean": "mean",
                "median_imputation": "median",
                "fill_numeric_median": "median",
                "mode_imputation": "most_frequent",
                "fill_categorical_mode": "most_frequent",
            }
            strategy = strategy_by_operation.get(operation)
            if strategy is None:
                continue

            for column in columns:
                if column not in train_res.columns or column not in test_res.columns:
                    continue
                if strategy in {"mean", "median"} and not pd.api.types.is_numeric_dtype(
                    train_res[column]
                ):
                    continue
                if strategy == "most_frequent" and train_res[column].mode().empty:
                    continue
                if train_res[column].isna().all():
                    continue

                imputer = SimpleImputer(strategy=strategy)
                imputer.fit(train_res[[column]])
                train_res[column] = imputer.transform(train_res[[column]]).ravel()
                test_res[column] = imputer.transform(test_res[[column]]).ravel()

    outlier_plan = cleaning_plan.get("outlier_handling", {})
    if outlier_plan.get("required", False):
        for action in outlier_plan.get("actions", []):
            if action.get("operation") != "remove_outliers_iqr":
                continue
            columns = action.get("columns", [])
            if isinstance(columns, str):
                columns = [columns]
            for column in columns:
                if column not in train_res.columns:
                    continue
                outlier_filter = _IQROutlierFilter(column=column).fit(train_res)
                train_res = outlier_filter.transform(train_res)

    removal_plan = plan.get("feature_removal", [])
    columns_to_remove = []
    for item in removal_plan:
        if isinstance(item, str):
            columns_to_remove.append(item)
        elif isinstance(item, dict):
            columns_to_remove.extend(item.get("columns", []))
    columns_to_remove = list(dict.fromkeys(columns_to_remove))
    existing_remove = [column for column in columns_to_remove if column in train_res.columns]
    if existing_remove:
        train_res = train_res.drop(columns=existing_remove)
        test_res = test_res.drop(
            columns=[column for column in existing_remove if column in test_res.columns]
        )

    feature_plan = plan.get("feature_engineering", [])
    scalers = {
        "standard_scaling": StandardScaler,
        "minmax_scaling": MinMaxScaler,
        "robust_scaling": RobustScaler,
        "maxabs_scaling": MaxAbsScaler,
    }
    fitted_numeric_transformers = {
        "yeo_johnson": lambda: PowerTransformer(method="yeo-johnson", standardize=True),
        "quantile_transformation": lambda: QuantileTransformer(
            output_distribution="normal", random_state=42
        ),
        "equal_width_binning": lambda: KBinsDiscretizer(
            n_bins=5, encode="ordinal", strategy="uniform", subsample=None
        ),
        "quantile_binning": lambda: KBinsDiscretizer(
            n_bins=5, encode="ordinal", strategy="quantile", subsample=None
        ),
    }

    for action in feature_plan:
        operation = action.get("operation")
        columns = action.get("columns", [])
        if isinstance(columns, str):
            columns = [columns]
        valid_columns = [column for column in columns if column in train_res.columns]
        if not valid_columns:
            continue

        if operation in scalers or operation in fitted_numeric_transformers:
            transformer = (
                scalers[operation]()
                if operation in scalers
                else fitted_numeric_transformers[operation]()
            )
            transformer.fit(train_res[valid_columns])
            train_res[valid_columns] = transformer.transform(train_res[valid_columns])
            if all(column in test_res.columns for column in valid_columns):
                test_res[valid_columns] = transformer.transform(test_res[valid_columns])

        elif operation == "ordinal_encoding":
            transformer = OrdinalEncoder(
                categories="auto", handle_unknown="use_encoded_value", unknown_value=-1
            )
            transformer.fit(train_res[valid_columns].astype(str))
            train_res[valid_columns] = transformer.transform(train_res[valid_columns].astype(str))
            if all(column in test_res.columns for column in valid_columns):
                test_res[valid_columns] = transformer.transform(test_res[valid_columns].astype(str))

        elif operation in {"label_encode", "label_encoding"}:
            for column in valid_columns:
                transformer = _UnknownToFirstLabelEncoder().fit(train_res[[column]])
                train_res[column] = transformer.transform(train_res[[column]]).ravel()
                if column in test_res.columns:
                    test_res[column] = transformer.transform(test_res[[column]]).ravel()

        elif operation == "one_hot_encoding":
            encoded_train_frames = []
            encoded_test_frames = []
            for column in valid_columns:
                transformer = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
                train_values = train_res[[column]]
                non_missing_train_values = train_values.dropna()
                if non_missing_train_values.empty:
                    continue
                transformer.fit(non_missing_train_values)
                output_columns = transformer.get_feature_names_out([column])
                encoded_train_frames.append(
                    pd.DataFrame(
                        transformer.transform(train_values).astype(bool),
                        index=train_res.index,
                        columns=output_columns,
                    )
                )
                if column in test_res.columns:
                    encoded_values = transformer.transform(test_res[[column]]).astype(bool)
                    encoded_test_frames.append(
                        pd.DataFrame(encoded_values, index=test_res.index, columns=output_columns)
                    )
                else:
                    encoded_test_frames.append(
                        pd.DataFrame(
                            False,
                            index=test_res.index,
                            columns=output_columns,
                            dtype=bool,
                        )
                    )
            train_res = pd.concat(
                [train_res.drop(columns=valid_columns), *encoded_train_frames], axis=1
            )
            test_res = pd.concat(
                [test_res.drop(columns=[c for c in valid_columns if c in test_res.columns]),
                 *encoded_test_frames],
                axis=1,
            )
            test_res = test_res.reindex(columns=train_res.columns, fill_value=0)

        elif operation == "frequency_encoding":
            for column in valid_columns:
                transformer = _FrequencyEncoder(column=column).fit(train_res)
                train_res = transformer.transform(train_res)
                if column in test_res.columns:
                    test_res = transformer.transform(test_res)

        elif operation in {"log_transformation", "sqrt_transformation"}:
            if operation == "log_transformation":
                transform = lambda values: np.log1p(np.clip(values, 0, None))
            else:
                transform = lambda values: np.sqrt(np.clip(values, 0, None))
            for column in valid_columns:
                if not pd.api.types.is_numeric_dtype(train_res[column]):
                    continue
                transformer = FunctionTransformer(transform, validate=False).fit(
                    train_res[[column]]
                )
                train_res[column] = transformer.transform(train_res[[column]]).to_numpy().ravel()
                if column in test_res.columns:
                    test_res[column] = transformer.transform(test_res[[column]]).to_numpy().ravel()

        elif operation in {"date_features", "text_length_features"}:
            feature_function = (
                extract_date_features if operation == "date_features" else text_length_features
            )
            transformer = FunctionTransformer(
                lambda frame: feature_function(frame, valid_columns), validate=False
            ).fit(train_res)
            train_res = transformer.transform(train_res)
            test_res = transformer.transform(test_res)

    return train_res, test_res, zero_cols


def execute_model_pre_split(
    train_df,
    test_df,
    target,
    model_name,
    problem_type,
    classification_models=None,
    regression_models=None,
):
    if target not in train_df.columns or target not in test_df.columns:
        raise ValueError(f"Target column '{target}' not found in train or test set.")

    classification_registry = (
        classification_models if classification_models is not None else CLASSIFICATION_MODELS
    )
    regression_registry = regression_models if regression_models is not None else REGRESSION_MODELS

    if problem_type == "classification":
        registry = classification_registry
    elif problem_type == "regression":
        registry = regression_registry
    else:
        raise ValueError(f"Unsupported problem type: {problem_type}")

    if model_name not in registry:
        raise ValueError(f"Model '{model_name}' is not available for {problem_type}.")

    X_train = train_df.drop(columns=[target])
    y_train = train_df[target]
    X_test = test_df.drop(columns=[target])
    y_test = test_df[target]

    non_numeric = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    if non_numeric:
        raise ValueError(f"Non-numeric columns remain after preprocessing: {non_numeric}")

    model = registry[model_name](X_train, y_train)
    return model, X_test, y_test
