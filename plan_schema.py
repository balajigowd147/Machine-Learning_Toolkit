from typing import Dict, Any, Optional
from machine_learning_toolkit.data_cleaning.registry import DATA_CLEANING_REGISTRY
from machine_learning_toolkit.feature_engineering.registry import FEATURE_ENGINEERING_REGISTRY
from machine_learning_toolkit.models.registry import CLASSIFICATION_MODELS, REGRESSION_MODELS
from machine_learning_toolkit.model_validation.registry import CLASSIFICATION_METRICS, REGRESSION_METRICS

VALID_CLEANING_OPS = set(DATA_CLEANING_REGISTRY.keys())
VALID_FE_OPS = set(FEATURE_ENGINEERING_REGISTRY.keys())
VALID_MODELS = set(list(CLASSIFICATION_MODELS.keys()) + list(REGRESSION_MODELS.keys()))
VALID_METRICS = set(list(CLASSIFICATION_METRICS.keys()) + list(REGRESSION_METRICS.keys()))


def validate_ml_plan(plan: Dict[str, Any], df: Optional[Any] = None) -> Dict[str, Any]:
    """
    Strictly validate MLPlan:
    - Hallucinated operation names (data cleaning or feature engineering)
    - Unknown model names
    - Unknown metric names
    - Target column included in zero_as_missing, data_cleaning, feature_engineering, or feature_removal
    - Referenced columns missing from df.columns (if df is provided)
    Raises ValueError on any violation.
    """
    if not isinstance(plan, dict):
        raise ValueError("MLPlan must be a dictionary.")

    problem = plan.get("problem", {})
    target = problem.get("target")

    # 1. Validate models
    models = plan.get("models", [])
    for m in models:
        model_name = m.get("name") if isinstance(m, dict) else m
        if model_name not in VALID_MODELS:
            raise ValueError(f"Unknown or hallucinated model: '{model_name}'")

    # 2. Validate metrics
    metrics = plan.get("metrics", [])
    for met in metrics:
        if met not in VALID_METRICS:
            raise ValueError(f"Unknown or hallucinated metric: '{met}'")

    # 3. Validate cleaning operations
    data_cleaning = plan.get("data_cleaning", {})
    for cat in ("missing_values", "outlier_handling"):
        section = data_cleaning.get(cat, {})
        for action in section.get("actions", []):
            op = action.get("operation")
            if op not in VALID_CLEANING_OPS:
                raise ValueError(f"Unknown cleaning operation: '{op}'")

    # 4. Validate feature engineering operations
    for action in plan.get("feature_engineering", []):
        op = action.get("operation")
        if op not in VALID_FE_OPS:
            raise ValueError(f"Unknown feature engineering operation: '{op}'")

    # 5. Validate target not included in zero_as_missing, data_cleaning, feature_engineering, or feature_removal
    if target:
        # zero_as_missing
        for item in plan.get("zero_as_missing", []):
            col = item if isinstance(item, str) else item.get("column")
            if col == target:
                raise ValueError(f"Target column '{target}' cannot be included in zero_as_missing.")

        # data_cleaning
        for cat in ("missing_values", "outlier_handling"):
            for action in data_cleaning.get(cat, {}).get("actions", []):
                cols = action.get("columns", []) or ([action.get("column")] if action.get("column") else [])
                for c in cols:
                    if c == target:
                        raise ValueError(f"Target column '{target}' cannot be preprocessed in data cleaning ({cat}).")

        # feature_engineering
        for action in plan.get("feature_engineering", []):
            cols = action.get("columns", []) or ([action.get("column")] if action.get("column") else [])
            for c in cols:
                if c == target:
                    raise ValueError(f"Target column '{target}' cannot be preprocessed in feature engineering.")

        # feature_removal
        for item in plan.get("feature_removal", []):
            cols = [item] if isinstance(item, str) else item.get("columns", [])
            for c in cols:
                if c == target:
                    raise ValueError(f"Target column '{target}' cannot be removed in feature_removal.")

    # 6. Validate column existence if df is provided
    if df is not None:
        df_cols = set(df.columns)
        if target and target not in df_cols:
            raise ValueError(f"Target column '{target}' does not exist in dataset.")

        all_referenced_cols = []
        for item in plan.get("zero_as_missing", []):
            col = item if isinstance(item, str) else item.get("column")
            if col:
                all_referenced_cols.append(col)

        for cat in ("missing_values", "outlier_handling"):
            for action in data_cleaning.get(cat, {}).get("actions", []):
                cols = action.get("columns", []) or ([action.get("column")] if action.get("column") else [])
                all_referenced_cols.extend(cols)

        for action in plan.get("feature_engineering", []):
            cols = action.get("columns", []) or ([action.get("column")] if action.get("column") else [])
            all_referenced_cols.extend(cols)

        for item in plan.get("feature_removal", []):
            cols = [item] if isinstance(item, str) else item.get("columns", [])
            all_referenced_cols.extend(cols)

        for c in all_referenced_cols:
            if c not in df_cols:
                raise ValueError(f"Referenced column '{c}' does not exist in dataset columns.")

    return plan
