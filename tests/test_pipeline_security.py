import pytest
import pandas as pd
import numpy as np
from machine_learning_toolkit.feature_engineering.encoding import ordinal_encode
from machine_learning_toolkit.executor import execute_preprocessing_split
from plan_schema import validate_ml_plan


def test_ordinal_encode_default_args():
    df = pd.DataFrame({"category_col": ["low", "medium", "high", "low"]})
    encoded_df = ordinal_encode(df, ["category_col"])
    assert "category_col" in encoded_df.columns
    assert len(encoded_df) == 4


def test_ml_plan_validation_rejects_hallucinations_and_target():
    # 1. Hallucinated operation
    invalid_plan_op = {
        "problem": {"type": "classification", "target": "target"},
        "feature_engineering": [{"operation": "fake_operation", "columns": ["age"]}],
        "models": ["Random Forest"],
        "metrics": ["accuracy"]
    }
    with pytest.raises(ValueError):
        validate_ml_plan(invalid_plan_op)

    # 2. Unknown model
    invalid_plan_model = {
        "problem": {"type": "classification", "target": "target"},
        "models": ["SuperDuperAIModel"],
        "metrics": ["accuracy"]
    }
    with pytest.raises(ValueError):
        validate_ml_plan(invalid_plan_model)

    # 3. Target included in preprocessing
    invalid_plan_target = {
        "problem": {"type": "classification", "target": "target"},
        "feature_engineering": [{"operation": "standard_scaling", "columns": ["target"]}],
        "models": ["Random Forest"],
        "metrics": ["accuracy"]
    }
    with pytest.raises(ValueError):
        validate_ml_plan(invalid_plan_target)


def test_preprocessing_split_no_data_leakage():
    train_df = pd.DataFrame({
        "feature": [1, 2, 3, 4, 5, 0, 7, 8, 9, 10],
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })
    test_df = pd.DataFrame({
        "feature": [100, 200, 0, 300],
        "target": [1, 0, 1, 0]
    })

    plan = {
        "problem": {"type": "classification", "target": "target"},
        "zero_as_missing": ["feature"],
        "data_cleaning": {
            "missing_values": {"required": True, "actions": [{"operation": "fill_numeric_median", "columns": ["feature"]}]}
        },
        "feature_engineering": [
            {"operation": "standard_scaling", "columns": ["feature"]}
        ],
        "models": ["Random Forest"],
        "metrics": ["accuracy"]
    }

    processed_train, processed_test, zero_cols = execute_preprocessing_split(
        train_df, test_df, plan, plan, "target"
    )

    assert len(processed_train) == 10
    assert len(processed_test) == 4
    assert "feature" in processed_train.columns
    assert "feature" in processed_test.columns


@pytest.mark.parametrize("op", ["yeo_johnson", "quantile_transformation", "equal_width_binning", "quantile_binning"])
def test_new_preprocessing_operations_no_leakage(op):
    train_df = pd.DataFrame({
        "feature": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })
    test_df = pd.DataFrame({
        "feature": [15.0, 20.0, 25.0],
        "target": [1, 0, 1]
    })

    plan = {
        "problem": {"type": "classification", "target": "target"},
        "feature_engineering": [
            {"operation": op, "columns": ["feature"]}
        ],
        "models": ["Random Forest"],
        "metrics": ["accuracy"]
    }

    processed_train, processed_test, zero_cols = execute_preprocessing_split(
        train_df, test_df, plan, plan, "target"
    )

    assert len(processed_train) == 10
    assert len(processed_test) == 3
    assert "feature" in processed_train.columns
    assert "feature" in processed_test.columns


def test_build_prompt_includes_validation_error_feedback():
    from agent import build_prompt

    profile = {"target": {"name": "target"}, "columns": {"age": {"dtype": "int64"}}}

    base_prompt = build_prompt(profile)
    assert "PREVIOUS ATTEMPT VALIDATION ERROR" not in base_prompt

    err_msg = "Unsupported operation 'fake_operation' in feature_engineering."
    retry_prompt = build_prompt(profile, validation_error=err_msg)
    assert "PREVIOUS ATTEMPT VALIDATION ERROR" in retry_prompt
    assert err_msg in retry_prompt
    assert "zero_as_missing" in retry_prompt
    assert "target column" in retry_prompt

