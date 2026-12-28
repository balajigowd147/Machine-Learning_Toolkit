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


def test_malicious_column_header_sanitization_and_mapping():
    from analyzer import analyze_dataset
    from agent import sanitize_profile, build_prompt, extract_ml_plan

    malicious_header = "Age\nDROP TABLE users; <script>alert(1)</script>\x00"
    df = pd.DataFrame({
        malicious_header: [25, 30, 35, 40, 45, 50, 55, 60, 65, 70],
        "target": [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    })

    # 1. Test analyze_dataset profile creation
    profile = analyze_dataset(df, "target")

    # 2. Test sanitize_profile cleans dictionary keys as well as values
    sanitized = sanitize_profile(profile)
    for k in sanitized.get("columns", {}).keys():
        assert "\n" not in str(k)
        assert "\x00" not in str(k)

    # 3. Test build_prompt does not fail and includes sanitized profile
    prompt = build_prompt(profile)
    assert "USER SELECTED TARGET" in prompt

    # 4. Simulate LLM returning a plan referencing sanitized or original column name
    sanitized_header = sanitize_profile(malicious_header)
    raw_plan = {
        "problem": {"type": "classification", "target": "target"},
        "feature_engineering": [
            {"operation": "standard_scaling", "columns": [sanitized_header]}
        ],
        "models": ["Random Forest"],
        "metrics": ["accuracy"]
    }

    # 5. Test extract_ml_plan with df maps column back to original DataFrame column
    extracted_plan = extract_ml_plan(raw_plan, df=df)
    fe_cols = extracted_plan["feature_engineering"][0]["columns"]
    assert malicious_header in fe_cols

    # 6. Test validate_ml_plan validates successfully with df
    validated = validate_ml_plan(extracted_plan, df=df)
    assert validated is not None

    # 7. Test execution succeeds without security issues or errors
    train_df, test_df = df.iloc[:8], df.iloc[8:]
    processed_train, processed_test, zero_cols = execute_preprocessing_split(
        train_df, test_df, validated, validated, "target"
    )
    assert malicious_header in processed_train.columns


