"""Standalone benchmark for Experiment #2: Reliability, ML Quality & API Cost across 10 tabular datasets."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.datasets import (
    load_breast_cancer,
    load_iris,
    load_wine,
    load_diabetes,
    fetch_california_housing,
    make_classification,
    make_regression
)
from sklearn.model_selection import train_test_split, KFold, StratifiedKFold

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from analyzer import analyze_dataset
from agent import ask_agent, extract_json_from_response, extract_ml_plan
from plan_schema import validate_ml_plan
from tabs.utils import sanitize_plan
from machine_learning_toolkit.executor import (
    execute_preprocessing_split,
    execute_model_pre_split,
    execute_metrics
)
from machine_learning_toolkit.models.registry import CLASSIFICATION_MODELS, REGRESSION_MODELS


def load_10_datasets():
    datasets = []

    # 1. Breast Cancer (Binary Classification)
    bc = load_breast_cancer(as_frame=True)
    df_bc = bc.frame
    df_bc.rename(columns={df_bc.columns[-1]: "target"}, inplace=True)
    df_bc.loc[df_bc.sample(frac=0.1, random_state=42).index, "mean radius"] = np.nan
    df_bc["Category"] = np.random.choice(["TypeA", "TypeB", "TypeC"], size=len(df_bc))
    datasets.append(("Breast Cancer (Binary)", df_bc, "target", "classification"))

    # 2. Iris (Multiclass Classification)
    iris = load_iris(as_frame=True)
    df_iris = iris.frame
    df_iris.rename(columns={df_iris.columns[-1]: "target"}, inplace=True)
    df_iris.loc[df_iris.sample(frac=0.05, random_state=42).index, "sepal length (cm)"] = np.nan
    df_iris["FlowerGroup"] = np.random.choice(["Group1", "Group2"], size=len(df_iris))
    datasets.append(("Iris (Multiclass)", df_iris, "target", "classification"))

    # 3. Wine (Multiclass Classification)
    wine = load_wine(as_frame=True)
    df_wine = wine.frame
    df_wine.rename(columns={df_wine.columns[-1]: "target"}, inplace=True)
    df_wine["Region"] = np.random.choice(["North", "South", "East", "West"], size=len(df_wine))
    datasets.append(("Wine (Multiclass)", df_wine, "target", "classification"))

    # 4. Scikit-Learn Diabetes Progression (Regression)
    dia = load_diabetes(as_frame=True)
    df_dia = dia.frame
    df_dia.rename(columns={df_dia.columns[-1]: "target"}, inplace=True)
    df_dia.loc[df_dia.sample(frac=0.1, random_state=42).index, "age"] = np.nan
    df_dia["RiskGroup"] = np.random.choice(["Low", "Medium", "High"], size=len(df_dia))
    datasets.append(("Scikit-Learn Diabetes Progression (Regression)", df_dia, "target", "regression"))

    # 5. California Housing (Regression - subset for speed)
    try:
        cal = fetch_california_housing(as_frame=True)
        df_cal = cal.frame.sample(n=1000, random_state=42).reset_index(drop=True)
        df_cal.rename(columns={df_cal.columns[-1]: "target"}, inplace=True)
        df_cal["OceanProximity"] = np.random.choice(["NearBay", "Inland", "NearOcean"], size=len(df_cal))
    except Exception:
        X, y = make_regression(n_samples=1000, n_features=8, random_state=42)
        df_cal = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(8)])
        df_cal["target"] = y
        df_cal["OceanProximity"] = np.random.choice(["NearBay", "Inland"], size=len(df_cal))
    datasets.append(("California Housing (Regression)", df_cal, "target", "regression"))

    # 6. Synthetic Binary Classification with Missing & Categorical
    X_syn_b, y_syn_b = make_classification(n_samples=800, n_features=6, n_classes=2, random_state=42)
    df_syn_b = pd.DataFrame(X_syn_b, columns=[f"numeric_{i}" for i in range(6)])
    df_syn_b["target"] = y_syn_b
    df_syn_b.loc[df_syn_b.sample(frac=0.15, random_state=42).index, "numeric_0"] = np.nan
    df_syn_b["Segment"] = np.random.choice(["Alpha", "Beta", "Gamma"], size=len(df_syn_b))
    datasets.append(("Synthetic Binary (Classification)", df_syn_b, "target", "classification"))

    # 7. Synthetic Multiclass Classification
    X_syn_m, y_syn_m = make_classification(n_samples=800, n_features=10, n_informative=6, n_classes=3, random_state=42)
    df_syn_m = pd.DataFrame(X_syn_m, columns=[f"x_{i}" for i in range(10)])
    df_syn_m["target"] = y_syn_m
    df_syn_m["Tier"] = np.random.choice(["Standard", "Premium"], size=len(df_syn_m))
    datasets.append(("Synthetic Multiclass (Classification)", df_syn_m, "target", "classification"))

    # 8. Synthetic Regression with Zeros & Missing
    X_syn_r, y_syn_r = make_regression(n_samples=800, n_features=6, random_state=42)
    df_syn_r = pd.DataFrame(X_syn_r, columns=[f"metric_{i}" for i in range(6)])
    df_syn_r["target"] = y_syn_r
    df_syn_r.loc[df_syn_r.sample(frac=0.1, random_state=42).index, "metric_1"] = 0.0
    df_syn_r["Location"] = np.random.choice(["CityA", "CityB"], size=len(df_syn_r))
    datasets.append(("Synthetic Regression", df_syn_r, "target", "regression"))

    # 9. Titanic-like OpenML simulation / fallback
    try:
        from sklearn.datasets import fetch_openml
        titanic = fetch_openml("titanic", version=1, as_frame=True)
        df_tit = titanic.frame[["pclass", "sex", "age", "fare", "survived"]].dropna(subset=["survived"]).copy()
        df_tit.rename(columns={"survived": "target"}, inplace=True)
        df_tit["target"] = df_tit["target"].astype(int)
        df_tit["age"] = df_tit["age"].fillna(df_tit["age"].median())
    except Exception:
        X, y = make_classification(n_samples=700, n_features=4, random_state=42)
        df_tit = pd.DataFrame(X, columns=["pclass", "age", "fare", "parch"])
        df_tit["target"] = y
        df_tit["sex"] = np.random.choice(["male", "female"], size=len(df_tit))
    datasets.append(("Titanic-style (Classification)", df_tit, "target", "classification"))

    # 10. Financial/Credit Risk Regression
    X_fin, y_fin = make_regression(n_samples=900, n_features=7, noise=0.1, random_state=42)
    df_fin = pd.DataFrame(X_fin, columns=[f"fin_{i}" for i in range(7)])
    df_fin["target"] = y_fin
    df_fin.loc[df_fin.sample(frac=0.12, random_state=42).index, "fin_2"] = np.nan
    df_fin["Sector"] = np.random.choice(["Tech", "Finance", "Healthcare"], size=len(df_fin))
    datasets.append(("Credit Risk / Financial (Regression)", df_fin, "target", "regression"))

    return datasets


def run_automl_benchmarks():
    print("========================================================================")
    print("EXPERIMENT #2: AUTOML PIPELINE RELIABILITY, ML QUALITY & API COST BENCHMARK")
    print("========================================================================")

    datasets = load_10_datasets()
    results = []

    for name, df, target, problem_type in datasets:
        print(f"\n--- Benchmarking Dataset: {name} ({df.shape[0]} rows, {df.shape[1]} cols) ---")
        start_time = time.time()
        api_calls = 0

        json_valid = False
        pipeline_completed = False
        error_message = None
        raw_metrics = {}
        ai_metrics = {}
        best_model_name = None

        try:
            # 1. Analyze dataset
            profile = analyze_dataset(df, target)
            profile["problem_type"] = problem_type

            # 2. Ask Agent (LLM) with retry
            raw_response = None
            for attempt in range(1, 3):
                api_calls += 1
                try:
                    raw_response = ask_agent(profile)
                    if raw_response:
                        break
                except Exception as e:
                    print(f"  [API Retry {attempt}] Error calling LLM: {e}")
                    time.sleep(1)

            if not raw_response:
                raise ValueError("LLM failed to return response after retries.")

            # 3. Extract JSON & validate schema
            plan_dict = extract_json_from_response(raw_response)
            json_valid = True

            plan = extract_ml_plan(plan_dict, df=df)
            plan = sanitize_plan(plan)

            plan["problem"]["type"] = problem_type
            plan["problem"]["target"] = target

            validated_plan = validate_ml_plan(plan, df=df)

            # 4. Train Test Split
            y = df[target]
            if problem_type == "classification" and y.nunique() <= 10 and y.value_counts().min() >= 2:
                train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=y)
            else:
                train_df, test_df = train_test_split(df, test_size=0.20, random_state=42)

            # 5. Execute Preprocessing Split
            processed_train, processed_test, zero_cols = execute_preprocessing_split(
                train_df, test_df, validated_plan, validated_plan, target
            )

            # 6. Model Selection via Cross-Validation on train_df
            models_to_try = validated_plan.get("models", [])
            if not models_to_try:
                models_to_try = ["Random Forest", "Logistic Regression"] if problem_type == "classification" else ["Ridge", "Linear Regression"]

            eval_metrics_list = ["accuracy", "f1_score"] if problem_type == "classification" else ["rmse", "r2"]
            primary_metric = "f1_score" if problem_type == "classification" else "rmse"
            
            best_cv_score = -float("inf") if problem_type == "classification" else float("inf")
            best_model_name = models_to_try[0]
            
            # Use StratifiedKFold for classification if possible
            if problem_type == "classification" and train_df[target].value_counts().min() >= 5:
                cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            else:
                cv = KFold(n_splits=5, shuffle=True, random_state=42)

            for m_name in models_to_try:
                fold_scores = []
                try:
                    for train_idx, val_idx in cv.split(train_df, train_df[target] if problem_type == "classification" else None):
                        fold_train = train_df.iloc[train_idx]
                        fold_val = train_df.iloc[val_idx]
                        
                        try:
                            proc_f_train, proc_f_val, _ = execute_preprocessing_split(
                                fold_train, fold_val, validated_plan, validated_plan, target
                            )
                            mod, m_xval, m_yval = execute_model_pre_split(
                                proc_f_train, proc_f_val, target, m_name, problem_type
                            )
                            metrics_res = execute_metrics(mod, m_xval, m_yval, problem_type, [primary_metric])
                            if metrics_res and primary_metric in metrics_res:
                                fold_scores.append(metrics_res[primary_metric])
                        except Exception:
                            continue
                except Exception:
                    continue
                
                if fold_scores:
                    avg_score = np.mean(fold_scores)
                    if problem_type == "classification":
                        if avg_score > best_cv_score:
                            best_cv_score = avg_score
                            best_model_name = m_name
                    else:
                        if avg_score < best_cv_score:
                            best_cv_score = avg_score
                            best_model_name = m_name

            # 7. Final Evaluation on AI Preprocessed Data
            processed_train, processed_test, _ = execute_preprocessing_split(
                train_df, test_df, validated_plan, validated_plan, target
            )
            
            mod_ai, m_xtest, m_ytest = execute_model_pre_split(
                processed_train, processed_test, target, best_model_name, problem_type
            )
            metrics_res = execute_metrics(mod_ai, m_xtest, m_ytest, problem_type, eval_metrics_list)
            if metrics_res:
                ai_metrics = {k: float(v) for k, v in metrics_res.items()}

            # 8. Fair Baseline Evaluation (using the same best_model_name and imputation)
            num_cols = [c for c in train_df.select_dtypes(include="number").columns if c != target]
            if num_cols:
                baseline_train = train_df[num_cols + [target]].copy()
                baseline_test = test_df[num_cols + [target]].copy()
                for col in num_cols:
                    median_val = train_df[col].median()
                    baseline_train[col] = baseline_train[col].fillna(median_val)
                    baseline_test[col] = baseline_test[col].fillna(median_val)
                
                try:
                    mod_base, b_xtest, b_ytest = execute_model_pre_split(
                        baseline_train, baseline_test, target, best_model_name, problem_type
                    )
                    res_base = execute_metrics(mod_base, b_xtest, b_ytest, problem_type, eval_metrics_list)
                    raw_metrics = {k: float(v) for k, v in res_base.items()}
                except Exception:
                    pass

            if not ai_metrics and not raw_metrics:
                raise ValueError("Failed to obtain metrics for baseline or AI models.")

            pipeline_completed = True

        except Exception as e:
            print(f"  [Pipeline Error on {name}]: {e}")
            error_message = str(e)
            pipeline_completed = False
            raw_metrics = {}
            ai_metrics = {}
            best_model_name = None

        latency = time.time() - start_time

        primary_raw = raw_metrics.get("f1_score" if problem_type == "classification" else "rmse") if raw_metrics else None
        primary_ai = ai_metrics.get("f1_score" if problem_type == "classification" else "rmse") if ai_metrics else None

        results.append({
            "dataset": name,
            "problem_type": problem_type,
            "json_valid": json_valid,
            "pipeline_completed": pipeline_completed,
            "llm_api_calls": api_calls,
            "latency_seconds": round(latency, 2),
            "error": error_message,
            "raw_baseline_metrics": raw_metrics,
            "ai_preprocessed_metrics": ai_metrics,
            "raw_baseline_score": round(float(primary_raw), 4) if primary_raw is not None else None,
            "ai_preprocessed_score": round(float(primary_ai), 4) if primary_ai is not None else None,
            "best_model": best_model_name
        })

    total_datasets = len(results)
    valid_json_count = sum(1 for r in results if r["json_valid"])
    completed_results = [r for r in results if r["pipeline_completed"]]
    completed_count = len(completed_results)
    total_calls = sum(r["llm_api_calls"] for r in results)
    avg_latency = sum(r["latency_seconds"] for r in completed_results) / completed_count if completed_count > 0 else 0.0

    summary = {
        "total_datasets": total_datasets,
        "json_validity_rate": f"{(valid_json_count / total_datasets) * 100:.1f}%",
        "pipeline_completion_rate": f"{(completed_count / total_datasets) * 100:.1f}%",
        "total_llm_api_calls": total_calls,
        "average_latency_seconds": round(avg_latency, 2),
        "results": results
    }

    print("\n------------------------------------------------------------------------")
    print("AUTOML BENCHMARK SUMMARY TABLE (Experiment #2) - UPDATED METRICS")
    print("------------------------------------------------------------------------")
    print(f"Total Datasets Evaluated   : {total_datasets}")
    print(f"JSON & Schema Validity     : {summary['json_validity_rate']}")
    print(f"Pipeline Completion Rate   : {summary['pipeline_completion_rate']}")
    print(f"Total LLM API Calls        : {total_calls} (Avg {total_calls/total_datasets:.1f} per dataset)")
    print(f"Average Pipeline Latency   : {avg_latency:.2f}s")
    print("------------------------------------------------------------------------")
    print(f"{'Dataset':<46} | {'Type':<14} | {'Best Model':<18} | {'Raw Numeric Baseline':<22} | {'AI Metrics':<22}")
    print("-" * 131)
    for r in results:
        raw_str = f"Acc:{r['raw_baseline_metrics'].get('accuracy', r['raw_baseline_metrics'].get('rmse', 0)):.3f}, F1/R2:{r['raw_baseline_metrics'].get('f1_score', r['raw_baseline_metrics'].get('r2', 0)):.3f}"
        ai_str = f"Acc:{r['ai_preprocessed_metrics'].get('accuracy', r['ai_preprocessed_metrics'].get('rmse', 0)):.3f}, F1/R2:{r['ai_preprocessed_metrics'].get('f1_score', r['ai_preprocessed_metrics'].get('r2', 0)):.3f}"
        print(f"{r['dataset']:<46} | {r['problem_type']:<14} | {r['best_model']:<18} | {raw_str:<22} | {ai_str:<22}")
    print("------------------------------------------------------------------------\n")

    output_path = Path("benchmarks/automl_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Saved full updated AutoML results to {output_path}")
    return summary


if __name__ == "__main__":
    run_automl_benchmarks()
