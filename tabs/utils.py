import numpy as np
import pandas as pd


LOWER_IS_BETTER = ("ERROR", "MSE", "RMSE", "MAE", "LOSS")


def lower_is_better(metric_name):
    return any(word in str(metric_name).upper() for word in LOWER_IS_BETTER)


def _is_number(value):
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool)


def zero_column_names(ml_plan):
    """Return zero_as_missing column names, whether the AI gave
    plain strings or objects like {"column": "...", "reason": "..."}."""

    names = []

    for item in (ml_plan or {}).get("zero_as_missing", []) or []:

        if isinstance(item, str):
            name = item

        elif isinstance(item, dict):
            name = item.get("column")

        else:
            name = None

        if name and name not in names:
            names.append(name)

    return names

def before_after_table(training_results):
    rows = []

    for name, res in (training_results or {}).items():

        before = res.get("baseline_metrics")
        after = res.get("metrics")

        if not before or not after:
            continue

        for metric, after_value in after.items():

            before_value = before.get(metric)

            if not _is_number(after_value) or not _is_number(before_value):
                continue

            change = round(float(after_value) - float(before_value), 4)

            if change == 0:
                verdict = "➖ same"
            elif (change < 0) == lower_is_better(metric):
                verdict = "✅ improved"
            else:
                verdict = "⚠️ worse"

            rows.append(
                {
                    "Model": name,
                    "Metric": str(metric).upper(),
                    "Before": round(float(before_value), 4),
                    "After": round(float(after_value), 4),
                    "Change": change,
                    "Result": verdict,
                }
            )

    return pd.DataFrame(rows) if rows else None


def _names(columns, limit=10):
    columns = [str(c) for c in columns]

    if len(columns) <= limit:
        return ", ".join(columns)

    return ", ".join(columns[:limit]) + f" … (+{len(columns) - limit} more)"


def _action_lines(actions):
    lines = []

    for action in actions or []:

        columns = action.get("columns", []) or []

        if not columns:
            continue

        line = f"  - `{action.get('operation')}` on {_names(columns)}"

        if action.get("reason"):
            line += f" — {action.get('reason')}"

        lines.append(line)

    return lines


def build_preprocessing_report(df, clean_df, processed_df, ml_plan, target, zero_columns):
    """Markdown description of what preprocessing was planned
    and what actually changed in the data."""

    plan = ml_plan or {}
    cleaning = plan.get("data_cleaning", {}) or {}

    lines = []

    missing_before = int(df.isnull().sum().sum())
    duplicates_before = int(df.duplicated().sum())

    lines.append("**Starting point (raw data)**")
    lines.append(
        f"- {df.shape[0]:,} rows × {df.shape[1]:,} columns, "
        f"{missing_before:,} missing values, "
        f"{duplicates_before:,} duplicate rows"
    )

    lines.append("")
    lines.append("**Steps planned by the AI and applied**")

    step = 1

    # 1. impossible zeros
    if zero_columns:
        details = ", ".join(
            f"{c} ({int((df[c] == 0).sum()):,} zeros)" for c in zero_columns
        )
        lines.append(
            f"{step}. **Impossible zeros → missing → median.** "
            f"Zero is not a valid measurement in: {details}. "
            "These were replaced with the column median."
        )
        step += 1

    # 2. duplicates
    if cleaning.get("duplicates", {}).get("required", False):
        lines.append(
            f"{step}. **Duplicate removal.** The AI recommended removing "
            f"duplicates (raw data has {duplicates_before:,})."
        )
    else:
        lines.append(f"{step}. **Duplicate removal:** not recommended by the AI.")
    step += 1

    # 3. missing values
    missing_actions = _action_lines(
        cleaning.get("missing_values", {}).get("actions", [])
    )

    if cleaning.get("missing_values", {}).get("required", False) and missing_actions:
        lines.append(f"{step}. **Missing values:**")
        lines.extend(missing_actions)
    else:
        lines.append(f"{step}. **Missing values:** no treatment recommended.")
    step += 1

    # 4. outliers
    outlier_actions = _action_lines(
        cleaning.get("outlier_handling", {}).get("actions", [])
    )

    if cleaning.get("outlier_handling", {}).get("required", False) and outlier_actions:
        lines.append(f"{step}. **Outliers:**")
        lines.extend(outlier_actions)
    else:
        lines.append(f"{step}. **Outliers:** no treatment recommended.")
    step += 1

    # 5. feature engineering (encoding, scaling, transforms)
    fe_lines = _action_lines(plan.get("feature_engineering", []))

    if fe_lines:
        lines.append(f"{step}. **Feature engineering (encoding / scaling / transforms):**")
        lines.extend(fe_lines)
    else:
        lines.append(f"{step}. **Feature engineering:** none recommended.")
    step += 1

    # 6. feature removal
    removal_lines = []

    for item in plan.get("feature_removal", []) or []:

        if isinstance(item, str):
            removal_lines.append(f"  - {item}")

        elif isinstance(item, dict) and item.get("columns"):
            line = f"  - {_names(item['columns'])}"

            if item.get("reason"):
                line += f" — {item['reason']}"

            removal_lines.append(line)

    if removal_lines:
        lines.append(f"{step}. **Feature removal:**")
        lines.extend(removal_lines)
    else:
        lines.append(f"{step}. **Feature removal:** none recommended.")

    # Measured effect
    removed_columns = [c for c in df.columns if c not in processed_df.columns]
    added_columns = [c for c in processed_df.columns if c not in df.columns]

    non_numeric = (
        processed_df.select_dtypes(include=["object", "category"]).columns.tolist()
    )

    lines.append("")
    lines.append("**What actually changed in the data**")
    lines.append(
        f"- Rows: {df.shape[0]:,} → {processed_df.shape[0]:,} "
        f"({df.shape[0] - processed_df.shape[0]:,} removed)"
    )
    lines.append(
        f"- Columns: {df.shape[1]:,} → {processed_df.shape[1]:,}"
    )
    lines.append(
        f"- Missing values: {missing_before:,} → "
        f"{int(processed_df.isnull().sum().sum()):,}"
    )

    if removed_columns:
        lines.append(f"- Columns removed or replaced: {_names(removed_columns)}")

    if added_columns:
        lines.append(f"- New columns created: {_names(added_columns)}")

    lines.append(
        "- Non-numeric columns left: "
        + (_names(non_numeric) if non_numeric else "none (all numeric)")
    )

    return "\n".join(lines)


def _as_list(value):
    if not value:
        return []

    if isinstance(value, str):
        return [value]

    return list(value)


def _clean_actions(actions, target):
    """Remove the target column from actions; drop actions left empty."""

    cleaned = []

    for action in actions or []:

        if not isinstance(action, dict):
            cleaned.append(action)
            continue

        columns = _as_list(action.get("columns") or action.get("column"))
        columns = [c for c in columns if c != target]

        if not columns:
            continue

        new_action = {k: v for k, v in action.items() if k != "column"}
        new_action["columns"] = columns
        cleaned.append(new_action)

    return cleaned


def sanitize_plan(plan):
    """Fix common LLM mistakes before the plan is executed:
    - 'zero_as_missing' listed as a feature-engineering operation
    - operations that have no columns
    - the target column being encoded, scaled, imputed, cleaned or removed
    """

    if not plan:
        return plan

    clean = dict(plan)
    target = (clean.get("problem") or {}).get("target")

    zero_names = [c for c in zero_column_names(clean) if c != target]

    # ---- feature engineering ----
    kept = []

    for action in clean.get("feature_engineering", []) or []:

        if not isinstance(action, dict):
            kept.append(action)
            continue

        operation = str(action.get("operation", "")).strip().lower()

        if operation == "zero_as_missing":
            for column in _as_list(action.get("columns") or action.get("column")):
                if column != target and column not in zero_names:
                    zero_names.append(column)
            continue

        kept.extend(_clean_actions([action], target))

    clean["feature_engineering"] = kept
    clean["zero_as_missing"] = zero_names

    # ---- data cleaning (missing values / outliers) ----
    cleaning = dict(clean.get("data_cleaning") or {})

    for key in ("missing_values", "outlier_handling"):

        section = dict(cleaning.get(key) or {})
        section["actions"] = _clean_actions(section.get("actions", []), target)

        if not section["actions"]:
            section["required"] = False

        cleaning[key] = section

    clean["data_cleaning"] = cleaning

    # ---- feature removal ----
    removal = []

    for item in clean.get("feature_removal", []) or []:

        if isinstance(item, str):
            if item != target:
                removal.append(item)

        elif isinstance(item, dict):
            columns = [c for c in _as_list(item.get("columns")) if c != target]

            if columns:
                removal.append({**item, "columns": columns})

    clean["feature_removal"] = removal

    return clean