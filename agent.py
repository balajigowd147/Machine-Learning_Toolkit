import os
import json
from dotenv import load_dotenv
from openai import OpenAI
import re
from plan_schema import validate_ml_plan

load_dotenv()

_client = None


def get_client():
    global _client
    if _client is None:
        _client = OpenAI(
            base_url="https://integrate.api.nvidia.com/v1",
            api_key=os.getenv("NVIDIA_API_KEY")
        )
    return _client


def __getattr__(name):
    if name == "client":
        return get_client()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


MODEL_NAME = "nvidia/nemotron-3.5-lightning-30b-a3b"


def sanitize_profile(profile):
    if isinstance(profile, dict):
        return {sanitize_profile(k): sanitize_profile(v) for k, v in profile.items()}
    elif isinstance(profile, list):
        return [sanitize_profile(item) for item in profile]
    elif isinstance(profile, str):
        cleaned = re.sub(r'[\x00-\x1f\x7f-\x9f]', '', profile)
        cleaned = cleaned.replace('\n', ' ').replace('\r', ' ')
        if len(cleaned) > 500:
            cleaned = cleaned[:500] + "..."
        return cleaned
    else:
        return profile


def build_prompt(profile, validation_error=None):

    sanitized_profile = sanitize_profile(profile)

    profile_text = json.dumps(
        sanitized_profile,
        indent=2,
        default=str
    )

    target_info = profile.get(
        "target",
        {}
    )

    target = target_info.get(
        "name",
        ""
    )

    prompt = f"""
You are the Machine Learning Decision Agent inside an
automated Machine Learning Toolkit.

Python has already analyzed the uploaded dataset.

Your job is to interpret the dataset profile and create a
practical machine-learning plan.

Python calculates the facts.
You make decisions using those facts.

============================================================
USER SELECTED TARGET
============================================================

The target selected by the user is:

{target}

IMPORTANT:

You MUST use exactly this target.

DO NOT change the target.
DO NOT select another column as the target.
DO NOT replace the target with a column you think is better.

============================================================
IMPORTANT DATA RULES
============================================================

1. Use ONLY information present in the dataset profile.

2. NEVER invent column names.

3. Every column name in your response MUST exactly match a
   column in the dataset profile.

4. NEVER treat the target variable as a feature.

5. NEVER preprocess the target variable.

6. NEVER remove the target variable.

7. Missing values, outliers and class imbalance are different
   concepts.

8. A binary target containing 0 and 1 is NOT an outlier.

9. NEVER calculate or remove outliers from the target.

10. Do not automatically remove numerical outliers.

11. Only recommend outlier handling when the dataset profile
    provides meaningful evidence.

12. Do not recommend transformations simply because a feature
    is slightly skewed.

13. Do not invent feature-engineering operations.

14. Identifier columns such as RowNumber, CustomerId, IDs or
    indexes may be removed when they are clearly identifiers
    and do not contain meaningful predictive information.

15. Do not remove a feature only because its correlation with
    the target is low.

16. Do not recommend every possible preprocessing operation.
    Recommend only operations justified by the dataset.

17. The dataset profile may contain "suspicious_zero_columns".
    In some datasets a 0 means "not measured" (for example
    Glucose, BloodPressure, SkinThickness, Insulin or BMI in
    medical data), where 0 is physically impossible.
    Judge using the meaning of the column name. Columns where
    0 is a valid value (counts, Pregnancies, binary flags,
    quantities) must NOT be listed. Put only impossible-zero
    columns in "zero_as_missing". Never include the target.
    "zero_as_missing" is a top-level field. NEVER put
    "zero_as_missing" inside "feature_engineering".
============================================================
AVAILABLE CLASSIFICATION MODELS
============================================================

You may ONLY recommend these classification models:

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting
- HistGradientBoosting
- KNN
- SVM
- Naive Bayes

============================================================
AVAILABLE REGRESSION MODELS
============================================================

You may ONLY recommend these regression models:

- Linear Regression
- Ridge
- Lasso
- ElasticNet
- Decision Tree
- Random Forest
- Extra Trees
- Gradient Boosting
- HistGradientBoosting
- KNN
- SVR

============================================================
AVAILABLE FEATURE ENGINEERING OPERATIONS
============================================================

You may ONLY use these exact operation names:

- label_encoding
- one_hot_encoding
- ordinal_encoding
- frequency_encoding

- standard_scaling
- minmax_scaling
- robust_scaling
- maxabs_scaling

- log_transformation
- sqrt_transformation
- yeo_johnson
- quantile_transformation

- equal_width_binning
- quantile_binning

- date_features
- text_length_features

Do NOT invent operation names.

============================================================
AVAILABLE DATA CLEANING OPERATIONS
============================================================

For missing values, use ONLY:

- fill_numeric_mean
- fill_numeric_median
- fill_categorical_mode

For outliers, use ONLY:

- remove_outliers_iqr

Do NOT invent cleaning operation names.

============================================================
AVAILABLE VISUALIZATIONS
============================================================

You may ONLY recommend these exact visualization types:

- histogram
- kde
- boxplot
- violin
- qq_plot
- ecdf

- scatter_plot
- regression_plot
- hexbin

- countplot
- pie

- category_boxplot
- category_violin
- category_bar
- strip_plot

- grouped_count
- crosstab_heatmap

- correlation_heatmap
- pairplot

- missing_values
- missing_heatmap

- time_series
- before_after_scaling

Every visualization MUST contain the required exact
column name(s).

For a single-column visualization:

{{
    "type": "histogram",
    "column": "Age",
    "reason": "Shows the distribution of Age."
}}

For a scatter plot:

{{
    "type": "scatter_plot",
    "x_column": "Age",
    "y_column": "Balance",
    "reason": "Shows the relationship between Age and Balance."
}}

For categorical vs numerical:

{{
    "type": "category_boxplot",
    "category_column": "Geography",
    "value_column": "Age",
    "reason": "Compares Age distributions across Geography."
}}

============================================================
TASK 1 — PROBLEM UNDERSTANDING
============================================================

Determine:

- classification or regression
- exact target
- target classes when classification

The target MUST be:

{target}

============================================================
TASK 2 — DATA CLEANING
============================================================

Analyze:

- duplicate information
- missing values
- numerical outliers

If no missing values exist:

"required": false
"actions": []

If no outlier treatment is justified:

"required": false
"actions": []

Do NOT remove outliers simply because the analyzer detected
them.

============================================================
TASK 3 — CATEGORICAL FEATURE ENGINEERING
============================================================

Analyze categorical features.

Choose appropriate encoding.

Consider:

- number of categories
- nominal vs binary variables
- model requirements

Do NOT encode the target.

============================================================
TASK 4 — NUMERICAL FEATURE ENGINEERING
============================================================

Consider:

- scale
- skewness
- outliers
- model requirements

Only recommend scaling or transformations when justified.

Do NOT scale identifier columns.

============================================================
TASK 5 — FEATURE REMOVAL
============================================================

Identify columns that are clearly identifiers or otherwise
unsuitable for prediction.

Examples:

- RowNumber
- CustomerId
- database IDs
- pure indexes

Return the exact column names.

============================================================
TASK 6 — MODEL SELECTION
============================================================

Select 2-4 suitable models.

Consider:

- problem type
- dataset size
- categorical features
- numerical features
- scaling requirements
- linear/non-linear relationships
- class imbalance
- interpretability

Use ONLY the supported model names.

============================================================
TASK 7 — VISUALIZATION PLAN
============================================================

Recommend approximately 4-6 useful visualizations.

Prioritize:

- feature distributions
- important numerical relationships
- target relationships
- categorical distributions
- missing values when relevant
- outliers when relevant
- correlation when useful

Do NOT generate unnecessary plots.

Every visualization must contain exact column names.

============================================================
TASK 8 — EVALUATION
============================================================

For classification use appropriate metrics such as:

- accuracy
- precision
- recall
- f1_score

For regression use appropriate metrics such as:

- mae
- mse
- rmse
- r2

Only recommend metrics appropriate for the problem.

============================================================
OUTPUT FORMAT
============================================================

Your response MUST contain exactly TWO sections.

SECTION 1:

A concise natural-language analysis explaining your decisions.

SECTION 2:

A complete JSON ML plan.

Before the JSON write:

JSON_PLAN_START

After the JSON write:

JSON_PLAN_END

The JSON between these markers MUST be complete and valid.

IMPORTANT:

- Use double quotes.
- No comments inside JSON.
- No trailing commas.
- No Markdown code fences.
- No text inside the JSON except the defined fields.
- Keep reasons SHORT.
- DO NOT stop halfway through the JSON.
- CLOSE EVERY  and [ ] before finishing.
- Do not add fields that are not in the schema.
- Do not omit required top-level fields.

============================================================
EXACT JSON SCHEMA
============================================================

{{
    "problem": {{
        "type": "",
        "target": "",
        "classes": [],
        "reason": ""
    }},

    "data_cleaning": {{

        "duplicates": {{
            "required": false
        }},

        "missing_values": {{
            "required": false,
            "actions": []
        }},

        "outlier_handling": {{
            "required": false,
            "actions": []
        }}
    }},

    "feature_engineering": [],

    "feature_removal": [],

    "zero_as_missing": [],

    "visualizations": [],

    "models": [],

    "metrics": []
}}

============================================================
EXACT FIELD FORMATS
============================================================

Missing value action:

{{
    "operation": "fill_numeric_median",
    "columns": ["Age"],
    "reason": "Median imputation is suitable for skewed numerical data."
}}

Outlier action:

{{
    "operation": "remove_outliers_iqr",
    "columns": ["Age"],
    "reason": "Outliers are substantial and treatment is justified."
}}

Feature engineering:

{{
    "operation": "one_hot_encoding",
    "columns": ["Geography"],
    "reason": "Geography is nominal."
}}

Feature removal:

{{
    "columns": ["RowNumber", "CustomerId", "Surname"],
    "reason": "These columns are identifiers or high-cardinality identifiers."
}}

Visualization:

{{
    "type": "histogram",
    "column": "Age",
    "reason": "Shows the Age distribution."
}}

Relationship visualization:

{{
    "type": "scatter_plot",
    "x_column": "Age",
    "y_column": "Balance",
    "reason": "Shows the relationship between Age and Balance."
}}

Models:

[
    "Logistic Regression",
    "Random Forest",
    "Gradient Boosting"
]

Metrics:

[
    "accuracy",
    "precision",
    "recall",
    "f1_score"
]

============================================================
FINAL INSTRUCTION
============================================================

Use the dataset profile below.

First provide a concise natural-language analysis.

Then provide JSON_PLAN_START.

Then provide ONE COMPLETE JSON OBJECT.

Then provide JSON_PLAN_END.

Do not stop before JSON_PLAN_END.

Do NOT think out loud. Do NOT write drafts or explain your
reasoning step by step. Keep SECTION 1 under 200 words and
write the JSON exactly once.
============================================================
DATASET PROFILE
============================================================

{profile_text}
"""

    if validation_error:
        prompt += f"""
============================================================
PREVIOUS ATTEMPT VALIDATION ERROR (FIX THIS)
============================================================

Your previous response failed validation with this exact error:
{validation_error}

Fix that error and return the complete corrected JSON plan once:
- Do NOT put "zero_as_missing" inside "feature_engineering" (it is a top-level field).
- Do NOT preprocess, encode, scale, impute, or remove the target column.
- Use ONLY allowlisted operations, models, and metrics defined above.
- Output a single valid JSON object between JSON_PLAN_START and JSON_PLAN_END.
"""

    return prompt


def ask_agent(profile, validation_error=None):

    prompt = build_prompt(
        profile,
        validation_error=validation_error,
    )

    response = get_client().chat.completions.create(

        model=MODEL_NAME,

                messages=[
            {
                "role": "system",
                "content": (
                    "Output only the final answer. Never show your "
                    "reasoning, drafts, self-corrections or notes. "
                    "Write the JSON plan exactly once."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        temperature=0.1,
        top_p=0.7,

        max_tokens=7000,

        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        }
    )

    return response.choices[0].message.content


def extract_json_from_response(result):

    if not result:
        raise ValueError(
            "The LLM returned an empty response."
        )

    text = result.strip()

    start_marker = "JSON_PLAN_START"
    end_marker = "JSON_PLAN_END"

    start = text.find(start_marker)

    if start != -1:

        start += len(start_marker)

        end = text.find(
            end_marker,
            start
        )

        if end == -1:
            raise ValueError(
                "The LLM started the JSON plan "
                "but did not finish it."
            )

        json_text = text[start:end].strip()

    else:

        plan_start = re.search(r'\{\s*"problem"', text)

        first_brace = (
        plan_start.start()
        if plan_start
        else text.find("{")
            )
        last_brace = text.rfind("}")

        if (
            first_brace == -1
            or last_brace == -1
            or last_brace <= first_brace
        ):
            raise ValueError(
                "The LLM response does not contain "
                "a complete JSON object."
            )

        json_text = text[
            first_brace:last_brace + 1
        ]


    json_text = json_text.strip()

    if json_text.startswith("```json"):

        json_text = json_text[
            len("```json"):
        ].strip()

    elif json_text.startswith("```"):

        json_text = json_text[
            len("```"):
        ].strip()

    if json_text.endswith("```"):

        json_text = json_text[
            :-3
        ].strip()

    first_brace = json_text.find("{")
    last_brace = json_text.rfind("}")

    if (
        first_brace == -1
        or last_brace == -1
        or last_brace <= first_brace
    ):

        raise ValueError(
            "The LLM response does not contain "
            "a valid JSON object."
        )

    json_text = json_text[
        first_brace:last_brace + 1
    ]

    try:

        return json.loads(
            json_text
        )

    except json.JSONDecodeError as e:

        raise ValueError(
            "The LLM returned invalid JSON. "
            f"JSON error: {e}"
        ) from e


def extract_ml_plan(plan, df=None):

    # validate_ml_plan(plan, df=df)

    col_map = {}
    if df is not None and hasattr(df, "columns"):
        for orig_col in df.columns:
            col_map[orig_col] = orig_col
            sanitized_orig = sanitize_profile(orig_col)
            col_map[sanitized_orig] = orig_col
            if isinstance(orig_col, str):
                col_map[orig_col.strip()] = orig_col
                col_map[sanitize_profile(orig_col).strip()] = orig_col

    def _map_col(c):
        if not isinstance(c, str):
            return c
        if c in col_map:
            return col_map[c]
        sanitized_c = sanitize_profile(c)
        if sanitized_c in col_map:
            return col_map[sanitized_c]
        for k, orig in col_map.items():
            if isinstance(k, str) and k.strip().lower() == c.strip().lower():
                return orig
        return c

    def _map_columns(cols):
        if isinstance(cols, list):
            return [_map_col(c) for c in cols]
        return _map_col(cols)

    problem = plan.get("problem", {})
    if isinstance(problem, dict) and "target" in problem:
        problem = dict(problem)
        problem["target"] = _map_col(problem["target"])

    models = []
    for model in plan.get("models", []):
        if isinstance(model, str):
            models.append(model)
        elif isinstance(model, dict):
            name = model.get("name")
            if name:
                models.append(name)

    data_cleaning = plan.get("data_cleaning", {})
    if isinstance(data_cleaning, dict):
        new_dc = {}
        for cat, section in data_cleaning.items():
            if isinstance(section, dict):
                new_section = dict(section)
                if "actions" in new_section and isinstance(new_section["actions"], list):
                    new_actions = []
                    for act in new_section["actions"]:
                        if isinstance(act, dict):
                            new_act = dict(act)
                            if "columns" in new_act:
                                new_act["columns"] = _map_columns(new_act["columns"])
                            if "column" in new_act:
                                new_act["column"] = _map_col(new_act["column"])
                            new_actions.append(new_act)
                        else:
                            new_actions.append(act)
                    new_section["actions"] = new_actions
                new_dc[cat] = new_section
            else:
                new_dc[cat] = section
        data_cleaning = new_dc

    feature_engineering = []
    for action in plan.get("feature_engineering", []):
        if isinstance(action, dict):
            new_action = dict(action)
            if "columns" in new_action:
                new_action["columns"] = _map_columns(new_action["columns"])
            if "column" in new_action:
                new_action["column"] = _map_col(new_action["column"])
            feature_engineering.append(new_action)
        else:
            feature_engineering.append(action)

    feature_removal = []
    for item in plan.get("feature_removal", []):
        if isinstance(item, str):
            feature_removal.append(_map_col(item))
        elif isinstance(item, dict):
            new_item = dict(item)
            if "columns" in new_item:
                new_item["columns"] = _map_columns(new_item["columns"])
            feature_removal.append(new_item)
        else:
            feature_removal.append(item)

    zero_as_missing = []
    for item in plan.get("zero_as_missing", []):
        if isinstance(item, str):
            zero_as_missing.append(_map_col(item))
        elif isinstance(item, dict):
            new_item = dict(item)
            if "column" in new_item:
                new_item["column"] = _map_col(new_item["column"])
            zero_as_missing.append(new_item)
        else:
            zero_as_missing.append(item)

    visualizations = []
    for vis in plan.get("visualizations", []):
        if isinstance(vis, dict):
            new_vis = dict(vis)
            if "columns" in new_vis:
                new_vis["columns"] = _map_columns(new_vis["columns"])
            if "column" in new_vis:
                new_vis["column"] = _map_col(new_vis["column"])
            visualizations.append(new_vis)
        else:
            visualizations.append(vis)

    return {
        "problem": problem,
        "data_cleaning": data_cleaning,
        "feature_engineering": feature_engineering,
        "feature_removal": feature_removal,
        "visualizations": visualizations,
        "zero_as_missing": zero_as_missing,
        "models": models,
        "metrics": plan.get("metrics", [])
    }

def explain_results(results_text):

    prompt = f"""
You are a friendly machine-learning tutor.

A student trained several models. Here are the test-set results:

{results_text}

In simple English (under 200 words):
1. Say which model performed best and why that is plausible.
2. Point out if the differences between models are small
   enough to be just noise.
3. Give 2 concrete suggestions to improve the results.

Do not invent numbers that are not in the results.
"""

    response = get_client().chat.completions.create(
        model=MODEL_NAME,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        top_p=0.7,
        max_tokens=900,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        }
    )

    return response.choices[0].message.content