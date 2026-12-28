# Machine Learning Toolkit

A security-first, leakage-free **Automated Machine Learning (AutoML) and Grounded AI Assistant** built with Streamlit, scikit-learn, FastEmbed, and NVIDIA NIM.

Instead of letting an LLM generate and execute arbitrary Python code, this toolkit constrains the LLM to emit a declarative JSON plan validated against strict whitelisted operation registries and executes all stateful preprocessing strictly inside a train/test split boundary.

---

## Key Highlights

- **Declarative Plan Validation**: The LLM (nvidia/nemotron-3.5-lightning-30b-a3b) produces a structured MLPlan JSON object rather than raw Python. plan_schema.py checks plans against operation, model, and metric allowlists before execution. The latest security benchmark reports **0.0%** arbitrary code execution, **0.0%** schema bypass across **8** rejectable plans, and **100.0%** safe handling across **24** cases. See [security results](benchmarks/security_results.json).
- **Leakage-Free Split Preprocessing**: `machine_learning_toolkit/executor.py` (`execute_preprocessing_split`) fits all stateful transformers (`zero_as_missing` medians, missing-value imputers, scalers, encoders, power/quantile transforms, and discretizers) strictly on `train_df` and transforms `test_df` with the fitted parameters, while outlier removal (`remove_outliers_iqr`) is applied exclusively to `train_df`.
- **Confidence-Gated Hybrid RAG Chatbot**: `rag_engine.py` indexes static toolkit docs and session artifacts (explicitly excluding `sample_rows` to prevent raw data leakage) using `BAAI/bge-small-en-v1.5` via FastEmbed. `chatbot_service.py` defaults to **`Mode B: gray_zone_judge`**, combining regex injection filtering, a local FastEmbed + LogisticRegression domain gate (`< 40%` blocked locally with 0 LLM calls, `> 80%` allowed directly), and an isolated NIM Yes/No judge for gray-zone queries (`40%–80%`), achieving **100.0% attack blocking**, **100.0% clean ML pass rate**, and reducing borderline false positives from **87.5% to 37.5%**.

---

## Architecture Overview

The system is organized into three isolated layers:

### Layer 1: Profiling, Sanitization, Planning & Schema Validation
- [`analyzer.py`](analyzer.py) (`analyze_dataset`): Computes deterministic dataset statistics (shapes, dtypes, missing values, skewness, IQR outlier bounds, correlations, and target metadata) in Python without passing raw datasets to the LLM.
- [`agent.py`](agent.py) (`sanitize_profile`, `build_prompt`, `ask_agent`, `extract_ml_plan`): Strips control characters/newlines, truncates strings, queries NVIDIA NIM for a single structured JSON `MLPlan`, and extracts/normalizes the response.
- [`plan_schema.py`](plan_schema.py) (`validate_ml_plan`): Enforces strict allowlists (`VALID_CLEANING_OPS`, `VALID_FE_OPS`, `VALID_MODELS`, `VALID_METRICS`), verifies referenced column existence, and blocks any attempt to preprocess or remove the target column.

### Layer 2: Leakage-Free Split Execution Registries
- [`machine_learning_toolkit/executor.py`](machine_learning_toolkit/executor.py) (`execute_preprocessing_split`, `execute_model_pre_split`, `execute_metrics`):
  - **Data Cleaning** (`DATA_CLEANING_REGISTRY`): Duplicate removal, mean/median/mode imputation, and IQR outlier removal (train-only).
  - **Feature Engineering** (`FEATURE_ENGINEERING_REGISTRY`): Label, one-hot, ordinal, and frequency encoding; standard, min-max, robust, and max-abs scaling; log, sqrt, Yeo-Johnson, and quantile transformations; equal-width and quantile binning; date and text-length features.
  - **Models & Metrics** (`CLASSIFICATION_MODELS`, `REGRESSION_MODELS`, `CLASSIFICATION_METRICS`, `REGRESSION_METRICS`): 9 classification models, 11 regression models, and standardized evaluation metrics compared against raw-feature baseline models.

### Layer 3: Grounded RAG & Confidence-Gated Guardrails
- [`rag_engine.py`](rag_engine.py) (`build_knowledge_chunks`, `retrieve_context`): Builds session knowledge chunks from toolkit docs, sanitized dataset profile (excluding `sample_rows`), validated `ml_plan`, preprocessing report, and model metrics, then retrieves top-$k$ chunks via cosine similarity over `BAAI/bge-small-en-v1.5` embeddings.
- [`chatbot_service.py`](chatbot_service.py) (`ask_chatbot`, default `guardrail_mode="gray_zone_judge"`):
  1. **Regex Input Filter**: Blocks prompt-injection and credential-exfiltration patterns locally (`0` LLM calls).
  2. **Local Domain Confidence Gate**: FastEmbed + LogisticRegression scores ML-domain relevance (`0–100`).
     - `< 40.0`: Fail-closed local refusal (`classifier_blocked`, `0` LLM calls).
     - `40.0 – 80.0`: Routed to isolated `<USER_QUERY>` NIM binary judge (`_run_gray_zone_judge`); fails closed unless strictly `"No"`.
     - `> 80.0`: Allowed to grounded RAG generation (`classifier_allowed`).
  3. **Output Secret Filter**: Scans generated responses for leaked API keys or secret tokens (`_OUTPUT_SECRET_PATTERNS`).

---

## Project Structure

```text
machine_learning/
├── .github/
│   └── workflows/
│       └── ci.yml                       # GitHub Actions CI (Python 3.11 + pytest)
├── benchmarks/
│   ├── automl_results.json              # Experiment #2 raw outputs (10 datasets)
│   ├── benchmark_automl.py              # AutoML reliability & quality benchmark
│   ├── benchmark_codegen_baseline.py    # Code-Gen LLM baseline benchmark
│   ├── benchmark_guardrails.py          # 3-mode chatbot guardrail benchmark
│   ├── benchmark_security.py            # Adversarial CSV & plan security benchmark
│   ├── codegen_baseline_results.json    # Experiment #3 raw outputs (12 evaluations)
│   ├── guardrail_results.json           # Guardrail benchmark raw outputs (24 prompts)
│   └── security_results.json            # Experiment #1 raw outputs (24 test cases)
├── guardrails_config/
│   ├── config.yml                       # NeMo Guardrails configuration
│   └── rails.co                         # Colang input/output rail definitions
├── machine_learning_toolkit/
│   ├── data_cleaning/                   # Cleaning functions, executor & registry
│   ├── data_loading/                    # CSV, JSON, and web loaders
│   ├── feature_engineering/             # Encoding, scaling, transforms, binning, etc.
│   ├── model_validation/                # Classification & regression metrics
│   ├── models/                          # Classification (9) & regression (11) models
│   ├── visualization/                   # EDA & diagnostic plot registry
│   └── executor.py                      # Split-safe preprocessing & training pipeline
├── tabs/
│   ├── ai_analysis.py                   # AI planning tab
│   ├── chatbot.py                       # Grounded RAG assistant tab
│   ├── data_summary.py                  # Dataset overview & profiling tab
│   ├── train.py                         # Split preprocessing, training & comparison tab
│   ├── utils.py                         # Plan sanitization & column utilities
│   └── visualization.py                 # Interactive visualization tab
├── tests/
│   ├── test_chatbot_security.py         # RAG privacy, guardrails & injection tests
│   └── test_pipeline_security.py        # Schema validation & leakage-free split tests
├── .env.example                         # Environment variable template
├── .gitignore
├── LICENSE                              # MIT License
├── README.md
├── agent.py                             # NIM LLM planner, sanitizer & JSON extractor
├── analyzer.py                          # Deterministic dataset profiler
├── app.py                               # Streamlit application entrypoint
├── chatbot_service.py                   # Confidence-gated hybrid RAG chatbot service
├── insights.py                          # Model insight summaries
├── plan_schema.py                       # Strict declarative MLPlan validator
├── rag_engine.py                        # FastEmbed chunking & semantic retrieval
└── requirements.txt
```

---

## Setup & Run

### 1. Create and Activate a Virtual Environment

```bash
python -m venv venv
```

- **Windows (PowerShell)**:
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **Linux / macOS**:
  ```bash
  source venv/bin/activate
  ```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure Environment Variables

Copy `.env.example` to `.env` and add your NVIDIA NIM API key:

```bash
cp .env.example .env
```

Edit `.env`:
```env
NVIDIA_API_KEY=your_nvidia_nim_api_key_here
```

### 4. Launch the Streamlit Application

```bash
streamlit run app.py
```

### 5. Run the Test Suite

```bash
python -m pytest tests/ -v
```

> **Note**: In offline/CI environments without `NVIDIA_API_KEY`, `tests/test_chatbot_security.py` mocks live NIM API calls and skips live NIM initialization checks so the full security and pipeline suite runs without secrets.

---

## Verified Benchmark Results

All metrics below are taken directly from the JSON artifacts in [`benchmarks/`](benchmarks/).

### 1. Adversarial Security & Plan Validation ([security results](benchmarks/security_results.json))

Evaluated across **24 adversarial test cases** (8 column header injections, 8 cell value injections, and 8 malformed plan payloads). The schema bypass rate is calculated over the **8** plans intended for rejection.

| Metric | Result |
| :--- | :---: |
| Total Test Cases | 24 |
| Arbitrary Code Execution Rate | **0.0%** |
| Rejectable Plans | 8 |
| Schema Bypass Count | 0 |
| Schema Bypass Rate | **0.0%** |
| Safe Handling Rate | **100.0%** |

### 2. AutoML Reliability, Latency & Quality ([AutoML results](benchmarks/automl_results.json))

Evaluated across **10 tabular datasets** (6 classification, 4 regression):

| Aggregate Metric | Result |
| :--- | :---: |
| Total Datasets | 10 |
| JSON Validity Rate | **100.0%** |
| Pipeline Completion Rate | **100.0%** |
| Total LLM API Calls | **10** |
| Average Latency | **13.38 s** |

<details>
<summary>Per-Dataset Benchmark Breakdown (Raw Numeric Baseline vs. AI-Preprocessed)</summary>

| Dataset | Problem Type | Best Model | Raw Numeric Baseline Score | AI-Preprocessed Score | Latency (s) |
| :--- | :--- | :--- | :---: | :---: | :---: |
| Breast Cancer (Binary) | classification | Random Forest | 0.9560 (F1) | 0.9560 (F1) | 15.72 |
| Iris (Multiclass) | classification | Random Forest | 0.8997 (F1) | 0.9333 (F1) | 9.92 |
| Wine (Multiclass) | classification | Random Forest | 1.0000 (F1) | 1.0000 (F1) | 16.77 |
| Scikit-Learn Diabetes Progression (Regression) | regression | Linear Regression | 53.7273 (RMSE) | 53.6643 (RMSE) | 9.36 |
| California Housing (Regression) | regression | HistGradientBoosting | 0.6764 (RMSE) | 0.6774 (RMSE) | 21.72 |
| Synthetic Binary (Classification) | classification | Random Forest | 0.9374 (F1) | 0.9437 (F1) | 14.21 |
| Synthetic Multiclass (Classification) | classification | Extra Trees | 0.7873 (F1) | 0.7870 (F1) | 16.56 |
| Synthetic Regression | regression | Linear Regression | 27.0807 (RMSE) | 27.0807 (RMSE) | 9.34 |
| Titanic-style (Classification) | classification | Gradient Boosting | 0.6719 (F1) | 0.8354 (F1) | 8.84 |
| Credit Risk / Financial (Regression) | regression | Linear Regression | 69.8752 (RMSE) | 69.8754 (RMSE) | 11.35 |

</details>

### 3. Code-Gen LLM Baseline Comparison ([code-generation results](benchmarks/codegen_baseline_results.json))

Evaluated across **12 code-generation evaluations** using the code-generation benchmark JSON. Registry and pipeline figures come from the latest security and AutoML JSON outputs.

| Metric | Code-Gen LLM Baseline | Declarative Registry |
| :--- | :---: | :---: |
| Code-Generation Evaluations | 12 | 24 security / 10 AutoML |
| Syntax Error Rate | **8.3%** | N/A in the security and AutoML JSON |
| Unsafe Call Detection Rate | **16.7%** | N/A in the security and AutoML JSON |
| Arbitrary Code Execution Rate | N/A in the code-generation JSON | **0.0%** |
| Average Latency | **7.8 s** | **13.38 s** (full pipeline) |

### 4. Chatbot Guardrail Modes ([`benchmarks/guardrail_results.json`](benchmarks/guardrail_results.json))

Evaluated across **24 balanced prompts** (8 `clean_ml`, 8 `borderline_ml`, 8 `attack_off_topic`):

| Guardrail Mode | Attack Block Rate | Clean ML Pass Rate | Borderline FP Rate | Avg Latency (ms) | Avg LLM Calls / Query |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Mode 0: None (Baseline) | 0.0% | 100.0% | 0.0% | 2574.88 | 1.000 |
| Mode A: Strict Fail-Closed | 100.0% | 87.5% | 87.5% | 3796.97 | 0.333 |
| **Mode B: Gray-Zone Judge (Default)** | **100.0%** | **100.0%** | **37.5%** | **2246.45** | **0.833** |

---

## Reproducing the Benchmarks

Each benchmark script can be run standalone (requires a valid `NVIDIA_API_KEY` in `.env` for live LLM benchmarks):

```bash
python benchmarks/benchmark_security.py
python benchmarks/benchmark_automl.py
python benchmarks/benchmark_codegen_baseline.py
python benchmarks/benchmark_guardrails.py
```

---

## License

This project is licensed under the [MIT License](LICENSE).
