import json
import numpy as np
from fastembed import TextEmbedding
from agent import sanitize_profile

_embedding_model = None

def get_embedding_model():
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = TextEmbedding(model_name="BAAI/bge-small-en-v1.5")
    return _embedding_model


def build_knowledge_chunks(profile=None, ml_plan=None, preprocessing_report=None, training_results=None):
    chunks = []

    # 1. Static toolkit documentation
    chunks.append(
        "Toolkit Documentation: Machine Learning Toolkit supports data cleaning operations such as mean imputation (fill_numeric_mean), median imputation (fill_numeric_median), mode imputation (fill_categorical_mode), and IQR outlier removal (remove_outliers_iqr)."
    )
    chunks.append(
        "Toolkit Documentation: Feature engineering operations include label encoding, one-hot encoding, ordinal encoding, frequency encoding, standard scaling, minmax scaling, robust scaling, maxabs scaling, log transformation, sqrt transformation, yeo_johnson, quantile transformation, equal-width binning, quantile binning, date features, and text length features."
    )
    chunks.append(
        "Toolkit Documentation: Supported classification models include Logistic Regression, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, KNN, SVM, and Naive Bayes. Classification metrics include accuracy, precision, recall, and f1_score."
    )
    chunks.append(
        "Toolkit Documentation: Supported regression models include Linear Regression, Ridge, Lasso, ElasticNet, Decision Tree, Random Forest, Extra Trees, Gradient Boosting, HistGradientBoosting, KNN, and SVR. Regression metrics include mae, mse, rmse, and r2."
    )
    chunks.append(
        "Toolkit Documentation: baseline_metrics represents the exact same model trained on raw numeric columns before preprocessing (not a majority-class baseline)."
    )

    # 1a. Concise Model Architectures
    chunks.append(
        "Architecture Doc - HistGradientBoosting: A sequential residual boosting model where each tree corrects errors of prior trees; uses histogram binning (up to 255 discrete bins) to smooth noise and speed up split discovery; natively handles missing values by learning optimal split directions."
    )
    chunks.append(
        "Architecture Doc - Random Forest: An ensemble of parallel bagged decision trees that reduces variance by averaging predictions from multiple deep trees trained on bootstrap samples."
    )
    chunks.append(
        "Architecture Doc - Gradient Boosting: A sequential boosting ensemble that builds exact-split trees to minimize a loss function by following the negative gradient (residuals)."
    )
    chunks.append(
        "Architecture Doc - Logistic Regression: A linear model that estimates probabilities using a logistic function, creating a linear decision boundary between classes."
    )
    chunks.append(
        "Architecture Doc - KNN: A distance-based instance learner that classifies based on the majority label of the K nearest neighbors; highly sensitive to feature scaling, skew, and invalid zeros."
    )

    # 2. Session artifacts (STRICTLY EXCLUDING sample_rows)
    if isinstance(profile, dict):
        safe_profile = {k: v for k, v in profile.items() if k != "sample_rows"}
        safe_profile = sanitize_profile(safe_profile)
        chunks.append(f"Dataset Profile Summary: {json.dumps(safe_profile, default=str)}")

    if ml_plan:
        chunks.append(f"AI Recommended Machine Learning Plan: {json.dumps(ml_plan, default=str)}")

    if preprocessing_report:
        chunks.append(f"Preprocessing Report: {preprocessing_report}")

    if training_results:
        summary_results = {}
        comparison_rows = ["Model | Baseline | After | Change | Verdict"]
        
        for m_name, res in training_results.items():
            metrics = res.get("metrics") or {}
            baseline = res.get("baseline_metrics") or {}
            summary_results[m_name] = {"metrics": metrics, "baseline_metrics": baseline}
            
            # Pick primary metric (accuracy for classification, r2 for regression, or first available)
            primary_metric = "accuracy" if "accuracy" in metrics else ("r2" if "r2" in metrics else None)
            if not primary_metric and metrics:
                primary_metric = list(metrics.keys())[0]
            
            if primary_metric and primary_metric in metrics and primary_metric in baseline:
                m_val = metrics[primary_metric]
                b_val = baseline[primary_metric]
                diff = m_val - b_val
                # Metrics like MAE/MSE are better if they decrease
                is_error_metric = any(x in primary_metric.lower() for x in ["mae", "mse", "rmse", "error"])
                improved = diff < 0 if is_error_metric else diff > 0
                
                verdict = "Improved" if improved else "No Change" if abs(diff) < 1e-6 else "Regressed"
                change_str = f"{diff:+.4f}"
                comparison_rows.append(f"{m_name} | {b_val:.4f} | {m_val:.4f} | {change_str} | {verdict}")

        chunks.append(f"Model Training Results and Metrics: {json.dumps(summary_results, default=str)}")
        if len(comparison_rows) > 1:
            chunks.append(f"Model Performance Comparison Table ({primary_metric or 'Metrics'}):\n" + "\n".join(comparison_rows))

    return chunks


def retrieve_context(query, chunks, top_k=4):
    if not chunks:
        return []
    
    model = get_embedding_model()
    chunk_embeddings = list(model.embed(chunks))
    query_embeddings = list(model.embed([query]))
    
    if not chunk_embeddings or not query_embeddings:
        return chunks[:top_k]
    
    q_vec = np.array(query_embeddings[0])
    c_vecs = np.array(chunk_embeddings)
    
    q_norm = np.linalg.norm(q_vec)
    c_norms = np.linalg.norm(c_vecs, axis=1)
    
    scores = np.zeros(len(chunks))
    valid = (c_norms > 0) & (q_norm > 0)
    if valid.any():
        scores[valid] = np.dot(c_vecs[valid], q_vec) / (c_norms[valid] * q_norm)
        
    top_indices = np.argsort(scores)[::-1][:top_k]
    return [chunks[i] for i in top_indices]
