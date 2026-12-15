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
        for m_name, res in training_results.items():
            summary_results[m_name] = {
                "metrics": res.get("metrics"),
                "baseline_metrics": res.get("baseline_metrics")
            }
        chunks.append(f"Model Training Results and Metrics: {json.dumps(summary_results, default=str)}")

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
