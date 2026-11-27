from .registry import (
    CLASSIFICATION_METRICS,
    REGRESSION_METRICS
)


def evaluate_model(
    y_true,
    y_pred,
    problem_type,
    metrics
):

    if problem_type == "classification":

        registry = CLASSIFICATION_METRICS

    elif problem_type == "regression":

        registry = REGRESSION_METRICS

    else:

        raise ValueError(
            f"Unsupported problem type: "
            f"{problem_type}"
        )

    results = {}

    for metric in metrics:

        metric = str(metric).strip().lower()
        
        if metric not in registry:

            raise ValueError(
                f"Unsupported metric: "
                f"{metric}"
            )

        function = registry[
            metric
        ]

        results[metric] = function(
            y_true,
            y_pred
        )

    return results