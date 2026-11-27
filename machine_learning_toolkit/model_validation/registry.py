from .classification import (
    classification_accuracy,
    classification_precision,
    classification_recall,
    classification_f1
)

from .regression import (
    regression_mae,
    regression_mse,
    regression_rmse,
    regression_r2
)


CLASSIFICATION_METRICS = {

    "accuracy":
        classification_accuracy,

    "precision":
        classification_precision,

    "recall":
        classification_recall,

    "f1_score":
        classification_f1
}


REGRESSION_METRICS = {

    "mae":
        regression_mae,

    "mse":
        regression_mse,

    "rmse":
        regression_rmse,

    "r2":
        regression_r2
}


METRIC_REGISTRY = {

    **CLASSIFICATION_METRICS,
    **REGRESSION_METRICS
}