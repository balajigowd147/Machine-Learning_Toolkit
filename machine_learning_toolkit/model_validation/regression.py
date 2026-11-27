from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np


def regression_mae(y_true, y_pred):

    return mean_absolute_error(
        y_true,
        y_pred
    )


def regression_mse(y_true, y_pred):

    return mean_squared_error(
        y_true,
        y_pred
    )


def regression_rmse(y_true, y_pred):

    return np.sqrt(
        mean_squared_error(
            y_true,
            y_pred
        )
    )


def regression_r2(y_true, y_pred):

    return r2_score(
        y_true,
        y_pred
    )