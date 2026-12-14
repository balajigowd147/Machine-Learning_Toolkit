from .missing_values import (
    fill_numeric_mean,
    fill_numeric_median,
    fill_categorical_mode
)

from .outliers import (
    remove_outliers_iqr
)


DATA_CLEANING_REGISTRY = {

    # Missing values
    "mean_imputation":
        fill_numeric_mean,

    "fill_numeric_mean":
        fill_numeric_mean,

    "median_imputation":
        fill_numeric_median,

    "fill_numeric_median":
        fill_numeric_median,

    "mode_imputation":
        fill_categorical_mode,

    "fill_categorical_mode":
        fill_categorical_mode,

    # Outliers
    "remove_outliers_iqr":
        remove_outliers_iqr
}
