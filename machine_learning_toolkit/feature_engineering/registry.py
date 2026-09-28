from .encoding import (
    label_encode,
    one_hot_encode,
    ordinal_encode,
    frequency_encode
)

from .scaling import (
    standard_scale,
    minmax_scale,
    robust_scale,
    maxabs_scale
)

from .transformation import (
    log_transform,
    sqrt_transform,
    yeo_johnson_transform,
    quantile_transform
)

from .discretization import (
    equal_width_binning,
    quantile_binning
)

from .date_features import (
    extract_date_features
)

from .text_features import (
    text_length_features
)


FEATURE_ENGINEERING_REGISTRY = {

    "label_encoding":
        label_encode,

    "one_hot_encoding":
        one_hot_encode,

    "ordinal_encoding":
        ordinal_encode,

    "frequency_encoding":
        frequency_encode,

    "standard_scaling":
        standard_scale,

    "minmax_scaling":
        minmax_scale,

    "robust_scaling":
        robust_scale,

    "maxabs_scaling":
        maxabs_scale,

    "log_transformation":
        log_transform,

    "sqrt_transformation":
        sqrt_transform,

    "yeo_johnson":
        yeo_johnson_transform,

    "quantile_transformation":
        quantile_transform,

    "equal_width_binning":
        equal_width_binning,

    "quantile_binning":
        quantile_binning,

    "date_features":
        extract_date_features,

    "text_length_features":
        text_length_features
}