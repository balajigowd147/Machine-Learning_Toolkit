from .univariate import (
    plot_histogram,
    plot_kde,
    plot_boxplot,
    plot_violin,
    plot_qq,
    plot_ecdf
)

from .numerical_relationship import (
    plot_scatter,
    plot_regression,
    plot_hexbin
)

from .categorical import (
    plot_countplot,
    plot_pie
)

from .categorical_numerical import (
    plot_category_boxplot,
    plot_category_violin,
    plot_category_bar,
    plot_strip
)

from .categorical_relationship import (
    plot_grouped_count,
    plot_crosstab_heatmap
)

from .correlation import (
    plot_correlation_heatmap
)

from .missing_values import (
    plot_missing_values,
    plot_missing_heatmap
)

from .multivariate import (
    plot_pairplot
)

from .datetime import (
    plot_time_series
)

from .scaling import (
    plot_before_after_scaling
)


PLOT_REGISTRY = {

    # Numerical
    "histogram":
        plot_histogram,

    "kde":
        plot_kde,

    "boxplot":
        plot_boxplot,

    "violin":
        plot_violin,

    "qq_plot":
        plot_qq,

    "ecdf":
        plot_ecdf,

    # Numerical vs Numerical
    "scatter_plot":
        plot_scatter,

    "regression_plot":
        plot_regression,

    "hexbin":
        plot_hexbin,

    # Categorical
    "countplot":
        plot_countplot,

    "pie":
        plot_pie,

    # Categorical vs Numerical
    "category_boxplot":
        plot_category_boxplot,

    "category_violin":
        plot_category_violin,

    "category_bar":
        plot_category_bar,

    "strip_plot":
        plot_strip,

    # Categorical vs Categorical
    "grouped_count":
        plot_grouped_count,

    "crosstab_heatmap":
        plot_crosstab_heatmap,

    # Multivariate
    "correlation_heatmap":
        plot_correlation_heatmap,

    "pairplot":
        plot_pairplot,

    # Missing values
    "missing_values":
        plot_missing_values,

    "missing_heatmap":
        plot_missing_heatmap,

    # Time
    "time_series":
        plot_time_series,

    # Scaling
    "before_after_scaling":
        plot_before_after_scaling
}