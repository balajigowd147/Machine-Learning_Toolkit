import matplotlib.pyplot as plt
import seaborn as sns


def plot_correlation_heatmap(
    df,
    columns=None
):

    if columns is None:

        numeric_df = df.select_dtypes(
            include="number"
        )

    else:

        numeric_df = df[
            columns
        ].select_dtypes(
            include="number"
        )

    correlation = numeric_df.corr()

    fig, ax = plt.subplots(
        figsize=(10, 8)
    )

    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        ax=ax
    )

    ax.set_title(
        "Feature Correlation Heatmap"
    )

    plt.tight_layout()

    return fig