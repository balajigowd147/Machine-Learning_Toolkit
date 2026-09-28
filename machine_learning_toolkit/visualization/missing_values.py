import matplotlib.pyplot as plt
import seaborn as sns


def plot_missing_values(
    df
):

    missing = (
        df.isnull()
        .sum()
        .sort_values(
            ascending=False
        )
    )

    missing = missing[
        missing > 0
    ]

    if missing.empty:

        fig, ax = plt.subplots(
            figsize=(8, 4)
        )

        ax.text(
            0.5,
            0.5,
            "No missing values",
            ha="center",
            va="center"
        )

        ax.axis("off")

        return fig

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    missing.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(
        "Missing Values by Column"
    )

    ax.set_xlabel(
        "Column"
    )

    ax.set_ylabel(
        "Missing Values"
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    return fig


def plot_missing_heatmap(
    df
):

    fig, ax = plt.subplots(
        figsize=(10, 6)
    )

    sns.heatmap(
        df.isnull(),
        cbar=False,
        ax=ax
    )

    ax.set_title(
        "Missing Value Pattern"
    )

    plt.tight_layout()

    return fig