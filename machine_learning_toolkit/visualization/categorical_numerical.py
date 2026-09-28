import matplotlib.pyplot as plt
import seaborn as sns


def plot_category_boxplot(
    df,
    categorical_column,
    numerical_column
):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.boxplot(
        data=df,
        x=categorical_column,
        y=numerical_column,
        ax=ax
    )

    ax.set_title(
        f"{numerical_column} by {categorical_column}"
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    return fig


def plot_category_violin(
    df,
    categorical_column,
    numerical_column
):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.violinplot(
        data=df,
        x=categorical_column,
        y=numerical_column,
        ax=ax
    )

    ax.set_title(
        f"{numerical_column} by {categorical_column}"
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    return fig


def plot_category_bar(
    df,
    categorical_column,
    numerical_column
):

    grouped = (
        df.groupby(categorical_column)[
            numerical_column
        ]
        .mean()
        .sort_values(
            ascending=False
        )
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    grouped.plot(
        kind="bar",
        ax=ax
    )

    ax.set_title(
        f"Average {numerical_column} by "
        f"{categorical_column}"
    )

    ax.set_xlabel(
        categorical_column
    )

    ax.set_ylabel(
        f"Average {numerical_column}"
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    return fig


def plot_strip(
    df,
    categorical_column,
    numerical_column
):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.stripplot(
        data=df,
        x=categorical_column,
        y=numerical_column,
        ax=ax
    )

    ax.set_title(
        f"{numerical_column} by {categorical_column}"
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    return fig