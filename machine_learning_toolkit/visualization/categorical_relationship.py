import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

def plot_grouped_count(
    df,
    x_column,
    hue_column
):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.countplot(
        data=df,
        x=x_column,
        hue=hue_column,
        ax=ax
    )

    ax.set_title(
        f"{hue_column} distribution by {x_column}"
    )

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    return fig


def plot_crosstab_heatmap(
    df,
    column_a,
    column_b
):

    table = pd.crosstab(
        df[column_a],
        df[column_b]
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.heatmap(
        table,
        annot=True,
        fmt="d",
        ax=ax
    )

    ax.set_title(
        f"{column_a} vs {column_b}"
    )

    plt.tight_layout()

    return fig