import matplotlib.pyplot as plt
import seaborn as sns


def plot_countplot(
    df,
    column
):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.countplot(
        data=df,
        x=column,
        ax=ax
    )

    ax.set_title(
        f"Count of {column}"
    )

    ax.set_xlabel(column)
    ax.set_ylabel("Count")

    plt.xticks(
        rotation=45
    )

    plt.tight_layout()

    return fig


def plot_pie(
    df,
    column
):

    counts = df[column].value_counts()

    fig, ax = plt.subplots(
        figsize=(7, 7)
    )

    ax.pie(
        counts.values,
        labels=counts.index,
        autopct="%1.1f%%"
    )

    ax.set_title(
        f"Distribution of {column}"
    )

    plt.tight_layout()

    return fig