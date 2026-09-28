import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


def plot_histogram(df, column):

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.histplot(
        data=df,
        x=column,
        kde=True,
        ax=ax
    )

    ax.set_title(
        f"Distribution of {column}"
    )

    ax.set_xlabel(column)
    ax.set_ylabel("Frequency")

    plt.tight_layout()

    return fig


def plot_kde(df, column):

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.kdeplot(
        data=df,
        x=column,
        fill=True,
        ax=ax
    )

    ax.set_title(
        f"Density Distribution of {column}"
    )

    ax.set_xlabel(column)
    ax.set_ylabel("Density")

    plt.tight_layout()

    return fig


def plot_boxplot(df, column):

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x=column,
        ax=ax
    )

    ax.set_title(
        f"Box Plot of {column}"
    )

    plt.tight_layout()

    return fig


def plot_violin(df, column):

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.violinplot(
        data=df,
        x=column,
        ax=ax
    )

    ax.set_title(
        f"Violin Plot of {column}"
    )

    plt.tight_layout()

    return fig


def plot_qq(df, column):

    fig, ax = plt.subplots(figsize=(8, 5))

    stats.probplot(
        df[column].dropna(),
        dist="norm",
        plot=ax
    )

    ax.set_title(
        f"Q-Q Plot of {column}"
    )

    plt.tight_layout()

    return fig


def plot_ecdf(df, column):

    fig, ax = plt.subplots(figsize=(8, 5))

    sns.ecdfplot(
        data=df,
        x=column,
        ax=ax
    )

    ax.set_title(
        f"ECDF of {column}"
    )

    ax.set_xlabel(column)
    ax.set_ylabel("Cumulative Probability")

    plt.tight_layout()

    return fig