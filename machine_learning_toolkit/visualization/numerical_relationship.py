import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# SCATTER PLOT
# ============================================================

def plot_scatter(
    df,
    x_column,
    y_column
):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.scatterplot(
        data=df,
        x=x_column,
        y=y_column,
        ax=ax
    )

    ax.set_title(
        f"{x_column} vs {y_column}"
    )

    ax.set_xlabel(
        x_column
    )

    ax.set_ylabel(
        y_column
    )

    fig.tight_layout()

    return fig


# ============================================================
# REGRESSION PLOT
# ============================================================

def plot_regression(
    df,
    x_column,
    y_column
):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    sns.regplot(
        data=df,
        x=x_column,
        y=y_column,
        ax=ax
    )

    ax.set_title(
        f"Regression Plot: "
        f"{x_column} vs {y_column}"
    )

    ax.set_xlabel(
        x_column
    )

    ax.set_ylabel(
        y_column
    )

    fig.tight_layout()

    return fig


# ============================================================
# HEXBIN
# ============================================================

def plot_hexbin(
    df,
    x_column,
    y_column
):

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    hb = ax.hexbin(
        df[x_column],
        df[y_column],
        gridsize=30,
        mincnt=1
    )

    ax.set_title(
        f"Hexbin Plot: "
        f"{x_column} vs {y_column}"
    )

    ax.set_xlabel(
        x_column
    )

    ax.set_ylabel(
        y_column
    )

    fig.colorbar(
        hb,
        ax=ax,
        label="Count"
    )

    fig.tight_layout()

    return fig