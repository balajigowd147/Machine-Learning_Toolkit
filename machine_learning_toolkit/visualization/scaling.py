import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import StandardScaler


def plot_before_after_scaling(
    df,
    column
):

    original = df[column].dropna()

    scaler = StandardScaler()

    scaled = scaler.fit_transform(
        original.to_numpy().reshape(-1, 1)
    ).flatten()

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(12, 5)
    )

    sns.histplot(
        original,
        kde=True,
        ax=axes[0]
    )

    axes[0].set_title(
        f"Before Scaling: {column}"
    )

    sns.histplot(
        scaled,
        kde=True,
        ax=axes[1]
    )

    axes[1].set_title(
        f"After Scaling: {column}"
    )

    plt.tight_layout()

    return fig