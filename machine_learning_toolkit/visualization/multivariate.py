import matplotlib.pyplot as plt
import seaborn as sns


def plot_pairplot(
    df,
    columns,
    hue=None
):

    plot_df = df[
        columns
    ].copy()

    if hue is not None and hue in df.columns:

        plot_df[hue] = df[hue]

    grid = sns.pairplot(
        plot_df,
        hue=hue
    )

    return grid.figure