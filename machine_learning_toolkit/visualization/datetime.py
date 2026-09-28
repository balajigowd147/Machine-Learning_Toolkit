import matplotlib.pyplot as plt
import pandas as pd

def plot_time_series(
    df,
    date_column,
    value_column
):

    plot_df = df[
        [date_column, value_column]
    ].copy()

    plot_df[date_column] = pd.to_datetime(
        plot_df[date_column],
        errors="coerce"
    )

    plot_df = plot_df.dropna(
        subset=[
            date_column,
            value_column
        ]
    )

    plot_df = plot_df.sort_values(
        date_column
    )

    fig, ax = plt.subplots(
        figsize=(10, 5)
    )

    ax.plot(
        plot_df[date_column],
        plot_df[value_column]
    )

    ax.set_title(
        f"{value_column} over time"
    )

    ax.set_xlabel(
        date_column
    )

    ax.set_ylabel(
        value_column
    )

    plt.tight_layout()

    return fig