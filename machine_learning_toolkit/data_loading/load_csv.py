"""
This code snippet demonstrates how we generally load the data 
from a dataset which is a CSV file.
"""

import pandas as pd


def load_csv(source):

    try:
        df = pd.read_csv(source)

    except Exception as e:
        raise ValueError(
            f"Unable to load CSV file: {e}"
        )

    if df.empty:
        raise ValueError(
            "The CSV file is empty."
        )

    return df


