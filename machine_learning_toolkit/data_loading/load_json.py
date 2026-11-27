"""
This code snippet demonstrates how data is loaded from JSON documents
using pandas and the built-in json module.
"""
"""
The ways we can generate the data from the json documents
"""

import pandas as pd


def load_json(source):

    try:
        df = pd.read_json(source)

    except Exception as e:
        raise ValueError(
            f"Unable to load JSON file: {e}"
        )

    if df.empty:
        raise ValueError(
            "The JSON file is empty."
        )

    return df



