"""
This code snippet demonstrates how we generally load the data 
from a dataset which is a CSV file.
"""

import pandas as pd


def load_csv(source):
    """
    Load a CSV dataset.

    source can be:
    - a local file path
    - a Streamlit UploadedFile
    - a file-like object
    """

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

# import pandas as pd

# Load CSV file
# dataframe = pd.read_csv("example.csv")

# Display first 5 rows
# print(dataframe.head())

# Display dataframe information
# print(dataframe.info())

# Get shape of dataframe (rows, columns)
# print(dataframe.shape)


# Another way of loading the dataset using attributes of read_csv
# dataframe = pd.read_csv(
#     "data.csv",        # Name of dataset
#     delimiter=",",     # Column separator
#     encoding="utf-8",  # Handles special characters
#     header=None,       # No column headers
#     index_col="None"   # Use 'id' column as index
# )


# Load dataset from URL
# url = "https://raw.githubusercontent.com/.../data.csv"
# dataframe = pd.read_csv(url)


# Load only specific columns
# dataframe = pd.read_csv("data.csv", usecols=["name", "age"])


# Load limited number of rows
# dataframe = pd.read_csv("data.csv", nrows=100)


# Skip rows while loading
# dataframe = pd.read_csv("data.csv", skiprows=2)
