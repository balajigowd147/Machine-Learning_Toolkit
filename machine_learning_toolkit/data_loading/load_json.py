"""
This code snippet demonstrates how data is loaded from JSON documents
using pandas and the built-in json module.
"""
"""
The ways we can generate the data from the json documents
"""

import pandas as pd


def load_json(source):
    """
    Load a JSON dataset.

    source can be:
    - a local file path
    - a Streamlit UploadedFile
    - a file-like object
    """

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


""" 1 Load JSON directly using pandas
df = pd.read_json("data.json")

 print(df.head())
 print(df.info())"""


""" 2 Load JSON using the json module
 with open("data.json", "r") as file:
    data = json.load(file)

 df = pd.DataFrame(data)

 print(df.head())
 print(df.info())
"""

"""  3 Load JSON data from a URL
 url = "https://jsonplaceholder.typicode.com/users"

 df = pd.read_json(url)

 print(df.head())
 print(df.info())
"""

"""The function to connect the pipeline"""

