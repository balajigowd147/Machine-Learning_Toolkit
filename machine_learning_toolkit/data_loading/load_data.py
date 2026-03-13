from .load_csv import load_csv
from .load_json import load_json

def load_data(file_path):

    if file_path.endswith(".csv"):
        return load_csv(file_path)

    elif file_path.endswith(".json"):
        return load_json(file_path)

    else:
        raise ValueError("Unsupported file format")