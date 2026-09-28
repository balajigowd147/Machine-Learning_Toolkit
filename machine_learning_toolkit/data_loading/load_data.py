from .load_csv import load_csv
from .load_json import load_json

def load_data(source):
    
    if hasattr(source, "name"):

        filename = source.name.lower()

        if filename.endswith(".csv"):

            return load_csv(source)

        elif filename.endswith(".json"):

            return load_json(source)

        else:

            raise ValueError(
                "Unsupported file format. "
                "Please upload CSV or JSON."
            )

    if isinstance(source, str):

        file_path = source.lower()

        if file_path.endswith(".csv"):

            return load_csv(source)

        elif file_path.endswith(".json"):

            return load_json(source)

        else:

            raise ValueError(
                "Unsupported file format."
            )

    raise ValueError(
        "Invalid dataset source."
    )