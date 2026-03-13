from .pipeline import run_pipeline


def main():

    dataset_path = input("Enter dataset path or CSV/JSON URL: ")

    target_column = input("Enter target column name: ")

    run_pipeline(dataset_path, target_column)


if __name__ == "__main__":
    main()