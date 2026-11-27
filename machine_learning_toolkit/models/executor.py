from .registry import (
    CLASSIFICATION_MODELS,
    REGRESSION_MODELS
)
from sklearn.model_selection  import train_test_split

def execute_model(
    df,
    target,
    model_name,
    problem_type
):
    """
    Train one AI-recommended model.
    """

    if target not in df.columns:

        raise ValueError(
            f"Target column '{target}' "
            f"does not exist."
        )

    if problem_type == "classification":

        registry = CLASSIFICATION_MODELS

    elif problem_type == "regression":

        registry = REGRESSION_MODELS

    else:

        raise ValueError(
            f"Unsupported problem type: "
            f"{problem_type}"
        )

    if model_name not in registry:

        raise ValueError(
            f"Model '{model_name}' "
            f"is not available for "
            f"{problem_type}."
        )

    train_model = registry[
        model_name
    ]

    X = df.drop(
        columns=[target]
    )

    y = df[target]


    if problem_type == "classification":

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

    else:

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

    print(
        f"[Model] Training {model_name}..."
    )

    model= train_model(
        X_train,
        y_train
    )

    y_pred = model.predict(
        X_test
    )

    return {

        "name":
            model_name,

        "model":
            model,

        "X_test":
            X_test,

        "y_test":
            y_test,

        "y_pred":
            y_pred
    }