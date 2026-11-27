from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


def classification_accuracy(y_true, y_pred):
    return accuracy_score(y_true, y_pred)


def classification_precision(y_true, y_pred):
    return precision_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )


def classification_recall(y_true, y_pred):
    return recall_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )


def classification_f1(y_true, y_pred):
    return f1_score(
        y_true,
        y_pred,
        average="weighted",
        zero_division=0
    )