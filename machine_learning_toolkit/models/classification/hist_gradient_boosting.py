from sklearn.ensemble import HistGradientBoostingClassifier


def train_model(X_train, y_train):

    model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_iter=200,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    return model