from sklearn.linear_model import LogisticRegression


def train_model(X_train, X_test, y_train, y_test):

    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    return model