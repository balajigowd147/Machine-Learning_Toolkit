from sklearn.ensemble import GradientBoostingClassifier


def train_model(X_train, y_train):

    model = GradientBoostingClassifier(
        n_estimators=100,
        learning_rate=0.05,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    return model