from sklearn.ensemble import ExtraTreesRegressor


def train_model(X_train, y_train):

    model = ExtraTreesRegressor(
        n_estimators=200,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    return model