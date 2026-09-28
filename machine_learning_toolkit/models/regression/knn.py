from sklearn.neighbors import KNeighborsRegressor


def train_model(X_train, y_train):

    model = KNeighborsRegressor(
        n_neighbors=5
    )

    model.fit(
        X_train,
        y_train
    )

    return model