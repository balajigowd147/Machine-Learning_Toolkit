from sklearn.svm import SVR


def train_model(X_train, y_train):

    model = SVR(
        kernel="rbf"
    )

    model.fit(
        X_train,
        y_train
    )

    return model