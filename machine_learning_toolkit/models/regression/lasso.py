from sklearn.linear_model import Lasso


def train_model(X_train, y_train):

    model = Lasso(
        alpha=0.01,
        max_iter=10000
    )

    model.fit(
        X_train,
        y_train
    )

    return model