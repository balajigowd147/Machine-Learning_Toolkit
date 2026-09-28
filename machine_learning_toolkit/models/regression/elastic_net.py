from sklearn.linear_model import ElasticNet


def train_model(X_train, y_train):

    model = ElasticNet(
        alpha=0.01,
        l1_ratio=0.5,
        max_iter=10000,
        random_state=42
    )

    model.fit(
        X_train,
        y_train
    )

    return model
