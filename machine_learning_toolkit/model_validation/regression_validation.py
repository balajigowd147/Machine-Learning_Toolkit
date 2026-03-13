from sklearn.metrics import mean_squared_error, r2_score

def regression_evaluation(model , X_test , y_test):
    predictions = model.predict(X_test)

    rmse = mean_squared_error(y_test , predictions)
    se = r2_score(y_test , predictions)

    return rmse , se