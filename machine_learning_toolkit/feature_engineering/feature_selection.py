import pandas as pd
from sklearn.feature_selection import VarianceThreshold
def variance_threshold_selection(X):

    selector = VarianceThreshold(threshold=0.1)
    X_new = selector.fit_transform(X)

    cols = X.columns[selector.get_support()]

    return pd.DataFrame(X_new, columns=cols)