import pandas as pd
from sklearn.preprocessing import LabelEncoder

def encode_categorical(df, target_column):

    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    if target_column in categorical_cols:
        categorical_cols.remove(target_column)

    print("\nEncoding Categorical Columns:")
    print(categorical_cols)

    le = LabelEncoder()

    for col in categorical_cols:

        if df[col].nunique() <= 10:
            df[col] = le.fit_transform(df[col])

        else:
            df = pd.get_dummies(df, columns=[col])

    return df