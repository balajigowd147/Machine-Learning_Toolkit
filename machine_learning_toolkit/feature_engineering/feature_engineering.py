from .encoding import encode_categorical
from .feature_scaling import standard_scaling
from .discretization_binning import apply_binning

def feature_engineering(df, target_column):


    numeric_cols = df.select_dtypes(include=["int64","float64"]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    if target_column in numeric_cols:
        numeric_cols.remove(target_column)

    if target_column in categorical_cols:
        categorical_cols.remove(target_column)

    print("Numeric Columns:", numeric_cols)
    print("Categorical Columns:", categorical_cols)
    
    df = encode_categorical(df, target_column)

    for col in numeric_cols:

        df = standard_scaling(df, col)

    
    df = apply_binning(df, target_column)

    return df