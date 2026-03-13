from .data_loading.load_data import load_data

from .data_cleaning.cleaning import clean_data

from .feature_engineering.feature_engineering import feature_engineering



def run_pipeline(df, target_column , model_name):

    df = clean_data(df)

    print("\nData Cleaning Completed")

    df = feature_engineering(df, target_column)

    print("\nFeature Engineering Completed")

    train_model = model_name
    X = df.drop(target_column, axis=1)
    y = df[target_column]

    model, X_test, y_test = train_model(X, y)

    print("\nModel Training Completed")
    

    
    return model , X_test , y_test