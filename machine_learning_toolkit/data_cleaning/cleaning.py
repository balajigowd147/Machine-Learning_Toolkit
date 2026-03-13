def clean_data(df):

    df = df.drop_duplicates()

    print("\nMissing Values Before Cleaning:")
    print(df.isnull().sum())

    for column in df.columns:

        if df[column].dtype in ['int64', 'float64']:
            df[column] = df[column].fillna(df[column].mean())

        else:
            df[column] = df[column].fillna(df[column].mode()[0])

    print("\nMissing Values After Cleaning:")
    print(df.isnull().sum())

    return df