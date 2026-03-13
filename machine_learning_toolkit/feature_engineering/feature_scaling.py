from sklearn.preprocessing import StandardScaler, MinMaxScaler

def standard_scaling(df, columns):

    scaler = StandardScaler()
    df[columns] = scaler.fit_transform(df[[columns]])

    return df

def minmax_scaling(df, columns):

    scaler = MinMaxScaler()
    df[columns] = scaler.fit_transform(df[columns])

    return df


