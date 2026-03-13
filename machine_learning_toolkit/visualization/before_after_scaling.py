import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler

def plot_before_after_scaling(original_df, column):
    scaler = StandardScaler()

    scaled_values = scaler.fit_transform(original_df[[column]])
    scaled_df = pd.DataFrame(scaled_values, columns=[column])

    fig, ax = plt.subplots(1, 2, figsize=(12,5))
    sns.histplot(original_df[column], kde=True, ax=ax[0])
    ax[0].set_title(f"{column} Before Scaling")

    sns.histplot(scaled_df[column], kde=True, ax=ax[1])
    ax[1].set_title(f"{column} After Scaling")
    
    return fig