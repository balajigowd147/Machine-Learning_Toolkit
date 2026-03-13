import matplotlib.pyplot as plt
import seaborn as sns

def plot_boxplot(df, column):
    fig , ax = plt.subplots(1,2,figsize=(10,4))
    sns.boxplot(x=df[column])
    plt.title(f"Boxplot of {column}")
    plt.xlabel(column)
    
    return fig