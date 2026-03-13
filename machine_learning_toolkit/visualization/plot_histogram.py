import matplotlib.pyplot as plt
import seaborn as sns

def plot_histogram(df , column):
    fig , ax = plt.subplots(1,2,figsize = (10,4))
    
    sns.histplot(df[column],kde=True)
    plt.title(f"Histogram of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")
    
    return fig