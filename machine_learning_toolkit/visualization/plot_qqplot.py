import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

def plot_qq(df, column):
    fig , ax = plt.subplots(1,2,figsize =(10 ,4))

    stats.probplot(df[column], dist="norm", plot=plt )
    plt.title(f"QQ Plot of {column}")
    
    return fig