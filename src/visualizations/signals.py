import seaborn as sns

import matplotlib.pyplot as plt


def visualize_signals(
    signal: list,
    title: str = "Signal Visualization",
    xlabel: str = "Time",
    ylabel: str = "Amplitude",
):
    """
    Visualize a signal using seaborn.

    Parameters:
        signal (list or array-like): The signal data to be visualized.
        title (str): Title of the plot.
        xlabel (str): Label for the x-axis.
        ylabel (str): Label for the y-axis.
    """
    sns.set(style="ticks")
    plt.figure(figsize=(10, 6))
    sns.lineplot(x=range(len(signal)), y=signal)
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.show()


if __name__ == "__main__":
    pass
