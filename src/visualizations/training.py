import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import mlflow as ml


def plot_and_log_fold(history: dict, fold_no: int) -> None:
    """
    Plot and log the training and validation loss and MSE for a specific fold.
    Args:
        history (dict): Training history containing loss and MSE values.
        fold_no (int): The current fold number.
    """

    fig, ax = plt.subplots()
    ax.plot(history.history["loss"], label="train_loss")
    ax.plot(history.history["val_loss"], label="val_loss")
    if "mse" in history.history:
        ax.plot(history.history["mse"], "--", label="train_mse")
        ax.plot(history.history["val_mse"], "--", label="val_mse")
    ax.set_title(f"Fold {fold_no} - Loss & MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Value")
    ax.legend()
    ml.log_figure(fig, f"fold_{fold_no}_metrics.png")
    plt.close(fig)


def plot_comparative(
    metric_histories: dict, metric_key: str, title: str, filename: str
) -> None:

    df = pd.DataFrame()
    for fold_no, values in metric_histories.items():
        df_fold = pd.DataFrame(
            {
                "Epoch": np.arange(len(values)),
                metric_key: values,
                "Fold": f"Fold {fold_no}",
            }
        )
        df = pd.concat([df, df_fold], ignore_index=True)

    plt.figure(figsize=(10, 6))
    sns.set(style="whitegrid")
    sns.lineplot(data=df, x="Epoch", y=metric_key, hue="Fold", palette="tab10")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(metric_key)
    plt.legend(title="Fold")
    ml.log_figure(plt.gcf(), filename)
    plt.close()
