import matplotlib.pyplot as plt
import mlflow


def plot_and_log_fold(history: dict, fold_no: int) -> None:
    """
    Grafica y registra la pérdida y las métricas de un fold específico.

    Args:
        history: dict
            Historial de entrenamiento del modelo.
        fold_no: int
            Número del fold actual.
    """

    fig, ax = plt.subplots()

    ax.plot(history.history["loss"], label="train_loss")
    ax.plot(history.history["val_loss"], label="val_loss")

    if "mse" in history.history:
        ax.plot(history.history["mse"], label="train_mse", linestyle="--")
        ax.plot(history.history["val_mse"], label="val_mse", linestyle="--")

    ax.set_title(f"Fold {fold_no} – Loss & MSE")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Value")
    ax.legend()

    mlflow.log_figure(fig, f"fold_{fold_no}_metrics.png")

    plt.close(fig)
