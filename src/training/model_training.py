import mlflow.tensorflow
import tensorflow as tf
import pandas as pd
import numpy as np
import mlflow
import os

from typing import Dict
from pathlib import Path
from sklearn.model_selection import KFold
from src.models.u_net import u_net_model
from src.utils.logger import get_logger
from src.utils.parameters import load_params
from src.utils.metrics import *
from src.utils.metrics import snr_db
from src.visualizations.training import *
from src.data.data_loader import load_data


logger = get_logger(__name__)
CONFIG = load_params("training_params.yaml")
PATHS = load_params("paths.yaml")


def get_callbacks(component: str) -> list[tf.keras.callbacks.Callback]:
    os.makedirs(CONFIG["paths"]["model_dir"], exist_ok=True)
    os.makedirs(CONFIG["paths"]["log_dir"], exist_ok=True)
    return [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=Path(CONFIG["paths"]["model_dir"])
            / f"best_model_{component}.keras",
            save_best_only=True,
            monitor="val_loss",
        ),
        tf.keras.callbacks.TensorBoard(
            log_dir=Path(CONFIG["paths"]["log_dir"]) / component, histogram_freq=1
        ),
        tf.keras.callbacks.EarlyStopping(
            patience=CONFIG["training"]["early_stopping_patience"],
            restore_best_weights=True,
        ),
    ]


def configure_mlflow() -> None:
    """
    Set up MLflow tracking URI and experiment name.
    """
    mlflow.set_tracking_uri(CONFIG["mlflow"]["tracking_uri"])
    mlflow.set_experiment(CONFIG["mlflow"]["experiment_name"])

    logger.info("MLflow tracking URI: %s", CONFIG["mlflow"]["tracking_uri"])


def preprocess_complex_data(
    clean: np.ndarray, noisy: np.ndarray
) -> Dict[str, np.ndarray]:
    """
    Split complex-valued arrays into real and imaginary components.
    Returns dict with keys 'real' and 'imag'.
    """
    components = {}
    for comp, func in [("real", np.real), ("imag", np.imag)]:
        clean_comp = func(clean).astype(np.float32)[..., np.newaxis]
        noisy_comp = func(noisy).astype(np.float32)[..., np.newaxis]
        components[comp] = (clean_comp, noisy_comp)
    return components


def build_and_compile(
    x_train: np.ndarray,
    y_train: np.ndarray,
) -> tf.keras.Model:
    """
    Build and compile the U-Net model.

    Args:
        x_train (np.ndarray): Training data.
        y_train (np.ndarray): Training labels.

    Returns:
        tf.keras.Model: Compiled U-Net model.
    """
    model = u_net_model(x_train, y_train, shape=x_train.shape[1:])
    model.compile(
        optimizer=tf.keras.optimizers.Adam(CONFIG["training"]["lr"]),
        # loss=CONFIG["training"]["loss"],
        loss = loss_fn,
        metrics=["mse", "mae", r2_keras, snr_db, ssim],
    )
    return model


def train_model() -> None:
    """
    Train and evaluate on a single train/val/test split for both real and imaginary components.
    """
    configure_mlflow()
    raw = load_data(PATHS["database_path"], PATHS["subfolders"])
    logger.info(
        "Preprocessing data for single split on real and imaginary components..."
    )

    # get both components for each split
    train_comps = preprocess_complex_data(*raw["train"])
    val_comps = preprocess_complex_data(*raw["validation"])
    test_comps = preprocess_complex_data(*raw["test"])

    for comp in ["real", "imag"]:
        clean_train, noisy_train = train_comps[comp]
        clean_val, noisy_val = val_comps[comp]
        clean_test, noisy_test = test_comps[comp]

        run_name = f"{CONFIG['mlflow']['model_name']}_{comp}_v{CONFIG['mlflow']['model_version']}"
        mlflow.tensorflow.autolog(log_models=True)

        with mlflow.start_run(run_name=run_name):
            logger.info(f"Building and compiling {comp} model...")
            model = build_and_compile(noisy_train, clean_train)

            logger.info(f"Training {comp} model...")
            model.fit(
                noisy_train,
                clean_train,
                epochs=CONFIG["training"]["epochs"],
                batch_size=CONFIG["training"]["batch_size"],
                validation_data=(noisy_val, clean_val),
                callbacks=get_callbacks(comp),
            )

            logger.info(f"Evaluating {comp} model...")
            test_scores = model.evaluate(
                noisy_test,
                clean_test,
                batch_size=CONFIG["training"]["batch_size"],
                verbose=0,
            )
            mlflow.log_metrics(
                {m: float(test_scores[i]) for i, m in enumerate(model.metrics_names)}
            )

            # compute per-sample metrics
            preds = model.predict(
                noisy_test, batch_size=CONFIG["training"]["batch_size"]
            )
            mse_per_sample = np.mean((clean_test - preds) ** 2, axis=(1, 2, 3))
            snr_per_sample = np.array(
                [snr_db(clean_test[i], preds[i]) for i in range(len(preds))]
            )
            r2_per_sample = np.array(
                [
                    r2_keras(clean_test[i][np.newaxis], preds[i][np.newaxis])
                    for i in range(len(preds))
                ]
            ).flatten()

            # summarize and log
            metrics_summary = {
                "metric": ["MSE", "SNR_dB", "R2"],
                "mean": [],
                "u_expanded": [],
            }
            for arr in [mse_per_sample, snr_per_sample, r2_per_sample]:
                mu, u = summarize(arr, k=2)
                metrics_summary["mean"].append(mu)
                metrics_summary["u_expanded"].append(u)

            df_summary = pd.DataFrame(metrics_summary)
            tmp_csv = f"test_metrics_summary_{comp}.csv"
            df_summary.to_csv(tmp_csv, index=False)
            mlflow.log_artifact(tmp_csv, artifact_path=f"metrics/{comp}")
            mlflow.log_text(df_summary.to_markdown(), f"metrics/{comp}/summary.md")

            # log model and artifacts
            mlflow.keras.log_model(
                model,
                artifact_path=f"model/{comp}",
                registered_model_name=f"{CONFIG['mlflow']['model_name']}_{comp}",
            )
            mlflow.log_artifacts(
                CONFIG["paths"]["model_dir"], artifact_path=f"model_dir/{comp}"
            )
            mlflow.log_artifacts(
                CONFIG["paths"]["log_dir"], artifact_path=f"train_logs/{comp}"
            )

            logger.info(f"Completed training and evaluation for {comp} component.")


def summarize(arr, k=2):
    """
    Summarize the array by computing mean and standard deviation.
    """
    return np.mean(arr), k * np.std(arr) / np.sqrt(len(arr))


def main() -> None:
    train_model()


if __name__ == "__main__":
    main()
