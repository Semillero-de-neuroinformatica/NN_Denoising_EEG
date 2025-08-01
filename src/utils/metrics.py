import tensorflow as tf
from tensorflow.keras import backend as K
from tensorflow.keras.utils import register_keras_serializable

import numpy as np
import os

from pathlib import Path
from src.utils.logger import get_logger


logger = get_logger(__name__)


@register_keras_serializable(package="Custom", name="r2_keras")
def r2_keras(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """
    Coefficient of determination (R^2) for Keras.

    Args:

    y_true: tf.Tensor
        Ground truth values.
    y_pred: tf.Tensor
        Predicted values.

    Returns:

    r2: tf.Tensor
        Coefficient of determination.
    """

    y_true = K.flatten(y_true)
    y_pred = K.flatten(y_pred)

    ss_res = K.sum(K.square(y_true - y_pred))
    ss_tot = K.sum(K.square(y_true - K.mean(y_true)))

    return 1 - ss_res / (ss_tot + K.epsilon())


@register_keras_serializable(package="Custom", name="snr_db")
def snr_db(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """
    Signal-to-noise ratio in decibels for Keras.

    Args:

    y_true: tf.Tensor
        Ground truth values.
    y_pred: tf.Tensor
        Predicted values.

    Returns:

    snr: tf.Tensor
        Signal-to-noise ratio in decibels.
    """

    signal_power = tf.reduce_mean(tf.square(y_true))
    noise_power = tf.reduce_mean(tf.square(y_true - y_pred))
    return 10 * tf.math.log(signal_power / noise_power) / tf.math.log(10.0)


def calculate_snr(
    clean_signal: np.ndarray,
    noisy_signal: np.ndarray,
) -> float:
    """
    Calculate the Signal-to-Noise Ratio (SNR) in decibels.
    Args:
        clean_signal: np.ndarray
            Clean signal.
        noisy_signal: np.ndarray
            Noisy signal.
    Returns:
        snr: float
            Signal-to-Noise Ratio in decibels.
    """
    signal_power = np.mean(clean_signal**2)
    noise_power = np.mean((clean_signal - noisy_signal) ** 2)
    snr = 10 * np.log10(signal_power / noise_power)
    return snr


def average_snr(dataset_path: str) -> float:
    """
    Calculate the average SNR for a dataset.

    Args:
        dataset_path: str
            Path to the dataset directory.
    Returns:
        avg_snr: float
            Average SNR for the dataset.
    """
    clean_path = os.path.join(dataset_path, "clean_signals.npy")
    noisy_path = os.path.join(dataset_path, "noisy_signals.npy")

    clean_signals = np.load(clean_path)
    noisy_signals = np.load(noisy_path)

    snrs = [
        calculate_snr(clean, noisy)
        for clean, noisy in zip(clean_signals, noisy_signals)
    ]
    return np.mean(snrs)


def calculate_average_snrs(database_path: str) -> dict:
    """
    Calculate the average SNR for each dataset in the database.
    Args:
        database_path: str
            Path to the database directory.
    Returns:
        snr_results: dict
            Dictionary with dataset names as keys and average SNR as values.
    """
    base = Path(database_path)
    snr_results = {}
    for dataset_dir in base.iterdir():
        if dataset_dir.is_dir():
            avg_snr = average_snr(dataset_dir)
            snr_results[dataset_dir.name] = avg_snr
            logger.info(f"Average SNR for {dataset_dir.name}: {avg_snr:.2f} dB")
    return snr_results

@register_keras_serializable(package="Custom", name="ssim")
def ssim(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """
    Structural Similarity Index (SSIM) for Keras.

    Args:
        y_true: tf.Tensor
            Ground truth values.
        y_pred: tf.Tensor
            Predicted values.

    Returns:
        ssim: tf.Tensor
            Structural Similarity Index.
    """
    return tf.image.ssim(y_true, y_pred, max_val=1.0)


@register_keras_serializable(package="Custom", name="loss_fn")
def loss_fn(y_true: tf.Tensor, y_pred: tf.Tensor) -> tf.Tensor:
    """
    Custom loss function combining MSE and SSIM.

    Args:
        y_true: tf.Tensor
            Ground truth values.
        y_pred: tf.Tensor
            Predicted values.

    Returns:
        loss: tf.Tensor
            Combined loss value.
    """
    mse = K.mean(K.square(y_true - y_pred))
    ssim_value = 1- ssim(y_true, y_pred)
    return mse + 0.2 *ssim_value

CUSTOM_METRICS = {"r2_keras": r2_keras, "snr_db": snr_db, "ssim": ssim, "loss_fn": loss_fn}
