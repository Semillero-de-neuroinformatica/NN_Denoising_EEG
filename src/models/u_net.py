import numpy as np
from typing import Tuple

from tensorflow.keras import layers, models


def u_net_model(
    noise_data: np.ndarray,
    clean_data: np.ndarray,
    shape: Tuple[int, int, int],
) -> models.Model:
    """
    U-Net model for training.

    Args:

    noise_data: np.ndarray
        Noisy data.
    clean_data: np.ndarray
        Clean data.
    shape: Tuple[int, int, int]
        Shape of the input data.

    Returns:

    autoencoder: models.Model
        U-Net model.
    """

    inputs = layers.Input(shape=shape)

    # Encoder
    x = layers.Conv2D(256, (3, 3), activation="relu", padding="same")(inputs)
    x = layers.MaxPooling2D((2, 1))(x)
    x = layers.Conv2D(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 1))(x)
    x = layers.Conv2D(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.MaxPooling2D((2, 1))(x)

    # Bottleneck
    x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)

    # Decoder
    x = layers.Conv2DTranspose(64, (3, 3), activation="relu", padding="same")(x)
    x = layers.UpSampling2D((2, 1))(x)
    x = layers.Conv2DTranspose(128, (3, 3), activation="relu", padding="same")(x)
    x = layers.UpSampling2D((2, 1))(x)
    x = layers.Conv2DTranspose(256, (3, 3), activation="relu", padding="same")(x)
    x = layers.UpSampling2D((2, 1))(x)
    x = layers.ZeroPadding2D(((1, 0), (0, 0)))(x)

    outputs = layers.Conv2D(1, (3, 3), activation="linear", padding="same")(x)

    return models.Model(inputs, outputs)
