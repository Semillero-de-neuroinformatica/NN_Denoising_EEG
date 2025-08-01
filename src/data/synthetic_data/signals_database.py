import os
import numpy as np

from src.utils.logger import get_logger
from src.data.data_storage import *
from src.data.synthetic_data.signals import create_signals
from src.data.stfft import stfft
from src.visualizations.signals import visualize_signals

np.random.seed(42)
logger = get_logger(__name__)


def create_data(
    iterations: int,
    signal_params: dict,
    stft_params: dict,
) -> tuple[np.ndarray, ...]:
    """
    Create signals, apply the STFT and save the signals in .npy format.

    Args:

    iterations: int
        The number of signals to be created.
    signal_params: dict
        The parameters to create the signals.
    stft_params: dict
        The parameters to apply the STFT.

    Returns:

    tuple[np.ndarray, ...]
        The clean and noisy signals.
    """

    sx_clean, sx_noisy, clean_signals, noisy_signals = [], [], [], []
    logger.info("Creating signals and applying STFFT...")

    for _ in range(iterations):
        clean_signal, noisy_signal = create_signals(**signal_params)
        clean_stft = stfft(clean_signal, **stft_params)
        noisy_stft = stfft(noisy_signal, **stft_params)

        sx_clean.append(clean_stft)
        sx_noisy.append(noisy_stft)
        clean_signals.append(clean_signal)
        noisy_signals.append(noisy_signal)

    return (
        np.array(sx_clean),
        np.array(sx_noisy),
        np.array(clean_signals),
        np.array(noisy_signals),
    )


def create_database(
    paths: dict,
    signal_params: dict,
    stft_params: dict,
    dataset_sizes: dict,
) -> None:
    """
    Creates a dataset with synthesized signals with noise added to them
    and saves them in .npy format.

    Args:

    paths: dict
        The paths to save the database.
    signal_params: dict
        The parameters to create the signals.
    stft_params: dict
        The parameters to apply the STFT.
    dataset_sizes: dict
        The sizes of the train, test and validation datasets.

    Returns:

    None
    """
    create_folders(paths["database_path"], paths["subfolders"])

    for folder, length in dataset_sizes.items():
        base_path = os.path.join(paths["database_path"], folder)
        data = create_data(length, signal_params, stft_params)
        save_data(
            base_path,
            {
                "sx_clean": data[0],
                "sx_noisy": data[1],
                "clean_signals": data[2],
                "noisy_signals": data[3],
            },
        )

        logger.info(f"Created {folder} dataset with {length} signals.")
        visualize_signals(
            data[2][0],
            title=f"Clean Signal - {folder}",
            xlabel="Time",
            ylabel="Amplitude",
        )
        visualize_signals(
            data[3][0],
            title=f"Noisy Signal - {folder}",
            xlabel="Time",
            ylabel="Amplitude",
        )

def create_data_eeg(
    iterations: int,
    folder: str,
    stft_params: dict,
    eeg_path: str,
    noise_gain_eog: float = 0.5,
    noise_gain_emg: float = 0.5,
) -> tuple[np.ndarray, ...]:
    """
    Import the EEG signals, apply the STFT and return the signals.
    """
    sx_clean, sx_noisy, clean_signals, noisy_signals = [], [], [], []
    logger.info("Loading signals and applying STFT...")

    # Load the EEG signals
    eeg = np.load(os.path.join(eeg_path, "EEG_all_epochs.npy"))
    emg = np.load(os.path.join(eeg_path, "EMG_all_epochs.npy"))
    eog = np.load(os.path.join(eeg_path, "EOG_all_epochs.npy"))

    # Select signals based on folder
    if folder == "train":
        start_idx = 0
    elif folder == "test":
        start_idx = 2380
    elif folder == "validation":
        start_idx = 2380 + iterations
    else:
        raise ValueError(f"Unknown folder type: {folder}")

    end_idx = start_idx + iterations

    eeg = eeg[start_idx:end_idx]
    emg = emg[start_idx:end_idx]
    eog = eog[start_idx:end_idx]

    for i in range(iterations):
        clean_signal = eeg[i]
        noise = (noise_gain_emg * emg[i] +
                 noise_gain_eog * eog[i])
        # noise = np.random.uniform(0, noise_gain) * eog[i]
        noise_signal = clean_signal + noise

        clean_stft = stfft(clean_signal, **stft_params)
        noisy_stft = stfft(noise_signal, **stft_params)

        sx_clean.append(clean_stft)
        sx_noisy.append(noisy_stft)
        clean_signals.append(clean_signal)
        noisy_signals.append(noise_signal)

    return (
        np.array(sx_clean),
        np.array(sx_noisy),
        np.array(clean_signals),
        np.array(noisy_signals),
    )

def create_database_eeg(
    paths: dict,
    signal_params: dict,
    stft_params: dict,
) -> None:
    """
    Creates a dataset with synthesized EEG signals with noise added to them
    and saves them in .npy format.
    """
    create_folders(paths["database_path"], paths["subfolders"])
    noise_gain_eog = signal_params["max_gain_eog"]
    noise_gain_emg = signal_params["max_gain_emg"]
    dataset_sizes = dict(zip(paths["subfolders"], paths["eeg_sizes"]))

    for folder, length in dataset_sizes.items():
        base_path = os.path.join(paths["database_path"], folder)
        data = create_data_eeg(length, folder, stft_params, paths["eeg_path"], noise_gain_eog, noise_gain_emg)

        save_data(
            base_path,
            {
                "sx_clean": data[0],
                "sx_noisy": data[1],
                "clean_signals": data[2],
                "noisy_signals": data[3],
            },
        )

        logger.info(f"Created {folder} dataset with {length} signals.")
        visualize_signals(
            data[2][0],
            title=f"Clean Signal - {folder}",
            xlabel="Time",
            ylabel="Amplitude",
        )
        visualize_signals(
            data[3][0],
            title=f"Noisy Signal - {folder}",
            xlabel="Time",
            ylabel="Amplitude",
        )



def main() -> None:
    params = {
        "amplitude": 1.0,
        "sampling_frequency": 1000.0,
        "duration": 5,
        "noise_mean": 0.0,
        "noise_std": 0.1,
        "window_size": 256,
        "hop_size": 128,
        "gaussian_std": 1.0,
    }
    paths = {
        "database_path": "data/processed/signals/",
        "subfolders": ["train", "test", "validation"],
    }
    dataset_sizes = {"train": 10000, "test": 1500, "validation": 1500}

    create_database(params, paths, dataset_sizes)


if __name__ == "__main__":
    main()
