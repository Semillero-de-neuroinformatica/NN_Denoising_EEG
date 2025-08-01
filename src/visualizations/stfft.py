import numpy as np
import matplotlib.pyplot as plt

from src.utils.logger import get_logger

logger = get_logger(__name__)

def plot_stfft(sampling_frequency, hop_size, ax, sx: np.ndarray, mode: str = "real") -> None:
    num_windows = sx.shape[1]
    num_freq_bins = sx.shape[0]

    logger.info(f"Number of windows: {num_windows}")
    logger.info(f"Number of frequency bins: {num_freq_bins}")

    time_axis = np.arange(num_windows - 1) * hop_size / sampling_frequency
    freq_axis = np.linspace(0, sampling_frequency / 2, num_freq_bins)

    if mode == "real":
        data = np.real(sx)
        title = "STFFT Real"
    else:
        data = np.imag(sx)
        title = "STFFT Imaginary"

    image = ax.imshow(
        data,
        origin="lower",
        aspect="auto",
        cmap="viridis",
        extent=[time_axis[0], time_axis[-1], freq_axis[0], freq_axis[-1]],
    )
    ax.set_title(title)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_ylim(0, 128)
    ax.set_xlim(0, 2)
    ax.grid()
    ax.set_xticks(np.arange(0, 2.1, 0.5))
    ax.set_yticks(np.arange(0, 129, 16))
    ax.set_xticklabels(np.arange(0, 2.1, 0.5))
    ax.set_yticklabels(np.arange(0, 129, 16))
    plt.colorbar(image, ax=ax, label="Amplitude")

def plot_signal(
    ax,
    signal: np.ndarray,
    duration: int = 2,
    sampling_frequency: int = 1024,
) -> None:
    time = np.linspace(0, duration, duration * sampling_frequency)
    ax.plot(time, signal[: len(time)])
    ax.set_title("Signal")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")

def visualize_signal_comparison(
    sampling_frequency: int,
    hop_size: int,
    clean_signal: np.ndarray,
    pred_signal: np.ndarray,
    noisy_signal: np.ndarray,
    sx_clean: np.ndarray,
    sx_pred: np.ndarray,
    sx_noisy: np.ndarray,
) -> None:
    fig, axs = plt.subplots(3, 3, figsize=(15, 15), squeeze=False)

    plot_signal(axs[0, 0], clean_signal, sampling_frequency=sampling_frequency)
    plot_signal(axs[0, 1], noisy_signal, sampling_frequency=sampling_frequency)
    plot_signal(axs[0, 2], pred_signal, sampling_frequency=sampling_frequency)

    plot_stfft(sampling_frequency, hop_size, axs[1, 0], np.squeeze(sx_clean), mode="real")
    plot_stfft(sampling_frequency, hop_size, axs[2, 0], np.squeeze(sx_clean), mode="imag")
    plot_stfft(sampling_frequency, hop_size, axs[1, 1], np.squeeze(sx_noisy), mode="real")
    plot_stfft(sampling_frequency, hop_size, axs[2, 1], np.squeeze(sx_noisy), mode="imag")
    plot_stfft(sampling_frequency, hop_size, axs[1, 2], np.squeeze(sx_pred), mode="real")
    plot_stfft(sampling_frequency, hop_size, axs[2, 2], np.squeeze(sx_pred), mode="imag")

    axs[0, 0].set_title("Clean Signal")
    axs[0, 1].set_title("Noisy Signal")
    axs[0, 2].set_title("Predicted Signal")

    fig.suptitle("Visualizaci\u00f3n de se\u00f1ales y sus STFFT (real e imaginaria)")

    plt.tight_layout()
    plt.show()
