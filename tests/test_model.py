import numpy as np

from src.data.model import load_model
from src.data.stfft import stfft, get_phase, inverse_stfft

from src.utils.parameters import load_params
from src.utils.preprocessing import normalize_spectrogram

from src.visualizations.stfft import visualize_signal_comparison


def test_model():
    model = load_model("data/processed/models/best_model.keras")

    clean_signal = np.load("data/processed/signals/test/clean_signals.npy")[1]
    noisy_signal = np.load("data/processed/signals/test/noisy_signals.npy")[1]

    stfft_params = load_params("stfft_params.yaml")

    sx_clean = stfft(clean_signal, **stfft_params)
    sx_noisy = stfft(noisy_signal, **stfft_params)

    noisy_phase = get_phase(sx_noisy).astype(np.float32)

    noisy_mag = abs(sx_noisy).astype(np.float32)
    noisy_mag = noisy_mag[None, ..., np.newaxis]
    noisy_mag = normalize_spectrogram(noisy_mag)

    clean_phase = get_phase(sx_clean).astype(np.float32)

    clean_mag = abs(sx_clean).astype(np.float32)
    clean_mag = normalize_spectrogram(clean_mag)

    print(clean_mag.shape)
    print(noisy_mag.shape)
    print(noisy_phase.shape)

    stft_clean = model.predict(noisy_mag)
    stft_clean = np.squeeze(stft_clean)
    clean_signal_model = inverse_stfft(
        magnitude=stft_clean, phase=clean_phase, **stfft_params
    )

    clean_clean = inverse_stfft(magnitude=clean_mag, phase=clean_phase, **stfft_params)

    visualize_signal_comparison(
        clean_signal_model,
        clean_clean,
        stft_clean,
        sx_clean,
    )


def test_plot_stft() -> None:

    sx_clean = np.load("data/processed/signals/test/sx_clean.npy")
    sx_noisy = np.load("data/processed/signals/test/sx_noisy.npy")
    clean_signals = np.load("data/processed/signals/test/clean_signals.npy")
    noisy_signals = np.load("data/processed/signals/test/noisy_signals.npy")

    stfft_params = load_params("stfft_params.yaml")

    sx_clean_inverse = inverse_stfft(sx=sx_clean[0], **stfft_params)
    sx_noisy_inverse = inverse_stfft(sx=sx_noisy[0], **stfft_params)

    sx_clean_inverse = sx_clean_inverse[: len(clean_signals[0])]
    sx_noisy_inverse = sx_noisy_inverse[: len(noisy_signals[0])]

    visualize_signal_comparison(
        sx_clean_inverse,
        sx_noisy_inverse,
        sx_clean[0],
        sx_noisy[0],
    )


def main() -> None:
    pass


if __name__ == "__main__":
    main()
