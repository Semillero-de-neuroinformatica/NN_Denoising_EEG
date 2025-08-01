import numpy as np

np.random.seed(42)


def create_signals(
    sampling_frequency: float,
    duration: float,
    fundamental_freq: float,
    num_terms: int,
    coeff_range: tuple[float, float],
    noise_mean: float = 0.0,
    noise_std: float = 0.0,
    random_seed: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Genera una señal como serie de Fourier truncada
    (suma de senos y cosenos) y su versión con ruido gaussiano.
    """
    if random_seed is not None:
        np.random.seed(random_seed)

    time = np.linspace(0, duration, int(
        sampling_frequency * duration), endpoint=False)

    a0 = np.random.uniform(coeff_range[0], coeff_range[1])
    signal = (a0 / 2) * np.ones_like(time)

    for n in range(1, num_terms + 1):
        an = np.random.uniform(coeff_range[0], coeff_range[1])
        # bn = np.random.uniform(coeff_range[0], coeff_range[1])
        signal += an * np.cos(2 * np.pi * n *
                              np.random.uniform(1.0, 60.0) * time)
        # signal += bn * np.sin(2 * np.pi * n *
        #                       np.random.uniform(1.0, 60.0) * time)

    noise = np.random.normal(loc=noise_mean, scale=noise_std, size=time.shape)
    noisy_signal = signal + np.random.uniform(0, 1) * noise

    return signal, noisy_signal


def main() -> None:
    pass


if __name__ == "__main__":
    main()
