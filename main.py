import numpy as np
from tkinter.filedialog import askopenfilename
import tensorflow as tf
import mlflow

from src.cli.arg_parser import *
from src.utils.logger import get_logger
from src.utils.parameters import load_params
from src.utils.metrics import calculate_average_snrs

from src.data.preprocessing import preprocessing, auto_preprocessing
from src.data.synthetic_data.signals_database import create_database, create_database_eeg
from src.data.stfft import inverse_stfft, get_phase
from src.data.model import load_model

from src.training.model_training import train_model
from src.data.data_loader import load_data

from src.visualizations.stfft import visualize_signal_comparison

from src.utils.metrics import ssim

logger = get_logger(__name__)
PATHS = load_params("paths.yaml")


def preprocess() -> None:
    args = parse_preprocess_args()
    preprocessing(args.dataset_path, args.subject, args.session)


def auto_preprocess() -> None:
    args = parse_auto_preprocess_args()
    auto_preprocessing(args.dataset_path)


def signals() -> None:
    args = parse_signals_args()
    signal_params = load_params("signal_params.yaml")
    if "max_gain_eog" in signal_params:
        del signal_params["max_gain_eog"]
    if "max_gain_emg" in signal_params:
        del signal_params["max_gain_emg"]
    stfft_params = load_params("stfft_params.yaml")
    paths = load_params("paths.yaml")

    dataset_sizes = {
        paths["subfolders"][0]: args.len_train,
        paths["subfolders"][1]: args.len_test,
        paths["subfolders"][2]: args.len_val,
    }

    logger.info("Creating signals and applying STFFT...")

    create_database(paths, signal_params, stfft_params, dataset_sizes)

def eeg_signals() -> None:
    signal_params = load_params("signal_params.yaml")
    stfft_params = load_params("stfft_params.yaml")
    paths = load_params("paths.yaml")
    logger.info("Creating signals and applying STFFT...")

    create_database_eeg(paths, signal_params, stfft_params)


def use_model() -> None:
    # ----  Carga de parámetros y configuración ----
    fs = load_params("stfft_params.yaml")["sampling_frequency"]
    hop_size = load_params("stfft_params.yaml")["hop_size"]
    window_size = load_params("stfft_params.yaml")["window_size"]
    # ---- Carga modelo y datos ----
    model_params = load_params("model.yaml")
    # mlflow_params = load_params("model.yaml")
    model_real = load_model(model_params["model_path"]["real"])
    model_imag = load_model(model_params["model_path"]["imag"])
    # model_real = mlflow.pyfunc.load_model(model_params["mlflow_uris"]["real_uri"])
    # model_imag = mlflow.pyfunc.load_model(model_params["mlflow_uris"]["imag_uri"])
    stfft_params = load_params("stfft_params.yaml")

    data = load_data(PATHS["database_path"], PATHS["subfolders"])
    clean_test, noisy_test = data["test"]

    # Seleccionamos la señal de prueba
    stft_noisy_test = noisy_test[0]
    stft_clean_test = clean_test[0]

    stft_noisy_test = np.expand_dims(stft_noisy_test, axis=0)  # (1, 33, 268)
    stft_noisy_test = np.expand_dims(stft_noisy_test, axis=-1)  # (1, 33, 268, 1)

    real_stft = model_real.predict(stft_noisy_test)
    imag_stft = model_imag.predict(stft_noisy_test)

    real_stft = np.squeeze(real_stft)  # Esto lo deja en (33, 268)
    imag_stft = np.squeeze(imag_stft)  # Esto lo deja en (33, 268)

    

    stft = real_stft + 1j * np.imag(stft_clean_test)

    # ---- Reconstrucción con ISTFT ----
    recon_pred = inverse_stfft(sx=stft, **stfft_params)
    recon_clean = inverse_stfft(sx=stft_clean_test, **stfft_params)
    stft_noisy_test = np.squeeze(stft_noisy_test)  # Esto lo deja en (33, 268)
    recon_noisy = inverse_stfft(sx=stft_noisy_test, **stfft_params)

    # ---- Métricas y visualización ----
    logger.info("Calculando SSIM...")
    logger.info(f"STFFT diferencia estructural con la señal contaminada")
    # Expand dims and convert to tensor for SSIM
    real_stft_tf = tf.convert_to_tensor(np.expand_dims(real_stft, axis=-1), dtype=tf.float32)
    imag_stft_tf = tf.convert_to_tensor(np.expand_dims(imag_stft, axis=-1), dtype=tf.float32)
    stft_noisy_real_tf = tf.convert_to_tensor(np.expand_dims(np.real(stft_noisy_test), axis=-1), dtype=tf.float32)
    stft_noisy_imag_tf = tf.convert_to_tensor(np.expand_dims(np.imag(stft_noisy_test), axis=-1), dtype=tf.float32)
    stft_clean_real_tf = tf.convert_to_tensor(np.expand_dims(np.real(stft_clean_test), axis=-1), dtype=tf.float32)
    stft_clean_imag_tf = tf.convert_to_tensor(np.expand_dims(np.imag(stft_clean_test), axis=-1), dtype=tf.float32)

    ssim_value = ssim(real_stft_tf, stft_noisy_real_tf)
    logger.info(f"Real: {ssim_value.numpy()}")
    ssim_value = ssim(imag_stft_tf, stft_noisy_imag_tf)
    logger.info(f"Imag: {ssim_value.numpy()}")
    logger.info(f"SSIM diferencia estructural con la señal limpia")
    ssim_value = ssim(real_stft_tf, stft_clean_real_tf)
    logger.info(f"Real: {ssim_value.numpy()}")
    ssim_value = ssim(imag_stft_tf, stft_clean_imag_tf)
    logger.info(f"Imag: {ssim_value.numpy()}")
    logger.info("Diferencia estructural entre el ruido y la STFFT limpia ")
    ssim_value = ssim(stft_noisy_real_tf, stft_clean_real_tf)
    logger.info(f"Real: {ssim_value.numpy()}")
    ssim_value = ssim(stft_noisy_imag_tf, stft_clean_imag_tf)
    logger.info(f"Imag: {ssim_value.numpy()}")
    logger.info("Visualizando señales y STFFT...")


    visualize_signal_comparison(
        sampling_frequency=fs,
        hop_size=hop_size,
        clean_signal=recon_clean,
        pred_signal=recon_pred,
        noisy_signal=recon_noisy,
        sx_pred=stft,
        sx_clean=stft_clean_test,
        sx_noisy=stft_noisy_test,
    )


def configure_gpu():
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)

            tf.config.experimental.set_virtual_device_configuration(
                gpus[0],
                [tf.config.experimental.VirtualDeviceConfiguration(memory_limit=1024)]  # 2GB limit,
            )

            print(f"[GPU] Memory growth habilitado y límite aplicado: {gpus}")
        except RuntimeError as e:
            print(f"[GPU] Error al configurar GPUs: {e}")


def main() -> None:
    # signals()
    # eeg_signals()
    # calculate_average_snrs(PATHS["database_path"])
    configure_gpu()
    train_model()
    # train_kfold()
    use_model()
    pass


if __name__ == "__main__":
    main()
