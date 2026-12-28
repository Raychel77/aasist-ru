"""Подготовка звука для анализа речи."""
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

PROJECT_ROOT = Path(__file__).resolve().parent
TARGET_SR = 16000
NB_SAMP = 64600
AUDIO_EXTENSIONS = {".wav", ".flac", ".mp3", ".ogg"}


def resolve_path(path) -> Path:
    """Относительные пути отсчитываются от корня проекта."""
    p = Path(str(path))
    return p if p.is_absolute() else PROJECT_ROOT / p


def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return audio
    g = np.gcd(int(sr_in), int(sr_out))
    return resample_poly(audio, sr_out // g, sr_in // g).astype(np.float32)


def trim_silence(audio: np.ndarray, sr: int = TARGET_SR,
                 top_db: float = 40.0, frame_ms: float = 25.0) -> np.ndarray:
    """Простая обрезка тишины по краям по энергии кадров.

    Нужна, чтобы модель не училась различать классы по длине пауз
    (у TTS и у записей Common Voice тишина по краям разная).
    """
    frame = max(1, int(sr * frame_ms / 1000))
    n_frames = len(audio) // frame
    if n_frames < 2:
        return audio
    frames = audio[: n_frames * frame].reshape(n_frames, frame)
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms / (rms.max() + 1e-12))
    voiced = np.where(db > -top_db)[0]
    if len(voiced) == 0:
        return audio
    start, end = voiced[0] * frame, (voiced[-1] + 1) * frame
    return audio[start:end]


def normalize_loudness(audio: np.ndarray, sr: int = TARGET_SR,
                       target_dbfs: float = -23.0, top_db: float = 40.0,
                       frame_ms: float = 25.0, hop_ms: float = 10.0,
                       peak_max: float = 0.99) -> np.ndarray:
    """Приводит громкость речи к target_dbfs.

    Громкость считается только по «речевым» кадрам (не тише top_db от
    самого громкого кадра), поэтому паузы не влияют на результат.
    Если после усиления пик превышает peak_max, сигнал ослабляется,
    чтобы не было клиппинга (тогда громкость будет чуть ниже target_dbfs).

    Нужна, чтобы модель не училась различать классы по громкости
    (синтетика в датасете в среднем громче записей Common Voice).
    """
    if len(audio) == 0:
        return audio
    frame = max(1, int(sr * frame_ms / 1000))
    hop = max(1, int(sr * hop_ms / 1000))
    x = audio.astype(np.float64)
    if len(x) < frame:
        frames = np.pad(x, (0, frame - len(x)))[None, :]
    else:
        n = 1 + (len(x) - frame) // hop
        frames = x[np.arange(frame)[None, :] + hop * np.arange(n)[:, None]]
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-10)
    if rms.max() < 1e-5:          # практически тишина - не усиливаем шум
        return audio
    db = 20 * np.log10(rms)
    voiced = (db - db.max()) > -top_db
    active_db = 10 * np.log10(np.mean(rms[voiced] ** 2) + 1e-10)
    y = x * 10 ** ((target_dbfs - active_db) / 20)
    peak = np.max(np.abs(y))
    if peak > peak_max:
        y = y * (peak_max / peak)
    return y.astype(np.float32)


def fix_length_eval(x: np.ndarray, max_len: int = NB_SAMP) -> np.ndarray:
    """Воспроизводимое приведение длины (как pad() в оригинальном AASIST):
    длинный файл - берём начало, короткий - повторяем по кругу."""
    if len(x) == 0:
        return np.zeros(max_len, dtype=np.float32)
    if len(x) >= max_len:
        return x[:max_len]
    reps = int(np.ceil(max_len / len(x)))
    return np.tile(x, reps)[:max_len]
