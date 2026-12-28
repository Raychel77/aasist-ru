"""Оценка синтеза, проверка вставок и построение графиков влияния."""
import numpy as np
from scipy.signal import butter, sosfiltfilt

from data_utils_ru import (NB_SAMP, TARGET_SR, fix_length_eval,
                           normalize_loudness, trim_silence)

# --- Параметры объяснения (менять осознанно и указывать в отчёте) ---------
SEG_SEC = 0.25                    # длина закрываемого участка по времени
BANDS_HZ = [(i * 1000, (i + 1) * 1000) for i in range(8)]   # 0-8 кГц по 1 кГц
MAX_EXPLAIN_SEC = 30.0            # длиннее - объясняются только первые 30 с
STRONG_LOGODDS = 0.5              # влияние участка, которое считаем заметным
TOP_SHARE = 0.35                  # участок «главный», если ≥ 35 % от максимума

# Цвета графиков: оранжевый - к SYNTHETIC, синий - к REAL, серый - середина
COLOR_SYN = "#eb6834"
COLOR_REAL = "#2a78d6"
COLOR_MID = "#f0efec"
COLOR_TEXT = "#52514e"


# ---------------------------------------------------------------------------
# Оценка модели
# ---------------------------------------------------------------------------
def make_score_fn(model, device, batch_size: int = 16):
    """Возвращает функцию: массив (N, 64600) -> (P(SYNTHETIC), лог-шансы).

    Для объяснения используется float32 без mixed precision: разница между
    закрытым и исходным участком бывает небольшой, а bf16 добавляет шум.
    """
    import torch

    @torch.no_grad()
    def score(batch: np.ndarray):
        model.eval()
        p_all, s_all = [], []
        for i in range(0, len(batch), batch_size):
            x = torch.from_numpy(
                np.ascontiguousarray(batch[i:i + batch_size], dtype=np.float32)
            ).to(device)
            _, logits = model(x)
            logits = logits.float()
            # индекс 0 = SYNTHETIC (spoof), 1 = REAL (bonafide)
            p_all.append(torch.softmax(logits, dim=1)[:, 0].cpu().numpy())
            s_all.append((logits[:, 0] - logits[:, 1]).cpu().numpy())
        return np.concatenate(p_all), np.concatenate(s_all)

    return score


# ---------------------------------------------------------------------------
# Предобработка + смещение после обрезки тишины
# ---------------------------------------------------------------------------
def preprocess(audio: np.ndarray, sr: int, trim: bool, norm_dbfs):
    """Возвращает (обработанный сигнал, смещение начала в исходной записи, с)."""
    offset = 0
    if trim:
        trimmed = trim_silence(audio, sr)
        offset = _find_offset(audio, trimmed)
        audio = trimmed
    if norm_dbfs is not None:
        audio = normalize_loudness(audio, sr, norm_dbfs)
    return audio, offset / sr


def _find_offset(full: np.ndarray, part: np.ndarray, frame: int = 400) -> int:
    """trim_silence режет по границам кадров 25 мс (400 отсчётов при 16 кГц).
    Ищем, с какого кадра начинается обрезанный фрагмент."""
    if len(part) == len(full):
        return 0
    for k in range(0, len(full) - len(part) + 1, frame):
        if np.array_equal(full[k:k + min(len(part), frame)],
                          part[:min(len(part), frame)]):
            return k
    return 0


def window_slices(n: int, nb_samp: int = NB_SAMP):
    """Основные окна. Остаток короче половины окна проверяется отдельно."""
    if n <= nb_samp:
        return [(0, n)]
    out = [(s, min(s + nb_samp, n)) for s in range(0, n, nb_samp)]
    if len(out) > 1 and (out[-1][1] - out[-1][0]) < nb_samp // 2:
        out = out[:-1]
    return out


def _windows_batch(audio, slices, nb_samp):
    return np.stack([fix_length_eval(audio[s:e], nb_samp) for s, e in slices])


# ---------------------------------------------------------------------------
# Частотные фильтры
# ---------------------------------------------------------------------------
def remove_band(audio: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    """Вырезает полосу [lo, hi] Гц фильтром Баттерворта (без сдвига фазы)."""
    nyq = sr / 2
    if lo <= 0:
        sos = butter(6, hi, btype="highpass", fs=sr, output="sos")
    elif hi >= nyq:
        sos = butter(6, lo, btype="lowpass", fs=sr, output="sos")
    else:
        sos = butter(6, [lo, hi], btype="bandstop", fs=sr, output="sos")
    return sosfiltfilt(sos, audio).astype(np.float32)


# ---------------------------------------------------------------------------
# Основной анализ
# ---------------------------------------------------------------------------
def classify(audio, score_fn, sr, nb_samp, threshold, time_offset=0.0):
    """Итог по неперекрывающимся окнам с тем же порогом в обоих режимах."""
    slices = window_slices(len(audio), nb_samp)
    windows = []
    for i in range(0, len(slices), 16):
        bounds = slices[i:i + 16]
        probs, logits = score_fn(_windows_batch(audio, bounds, nb_samp))
        for (start, end), prob, logit in zip(bounds, probs, logits):
            windows.append({"start": start / sr + time_offset, "end": end / sr + time_offset,
                            "p_synthetic": float(prob), "logodds": float(logit)})
    score = float(np.mean([w["p_synthetic"] for w in windows], dtype=np.float32))
    return {
        "p_synthetic": score, "p_real": 1.0 - score,
        "result": "SYNTHETIC" if score >= threshold else "REAL",
        "threshold": float(threshold), "n_windows": len(windows), "windows": windows,
        "covered_sec": slices[-1][1] / sr, "duration_sec": len(audio) / sr,
        "time_offset": time_offset,
    }


def analyze(audio: np.ndarray, score_fn, sr: int = TARGET_SR,
            nb_samp: int = NB_SAMP, threshold: float = 0.5,
            norm_dbfs=None, seg_sec: float = SEG_SEC,
            bands=BANDS_HZ, max_sec: float = MAX_EXPLAIN_SEC,
            time_offset: float = 0.0, progress=None) -> dict:
    """audio - уже обработанный сигнал (после preprocess()).

    progress(доля 0..1, текст) - необязательный обработчик для интерфейса.
    """
    def _p(x, msg):
        if progress is not None:
            progress(min(max(x, 0.0), 1.0), msg)

    slices = window_slices(len(audio), nb_samp)
    res = classify(audio, score_fn, sr, nb_samp, threshold, time_offset)
    base_p = [w["p_synthetic"] for w in res["windows"]]
    base_s = [w["logodds"] for w in res["windows"]]

    # --- окклюзия по времени: только окна в пределах max_sec -----------------
    max_n = int(max_sec * sr)
    ex_slices = [(s, e) for s, e in slices if s < max_n] or slices[:1]
    seg = max(1, int(seg_sec * sr))
    seg_rows, batch = [], []
    for w, (s, e) in enumerate(ex_slices):
        for a in range(s, e, seg):
            b = min(a + seg, e)
            masked = audio[s:e].copy()
            masked[a - s:b - s] = 0.0
            batch.append(fix_length_eval(masked, nb_samp))
            seg_rows.append((w, a, b))
    _p(0.05, "Окклюзия по времени")
    seg_p, seg_s = _score_chunked(score_fn, np.stack(batch),
                                  lambda f: _p(0.05 + 0.7 * f,
                                               "Окклюзия по времени"))
    segments = []
    for (w, a, b), p, s in zip(seg_rows, seg_p, seg_s):
        segments.append({
            "start": a / sr + time_offset, "end": b / sr + time_offset,
            "window": w,
            "influence": float(base_s[w] - s),           # лог-шансы
            "dp": float(base_p[w] - p),                  # изменение P(SYN)
        })

    # --- окклюзия по частотам: вся запись (первые max_sec) -------------------
    part = audio[:ex_slices[-1][1]]
    part_slices = window_slices(len(part), nb_samp)
    ref_p, ref_s = score_fn(_windows_batch(part, part_slices, nb_samp))
    band_rows = []
    for i, (lo, hi) in enumerate(bands):
        _p(0.75 + 0.25 * i / len(bands), "Окклюзия по частотам")
        x = remove_band(part, sr, lo, hi)
        if norm_dbfs is not None:
            x = normalize_loudness(x, sr, norm_dbfs)
        p, s = score_fn(_windows_batch(x, part_slices, nb_samp))
        band_rows.append({"lo": lo, "hi": hi,
                          "influence": float(ref_s.mean() - s.mean()),
                          "dp": float(ref_p.mean() - p.mean())})
    _p(1.0, "Готово")

    res.update({
        "segments": segments, "bands": band_rows,
        "explained_sec": ex_slices[-1][1] / sr,
        "seg_sec": seg_sec,
    })
    return res


def _score_chunked(score_fn, batch, on_progress, chunk: int = 32):
    ps, ss = [], []
    for i in range(0, len(batch), chunk):
        p, s = score_fn(batch[i:i + chunk])
        ps.append(p)
        ss.append(s)
        on_progress(min(1.0, (i + chunk) / len(batch)))
    return np.concatenate(ps), np.concatenate(ss)


# ---------------------------------------------------------------------------
def top_intervals(segments, direction: int, share: float = TOP_SHARE,
                  min_abs: float = STRONG_LOGODDS, limit: int = 3):
    """Объединяет соседние участки, которые толкали модель в сторону direction
    (+1 - SYNTHETIC, −1 - REAL), и возвращает самые сильные интервалы."""
    vals = np.array([direction * s["influence"] for s in segments])
    if len(vals) == 0 or vals.max() < min_abs:
        return []
    cut = max(min_abs, share * vals.max())
    groups, cur = [], None
    for seg, v in zip(segments, vals):
        if v >= cut:
            if cur and abs(seg["start"] - cur["end"]) < 1e-6:
                cur["end"] = seg["end"]
                cur["sum"] += v
            else:
                cur = {"start": seg["start"], "end": seg["end"], "sum": v}
                groups.append(cur)
        else:
            cur = None
    groups.sort(key=lambda g: -g["sum"])
    return sorted(groups[:limit], key=lambda g: g["start"])


# Проверка метода: вставка синтетического фрагмента в реальную запись
# ---------------------------------------------------------------------------
def splice(real: np.ndarray, synth: np.ndarray, sr: int = TARGET_SR,
           at_sec: float = None, fade_ms: float = 10.0):
    """Вставляет synth внутрь real (обе записи уже обработаны и выровнены
    по громкости). Края сглаживаются (fade 10 мс), чтобы сам стык не был
    заметным щелчком. Возвращает (сигнал, (начало, конец) вставки в с)."""
    if at_sec is None:
        at = len(real) // 2
    else:
        at = int(min(max(at_sec, 0), len(real) / sr) * sr)
    f = max(1, int(fade_ms * sr / 1000))
    ins = synth.copy()
    ramp = np.linspace(0, 1, f, dtype=np.float32)
    ins[:f] *= ramp
    ins[-f:] *= ramp[::-1]
    out = np.concatenate([real[:at], ins, real[at:]]).astype(np.float32)
    return out, (at / sr, (at + len(synth)) / sr)


def splice_score(res: dict, region) -> dict:
    """Какая доля «синтетического» влияния пришлась на вставку
    по сравнению с долей её длительности (на объяснённой части записи)."""
    a, b = region
    pos = np.array([max(s["influence"], 0.0) for s in res["segments"]])
    inside = np.array([(s["start"] < b) and (s["end"] > a)
                       for s in res["segments"]])
    total = pos.sum()
    share_infl = float(pos[inside].sum() / total) if total > 0 else 0.0
    explained = res["explained_sec"]
    share_dur = max(0.0, min(b, explained) - max(a, 0.0)) / explained
    return {"share_influence": share_infl, "share_duration": share_dur,
            "hit": share_infl > share_dur}


# ---------------------------------------------------------------------------
# Графики
# ---------------------------------------------------------------------------
def plot_explanation(res: dict, audio: np.ndarray, sr: int = TARGET_SR,
                     true_region=None):
    """Спектрограмма + полоса влияния участков + оценка по фрагментам."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    cmap = LinearSegmentedColormap.from_list(
        "real_syn", [COLOR_REAL, COLOR_MID, COLOR_SYN])
    t0 = res["time_offset"]
    t1 = t0 + res["explained_sec"]
    audio = audio[:round(res["explained_sec"] * sr)]

    fig, axes = plt.subplots(3, 1, figsize=(10, 6.4), sharex=True,
                             gridspec_kw={"height_ratios": [3, 0.7, 1.6]})
    for ax in axes:
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(colors=COLOR_TEXT, labelsize=9)

    # 1) спектрограмма
    ax = axes[0]
    ax.specgram(audio + 1e-9, NFFT=512, Fs=sr, noverlap=384, cmap="Greys",
                xextent=(t0, t1))
    ax.set_ylabel("Частота, Гц", color=COLOR_TEXT, fontsize=9)
    ax.set_ylim(0, sr / 2)
    ax.set_title("Спектрограмма обработанной записи", loc="left",
                 fontsize=10, color=COLOR_TEXT)

    # 2) влияние участков
    ax = axes[1]
    segs = res["segments"]
    vals = np.array([s["influence"] for s in segs])
    lim = max(np.abs(vals).max() if len(vals) else 0.0, STRONG_LOGODDS)
    norm = TwoSlopeNorm(vmin=-lim, vcenter=0.0, vmax=lim)
    for s, v in zip(segs, vals):
        ax.axvspan(s["start"], s["end"], color=cmap(norm(v)), lw=0)
    ax.set_yticks([])
    ax.set_ylabel("Влияние", color=COLOR_TEXT, fontsize=9, rotation=0,
                  ha="right", va="center")
    ax.set_title("Оранжевый цвет указывает на вклад в синтез, синий в естественную речь (шаг 0,25 с)",
                 loc="left", fontsize=9, color=COLOR_TEXT)

    # 3) P(SYNTHETIC) по фрагментам
    ax = axes[2]
    for w in res["windows"]:
        ax.plot([w["start"], w["end"]], [w["p_synthetic"]] * 2,
                color=COLOR_SYN if w["p_synthetic"] >= res["threshold"]
                else COLOR_REAL, lw=2, solid_capstyle="round")
    ax.axhline(res["threshold"], color=COLOR_TEXT, lw=1, ls="--")
    ax.text(t1, res["threshold"], f" порог {res['threshold']:.4f}",
            va="center", ha="left", fontsize=8, color=COLOR_TEXT)
    ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Оценка синтеза", color=COLOR_TEXT, fontsize=9)
    ax.set_xlabel("Время в исходном файле, с", color=COLOR_TEXT, fontsize=9)
    ax.set_title("Оценка по фрагментам ~4 с", loc="left", fontsize=9,
                 color=COLOR_TEXT)
    ax.grid(axis="y", color="#e4e3df", lw=0.6)
    ax.set_xlim(t0, t1)

    if true_region is not None:
        for ax in axes:
            ax.axvline(true_region[0], color="#0b0b0b", lw=1.2, ls=":")
            ax.axvline(true_region[1], color="#0b0b0b", lw=1.2, ls=":")
        axes[0].text(true_region[0], sr / 2, " вставка синтетики",
                     va="top", fontsize=8, color="#0b0b0b")
    fig.tight_layout()
    return fig


def plot_bands(res: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bands = res["bands"]
    labels = [f"{b['lo'] / 1000:g}-{b['hi'] / 1000:g} кГц" for b in bands]
    vals = [b["influence"] for b in bands]
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.barh(labels, vals, height=0.6,
            color=[COLOR_SYN if v >= 0 else COLOR_REAL for v in vals])
    ax.axvline(0, color=COLOR_TEXT, lw=0.8)
    ax.invert_yaxis()
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=COLOR_TEXT, labelsize=9)
    ax.set_xlabel("Влияние полосы в лог-шансах (справа вклад в синтез, слева в естественную речь)",
                  color=COLOR_TEXT, fontsize=9)
    ax.grid(axis="x", color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    return fig
