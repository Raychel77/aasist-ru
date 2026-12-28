"""Подготовка входа, поиск локальных срабатываний и отчёт приложения."""
import base64
import io
from html import escape

import numpy as np
import soundfile as sf

import explain_ru as ex
from data_utils_ru import resample

REAL = "Естественная речь"
SYNTH = "Синтетическая речь"


def decode(data, sr):
    """Чтение в памяти, без общих временных имён для разных пользователей."""
    try:
        with sf.SoundFile(io.BytesIO(data)) as src:
            if src.samplerate < 1 or src.channels < 1:
                raise ValueError("Некорректный формат записи.")
            chunks = [block.mean(axis=1) for block in src.blocks(
                blocksize=65536, dtype="float32", always_2d=True)]
            rate = src.samplerate
    except (sf.LibsndfileError, RuntimeError) as err:
        raise ValueError("Не удалось прочитать аудио. Проверьте файл или сохраните его в WAV.") from err
    if not chunks:
        raise ValueError("В файле нет звуковых данных.")
    audio = resample(np.concatenate(chunks), rate, sr)
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) < 1e-6:
        raise ValueError("Запись содержит тишину или повреждённые отсчёты.")
    return np.ascontiguousarray(audio, dtype=np.float32)


def local_scan(audio, score_fn, sr, size, result, progress):
    """Дополнительные окна со сдвигом в секунду, включая конец записи."""
    last = max(0, len(audio) - size)
    starts = list(range(0, last, sr)) + [last]
    offset = result["time_offset"]
    values = {}
    for win in result["windows"]:
        start = round((win["start"] - offset) * sr)
        values[start] = win["p_synthetic"]
    missing = [s for s in starts if s not in values]
    for i in range(0, len(missing), 16):
        batch = missing[i:i + 16]
        scores, _ = score_fn(np.stack([audio[s:s + size] for s in batch]))
        values.update(zip(batch, map(float, scores)))
        progress(min(1.0, (i + len(batch)) / len(missing)), "Проверка перекрывающихся окон")
    windows = [{"start": s / sr + offset, "end": min(s + size, len(audio)) / sr + offset,
                "p_synthetic": values[s]} for s in sorted(values)]
    return windows


def intervals(result):
    regions = []
    for win in result["scan"]:
        if win["p_synthetic"] < result["threshold"]:
            continue
        if regions and win["start"] <= regions[-1]["end"]:
            region = regions[-1]
            region["end"] = max(region["end"], win["end"])
            region["p_synthetic"] = max(region["p_synthetic"], win["p_synthetic"])
        else:
            regions.append(win.copy())
    return regions


def percent(value):
    return f"{100 * value:.2f} %".replace(".", ",")


def seconds(value):
    return f"{value:.2f}".replace(".", ",")


def decision(result):
    return SYNTH if result["result"] == "SYNTHETIC" else REAL


def region_text(region):
    return (f"С {seconds(region['start'])} до {seconds(region['end'])} с"
            f" · максимум {percent(region['p_synthetic'])}")


def explanation(result):
    direction = 1 if result["result"] == "SYNTHETIC" else -1
    groups = ex.top_intervals(result["segments"], direction)
    if not groups:
        return "При заглушении отдельных фрагментов выраженного вклада в итоговый класс не выявлено."
    times = ", ".join(f"{seconds(g['start'])}-{seconds(g['end'])} с" for g in groups)
    return f"Наиболее заметный вклад в решение «{decision(result).lower()}» дали интервалы {times}."


def report_html(state):
    """Автономный отчёт с графиками и таблицей всех проверенных окон."""
    parts = ['<!doctype html><html lang="ru"><meta charset="utf-8">',
             '<meta name="viewport" content="width=device-width, initial-scale=1">',
             '<title>Анализ речи</title><style>body{font:16px/1.5 Arial,sans-serif;'
             'color:#182d38;max-width:850px;margin:36px auto;padding:0 20px;overflow-wrap:anywhere}'
             'h2{border-top:2px solid #197468;padding-top:16px}th,td{text-align:left;'
             'padding:6px;border-bottom:1px solid #ccd7de}table,img{width:100%;border-collapse:collapse}'
             'img,tr{break-inside:avoid}h2,h3{break-after:avoid}</style>',
             '<h1>Анализ русской речи</h1>', f"<p>{escape(state['name'])} · {state['date']}</p>",
             f"<p>Режим: {escape(state['mode'])}. Длительность после обработки: "
             f"{seconds(state['duration'])} с. Устройство: {state['device']}.</p>"]
    if state.get("region"):
        a, b = state["region"]
        parts.append(f"<p>Контрольная вставка с {seconds(a)} до {seconds(b)} с.</p>")
    for r in state["results"]:
        parts += [f"<h2>{escape(r['model'])} · {decision(r)}</h2>",
                  f"<p>Оценка синтеза: {percent(r['p_synthetic'])}. Естественная речь: "
                  f"{percent(r['p_real'])}. Порог: {percent(r['threshold'])}. "
                  f"Время анализа: {seconds(r['elapsed'])} с.</p>",
                  "<p>Решение по файлу рассчитывается по среднему значению основных окон. "
                  "Перекрывающиеся окна используются для дополнительной проверки.</p>"]
        if r.get("check"):
            parts.append(f"<p>{escape(r['check'])}</p>")
        parts.append("<h3>Участки для проверки</h3>")
        marked = intervals(r)
        if marked:
            parts.extend(f"<p>{region_text(region)}</p>" for region in marked)
        else:
            parts.append("<p>Окон с оценкой синтеза на уровне порога или выше нет.</p>")
        if r["covered_sec"] < r["duration_sec"]:
            parts.append("<p>Короткий остаток в конце учтён только в дополнительной проверке.</p>")
        if "segments" in r:
            parts.append(f"<p>{explanation(r)} Охват объяснения: {seconds(r['explained_sec'])} с.</p>")
            for fig in r["plots"]:
                parts.append('<img alt="График влияния" src="data:image/png;base64,'
                             + base64.b64encode(fig).decode('ascii') + '">')
        parts.append("<h3>Основные и дополнительные окна</h3><table><thead><tr>"
                     "<th>Начало, с</th><th>Конец, с</th><th>Синтез</th><th>Входит в среднее</th>"
                     "</tr></thead><tbody>")
        starts = {w["start"] for w in r["windows"]}
        for win in r["scan"]:
            included = "Да" if win["start"] in starts else "Нет"
            parts.append(f"<tr><td>{seconds(win['start'])}</td><td>{seconds(win['end'])}</td>"
                         f"<td>{percent(win['p_synthetic'])}</td><td>{included}</td></tr>")
        parts.append("</tbody></table>")
    parts.append("<p>Оценки модели зависят от голоса и качества звука. Границы окон "
                 "показывают область для проверки. Они не устанавливают факт и границы монтажа.</p></html>")
    return "".join(parts).encode("utf-8")
