"""Локальный детектор русской речи. Запуск через Start_Analiz.bat."""
import hashlib
import io
import time
from datetime import datetime
from pathlib import Path
from threading import RLock

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
import streamlit as st

import explain_ru as ex
from data_utils_ru import AUDIO_EXTENSIONS, resolve_path
from detector_ru import (decision, decode, explanation,
                         intervals, local_scan, percent, region_text, report_html, seconds)
from model_utils_ru import build_model, get_device, load_config, load_weights

st.set_page_config(page_title="Анализ речи · AASIST", layout="wide",
                   initial_sidebar_state="collapsed", menu_items={})
cfg = load_config()
sr = cfg["sample_rate"]
size = cfg["nb_samp"]
norm = cfg["loudness_norm_dbfs"]
trim = cfg["trim_silence"]
ADAPTED = "Дообученная AASIST"
BASE = "Исходная AASIST"
MODELS = {ADAPTED: (cfg["best_model_path"], cfg["threshold"]),
          BASE: (cfg["pretrained_path"], cfg["pretrained_threshold"])}
QUICK, DETAIL, CONTROL = "Обычный анализ", "Расширенный анализ", "Проверка вставки"
BOTH = "Сравнить обе модели"


@st.cache_resource
def model_for(path, stamp):
    device = get_device()
    model = build_model(cfg["model_config"], device)
    load_weights(model, path, device)
    model.eval()
    return ex.make_score_fn(model, device), device.type.upper()


@st.cache_resource
def plot_lock():
    return RLock()


def wav(data):
    buf = io.BytesIO()
    sf.write(buf, data, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def plot_bytes(fig):
    buf = io.BytesIO()
    try:
        fig.savefig(buf, format="png", dpi=125, facecolor="white", bbox_inches="tight")
        return buf.getvalue()
    finally:
        plt.close(fig)


def plots_for(result, audio, region):
    with plot_lock(), plt.rc_context({"font.family": "DejaVu Sans"}):
        return [plot_bytes(ex.plot_explanation(result, audio, sr, region)),
                plot_bytes(ex.plot_bands(result))]


def uploaded_audio(container, title, key):
    upload = container.file_uploader(title, type=sorted(ext[1:] for ext in AUDIO_EXTENSIONS),
                                     key=key, help="Запись обрабатывается в оперативной памяти.")
    if upload is None:
        return None
    data = upload.getvalue()
    suffix = Path(upload.name).suffix[1:].lower()
    container.audio(data, format="audio/" + ("mpeg" if suffix == "mp3" else suffix))
    return Path(upload.name).name, data


def get_source(mode):
    if mode == CONTROL:
        st.write("Загрузите основную запись и фрагмент для вставки. Программа сравнит оценки до и после монтажа.")
        left, right = st.columns(2)
        original = uploaded_audio(left, "Основная запись", "original")
        fragment = uploaded_audio(right, "Фрагмент для вставки", "insert")
        pct = st.slider("Позиция вставки в исходной записи", 0, 100, 50, 5, format="%d %%")
        if original is None or fragment is None:
            st.stop()
        return f"{original[0]} + {fragment[0]}", original[1], fragment[1], pct

    source = st.radio("Источник записи", ["Загрузить файл", "Микрофон"],
                      horizontal=True, label_visibility="collapsed", key="source")
    if source == "Микрофон":
        upload = st.audio_input("Запишите фразу и остановите запись", sample_rate=sr)
        if upload is None:
            st.stop()
        return "Запись с микрофона.wav", upload.getvalue(), None, None
    recording = uploaded_audio(st, "Выберите аудиозапись", "recording")
    if recording is None:
        st.stop()
    return recording[0], recording[1], None, None


def prepare(data):
    audio, offset = ex.preprocess(decode(data, sr), sr, trim, norm)
    if len(audio) < sr // 2 or not np.isfinite(audio).all():
        raise ValueError("Нужна запись с речью длительностью хотя бы 0,5 с после удаления тишины.")
    return audio, offset


def analyze(name, data, insert, position, mode, selections):
    audio, offset = prepare(data)
    original, region = None, None
    if insert is not None:
        original = audio
        synth, _ = prepare(insert)
        audio, region = ex.splice(original, synth, sr, at_sec=len(original) / sr * position / 100)
        offset = 0.0
    state = {"name": name, "date": datetime.now().strftime("%d.%m.%Y %H:%M"),
             "duration": len(audio) / sr, "mode": mode, "region": region, "results": []}
    if region:
        state["mixed"] = wav(audio)
    bar = st.progress(0.0, text="Загрузка модели")
    try:
        for index, (model_name, threshold) in enumerate(selections):
            path = resolve_path(MODELS[model_name][0])
            if not path.is_file():
                raise ValueError(f"Файл весов {path.name} отсутствует. Проверьте комплект приложения.")
            score_fn, state["device"] = model_for(str(path), path.stat().st_mtime_ns)
            start = time.perf_counter()
            def progress(frac, message):
                bar.progress((index + frac) / len(selections), text=f"{model_name} · {message}")

            progress(0.0, "Оценка записи")
            if mode == QUICK:
                result = ex.classify(audio, score_fn, sr, size, threshold, offset)
            else:
                result = ex.analyze(audio, score_fn, sr, size, threshold, norm, time_offset=offset,
                                    progress=lambda f, msg: progress(.75 * f, msg))
            result["model"] = model_name
            result["scan"] = local_scan(audio, score_fn, sr, size, result,
                                        lambda f, msg: progress(.75 + .25 * f, msg))
            result["elapsed"] = time.perf_counter() - start
            if region:
                check = ex.splice_score(result, region)
                clean = ex.classify(original, score_fn, sr, size, threshold)
                result["check"] = (
                    f"Без вставки: {decision(clean).lower()} ({percent(clean['p_synthetic'])} синтеза). "
                    f"Вставка занимает {percent(check['share_duration'])} исследованного времени. "
                    f"На пересекающиеся с ней участки приходится {percent(check['share_influence'])} "
                    "суммарного положительного влияния в сторону синтеза.")
                if region[0] >= result["explained_sec"]:
                    result["check"] = (
                        f"Без вставки: {decision(clean).lower()} ({percent(clean['p_synthetic'])} синтеза). "
                        "Вставка за пределами графика влияния. См. оценки по времени.")
                elif clean["result"] == "SYNTHETIC":
                    result["check"] += " Модель пометила саму исходную запись как синтез. Для контроля выберите другую исходную запись."
                elif check["hit"]:
                    result["check"] += " Влияние на участке вставки выше его доли по времени."
                else:
                    result["check"] += " Повышенного влияния в области вставки не выявлено."
            if mode != QUICK:
                progress(.99, "Построение графиков")
                result["plots"] = plots_for(result, audio, region)
            state["results"].append(result)
    finally:
        bar.empty()
    return state


def show_details(result):
    marked = intervals(result)
    if marked:
        if result["result"] == "REAL":
            st.warning("Общая оценка ниже порога, но в отдельных окнах есть признаки синтеза.")
        st.markdown("#### Участки для проверки")
        for interval in marked[:5]:
            st.write(region_text(interval))
        if len(marked) > 5:
            st.caption("Все интервалы доступны в отчёте.")
        st.caption("Соседние и пересекающиеся срабатывания объединены. Границы окон приблизительны.")
    else:
        st.success("Во всех проверенных окнах оценка синтеза ниже порога.")
    with st.expander("Оценки по времени", expanded=bool(marked) and result["n_windows"] > 1):
        starts = {w["start"] for w in result["windows"]}
        st.dataframe([{"Начало, с": round(w["start"], 2), "Конец, с": round(w["end"], 2),
                       "Оценка синтеза": percent(w["p_synthetic"]),
                       "Окно": "Основное" if w["start"] in starts else "Дополнительное",
                       "Достигнут порог": "Да" if w["p_synthetic"] >= result["threshold"] else "Нет"}
                      for w in result["scan"]], hide_index=True, width="stretch")
        st.caption("Среднее считается по основным окнам по 4,04 с. Дополнительные окна с шагом 1 с проверяют стыки и конец записи.")
        if result["duration_sec"] > result["covered_sec"]:
            st.caption("Короткий остаток в конце учтён только в дополнительной проверке.")
    if "plots" in result:
        st.markdown("#### Влияние участков записи")
        st.write(explanation(result))
        st.caption(f"Охват объяснения: {seconds(result['explained_sec'])} с после обрезки тишины. "
                   "Оранжевый цвет показывает вклад в синтез, синий в естественную речь.")
        st.image(result["plots"][0], width="stretch")
        with st.expander("Влияние частотных полос и метод проверки"):
            st.image(result["plots"][1], width="stretch")
            st.write("Программа по очереди заглушает 0,25 с звука или убирает полосу шириной 1 кГц. "
                     "Затем модель повторно оценивает сигнал. Разница лог-шансов показывает, как изменилось решение.")
            top = sorted(result["segments"], key=lambda s: -abs(s["influence"]))[:12]
            st.dataframe([{"Интервал, с": f"{seconds(s['start'])}-{seconds(s['end'])}",
                           "Вклад в лог-шансах": round(s["influence"], 3),
                           "Изменение оценки, п. п.": round(100 * s["dp"], 2)} for s in top],
                         hide_index=True, width="stretch")


def show_result(state):
    st.subheader("Результат анализа")
    if state["region"]:
        start, end = state["region"]
        st.audio(state["mixed"], format="audio/wav")
        st.caption(f"Контрольная вставка с {seconds(start)} до {seconds(end)} с в собранной записи.")
    results = state["results"]
    for col, result in zip(st.columns(len(results)), results):
        with col.container(border=True):
            st.caption(result["model"])
            st.markdown(f"### {decision(result)}")
            first, second = st.columns(2)
            first.metric("Оценка синтеза", percent(result["p_synthetic"]))
            second.metric("Естественная речь", percent(result["p_real"]))
            st.progress(result["p_synthetic"])
            st.caption(f"Порог синтеза {percent(result['threshold'])} · Анализ {seconds(result['elapsed'])} с")
            if "check" in result:
                st.write(result["check"])
    st.caption(f"После обработки {seconds(state['duration'])} с · {state['device']} · "
               "Решение определяется порогом синтеза. Оценки модели требуют проверки на слух.")
    if len(results) == 1:
        show_details(results[0])
    else:
        if results[0]["result"] != results[1]["result"]:
            st.info("Решения моделей различаются. У каждой модели свой порог. Сопоставьте оценку с порогом в её карточке.")
        for tab, result in zip(st.tabs([r["model"] for r in results]), results):
            with tab:
                show_details(result)
    st.download_button("Скачать отчёт", report_html(state), "Analiz_rechi.html",
                       mime="text/html", icon=":material/download:", on_click="ignore",
                       help="Автономная страница с результатами. Её можно распечатать или сохранить в PDF.")


st.markdown("""
<style>
.stMainBlockContainer {max-width: 1030px; padding-top: 3.9rem; padding-bottom: 4rem;}
[data-testid="stHeader"] {height: 2.8rem;}
[data-testid="stMainMenuButton"] {
width:auto;min-width:5rem;gap:6px;padding:4px 11px;border-radius:20px;
border:1px solid light-dark(#cddbe3,#334958);background:light-dark(#fff,#192937);}
[data-testid="stMainMenuButton"]::before {content:"Тема";font-size:14px;font-weight:600;}
[data-testid="stThemeSwitcher"] [role="menuitemradio"] {font-size:0;}
[data-testid="stThemeSwitcher"] [role="menuitemradio"]::after {font-size:13px;}
[data-testid="stMainMenuItem-theme-System"]::after {content:"Авто";}
[data-testid="stMainMenuItem-theme-Light"]::after {content:"Светлая";}
[data-testid="stMainMenuItem-theme-Dark"]::after {content:"Тёмная";}
[data-testid="stImage"] img {border-radius:12px;}
[data-testid="stApp"][data-dark-plots] [data-testid="stImage"] img {
filter:invert(1) hue-rotate(180deg) contrast(.86) brightness(1.13);}
@media print {[data-testid="stApp"] [data-testid="stImage"] img {filter:none!important;}}
[data-testid="stVerticalBlockBorderWrapper"] {border-radius:18px;}
[data-testid="stButton"] button[kind="primary"] {background:#08766d;border-color:#08766d;
color:#fff;min-height:46px;font-weight:600;border-radius:10px;}
[data-testid="stButton"] button[kind="primary"]:hover {background:#055850;}
[data-testid="stProgress"] [role="progressbar"] > div > div {background:#10978b;}
[data-testid="stFileUploaderDropzone"] button[kind="secondary"] > div {display:none;}
[data-testid="stFileUploaderDropzone"] button[kind="secondary"]::after {content:"Выбрать файл";}
[data-testid="stFileUploaderDropzoneInstructions"] > div {display:none;}
[data-testid="stFileUploaderDropzoneInstructions"]::after {content:"WAV, MP3, FLAC, OGG · до 200 МБ";font-size:14px;}
.brand {background:linear-gradient(115deg,#112e39,#114743);color:#fff;padding:27px 32px;border-radius:18px;
display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:12px;}
.brand strong {display:block;font:600 clamp(25px,4vw,36px)/1.2 sans-serif;letter-spacing:-1px;}
.brand small {display:block;color:#a6dad4;font-size:14px;margin-top:8px;}
.signal {display:flex;align-items:center;gap:4px;height:62px;}
.signal i {background:#68daca;width:4px;border-radius:4px;}
@media (max-width:680px){.brand{padding:22px 18px}.signal{display:none}.stMainBlockContainer{padding-top:2.9rem}}
</style>
""", unsafe_allow_html=True)
# Смена темы в меню браузера не вызывает перезапуск скрипта. Меняем только
# отображение графиков на экране, сохраняя исходные PNG для печати.
st.html("""
<script>
(() => {
    const app = document.querySelector('[data-testid="stApp"]');
    if (!app || app.analizPlotObserver) return;
    const sync = () => app.toggleAttribute("data-dark-plots", getComputedStyle(app).colorScheme === "dark");
    app.analizPlotObserver = new MutationObserver(sync);
    app.analizPlotObserver.observe(app, {attributes:true, attributeFilter:["class","style"]});
    sync();
})();
</script>
""", unsafe_allow_javascript=True)
bars = "".join(f'<i style="height:{h}px"></i>' for h in
               [7,11,22,12,30,44,21,15,34,60,44,29,13,22,40,52,21,11,23,15,8,5])
st.markdown('<div class="brand"><div><strong>Анализ речи</strong>'
            '<small>Обнаружение синтетической русской речи · AASIST</small></div>'
            f'<div class="signal" aria-hidden="true">{bars}</div></div>', unsafe_allow_html=True)

mode = st.radio("Режим работы", [QUICK, DETAIL, CONTROL], horizontal=True, label_visibility="collapsed")
if mode == DETAIL:
    st.caption("Оценки по времени, спектрограмма и вклад частотных полос. Подробное объяснение охватывает первые окна записи, примерно 30 секунд.")
with st.container(border=True):
    name, data, insert, position = get_source(mode)
    model_choice = st.selectbox("Модель", [ADAPTED, BASE, BOTH], key="model_choice")
    choices = list(MODELS) if model_choice == BOTH else [model_choice]
    selections = []
    with st.expander("Пороги классификации"):
        for choice in choices:
            default = MODELS[choice][1]
            threshold = st.number_input(choice, 0.0001, 0.9999, default, step=0.0001,
                                        format="%.4f", key="threshold_" + choice)
            st.caption(f"Порог по валидационной выборке: {default:.4f}".replace(".", ","))
            selections.append((choice, threshold))
    submitted = st.button("Собрать запись и проверить" if mode == CONTROL else "Анализировать",
                          type="primary", width="stretch", icon=":material/graphic_eq:")
signature = (mode, tuple(selections), name, hashlib.sha256(data).digest(), position,
             hashlib.sha256(insert).digest() if insert else None)
if submitted or st.session_state.get("signature") != signature:
    st.session_state.pop("analysis", None)
if submitted:
    try:
        st.session_state["analysis"] = analyze(name, data, insert, position, mode, selections)
        st.session_state["signature"] = signature
    except (ValueError, RuntimeError, OSError, MemoryError) as err:
        st.error(f"Не удалось выполнить анализ. {err}")
if "analysis" in st.session_state:
    show_result(st.session_state["analysis"])
