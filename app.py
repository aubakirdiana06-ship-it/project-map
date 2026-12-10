"""app.py — Streamlit-интерфейс: промпт и файлы -> сборка карты."""
import tempfile
from pathlib import Path

import streamlit as st

# --- подключение модулей (с заглушками, если модуль ещё не создан) -----------
try:
    from prompt_builder import build_prompt_ex, inspect_file
except ImportError:
    def build_prompt_ex(text, paths=None, use_ai=True):
        return {"prompt": f"Тема: {text}", "source": "stub", "warning": "prompt_builder.py не найден — заглушка."}

    def inspect_file(path):
        return {"name": Path(path).name, "kind": "unknown"}

try:
    from map_config import build_map_config_ex
except ImportError:
    build_map_config_ex = None

try:
    from map_builder import build_map, make_demo_gdf
except ImportError:
    build_map = make_demo_gdf = None

DATA_EXTS = {".geojson", ".json", ".zip", ".shp", ".gpkg", ".csv", ".tif", ".tiff"}
UPLOAD_TYPES = ["geojson", "zip", "csv", "tif", "txt", "md", "pdf", "docx"]

st.set_page_config(page_title="Генератор карт", page_icon="🗺️", layout="wide")
st.title("🗺️ Генератор карт")

st.session_state.setdefault("prompt_text", "")
st.session_state.setdefault("map_prompt", "")


def save_uploads(files) -> dict[str, Path]:
    folder = Path(st.session_state.setdefault("upload_dir", tempfile.mkdtemp(prefix="mapapp_")))
    saved = {}
    for f in files or []:
        p = folder / f.name
        p.write_bytes(f.getbuffer())
        saved[f.name] = p
    return saved


def summarize(path: Path | None) -> dict:
    if path is None:
        gdf = make_demo_gdf()
        cols = [c for c in gdf.columns if c != gdf.geometry.name]
        return {"kind": "vector", "columns": cols, "numeric_columns": ["value"], "text_columns": ["name", "zone"]}
    inf = inspect_file(path)
    return {
        "kind": inf.get("kind", ""),
        "columns": inf.get("columns", []),
        "numeric_columns": list(inf.get("numeric", {})),
        "text_columns": inf.get("text_cols", []),
    }


tab1, tab2 = st.tabs(["1. Промпт и файлы", "2. Сборка карты"])

# ------------------------------- Вкладка 1 -----------------------------------
with tab1:
    topic = st.text_area("Тема / задача карты", key="topic", height=100,
                         placeholder="Например: плотность населения по районам области")
    files = st.file_uploader("Файлы данных и документы", type=UPLOAD_TYPES,
                             accept_multiple_files=True, key="uploads")
    saved = save_uploads(files)
    st.session_state["saved_files"] = saved
    use_ai = st.checkbox("Использовать Gemini (если задан GEMINI_API_KEY)", value=True, key="use_ai")

    if st.button("Сгенерировать промпт"):
        with st.spinner("Собираю промпт…"):
            res = build_prompt_ex(topic, list(saved.values()), use_ai)
        st.session_state["prompt_text"] = res["prompt"]
        if res.get("warning"):
            st.warning(res["warning"])

    st.text_area("Сгенерированный промпт", key="prompt_text", height=320)

    if st.button("Передать во вкладку 2"):
        st.session_state["map_prompt"] = st.session_state.get("prompt_text", "")
        st.success("Промпт передан. Откройте вкладку «2. Сборка карты».")

# ------------------------------- Вкладка 2 -----------------------------------
with tab2:
    prompt = st.text_area("Промпт для карты (можно ввести свой)", key="map_prompt", height=220)
    saved = st.session_state.get("saved_files", {})
    options = ["Демо-пример"] + [n for n, p in saved.items() if p.suffix.lower() in DATA_EXTS]
    choice = st.selectbox("Источник данных", options)

    if st.button("Построить карту", type="primary"):
        if build_map is None or build_map_config_ex is None:
            st.error("Модули map_builder.py / map_config.py не найдены.")
        else:
            try:
                path = None if choice == "Демо-пример" else saved[choice]
                with st.spinner("Строю карту…"):
                    cfg_res = build_map_config_ex(prompt or "", summarize(path), st.session_state.get("use_ai", True))
                    cfg = cfg_res["config"]
                    result = build_map(str(path) if path else None, cfg)
                st.session_state["map_result"] = {**result, "config": cfg.model_dump(), "cfg_warning": cfg_res["warning"]}
            except Exception as exc:  # noqa: BLE001
                st.session_state.pop("map_result", None)
                st.error(f"Не удалось построить карту: {type(exc).__name__}: {exc}")

    res = st.session_state.get("map_result")
    if res:
        for w in [res.get("cfg_warning"), *res.get("warnings", [])]:
            if w:
                st.warning(w)
        st.image(res["png"], use_container_width=True)
        st.caption(f"{res['info']} Проекция расчётов: EPSG:{res['utm_epsg']}.")
        with st.expander("Настройки карты"):
            st.json(res["config"])
        c1, c2, c3 = st.columns(3)
        c1.download_button("⬇️ PNG (300 DPI)", Path(res["png"]).read_bytes(), "map.png", "image/png")
        c2.download_button("⬇️ PDF", Path(res["pdf"]).read_bytes(), "map.pdf", "application/pdf")
        if res.get("geojson"):
            c3.download_button("⬇️ GeoJSON", Path(res["geojson"]).read_bytes(), "map.geojson", "application/geo+json")
    else:
        st.info("Здесь появится итоговая карта и кнопки скачивания.")
