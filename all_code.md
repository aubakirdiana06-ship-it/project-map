# Полный код проекта «Генератор карт»

Сохраните каждый блок в файл с указанным именем в одной папке. Запуск: `pip install -r requirements.txt`, затем `streamlit run app.py`.

## requirements.txt

```text
streamlit
geopandas
shapely
rasterio
matplotlib
matplotlib-scalebar
pypdf
python-docx
google-genai
pydantic
```

## app.py

```python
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
```

## prompt_builder.py

```python
"""prompt_builder.py — сборка подробного картографического промпта.

Публичный API:
    build_prompt(user_text, file_paths=None, use_ai=True) -> str
    build_prompt_ex(user_text, file_paths=None, use_ai=True) -> dict
        {"prompt": str, "source": "gemini" | "fallback", "warning": str | None}
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Iterable

MODEL_NAME = "gemini-2.5-flash"
MAX_DOC_CHARS = 2500
VECTOR_EXTS = {".geojson", ".json", ".shp", ".gpkg", ".zip"}
RASTER_EXTS = {".tif", ".tiff"}
DOC_EXTS = {".txt", ".md", ".pdf", ".docx"}

SYSTEM_INSTRUCTION = (
    "Ты — опытный картограф и ГИС-аналитик. Составь подробный, чёткий промпт "
    "(на русском языке) для автоматической сборки карты на Python "
    "(geopandas, rasterio, matplotlib, matplotlib-scalebar). Промпт должен "
    "содержать разделы: заголовок карты; целевой показатель/слой; логика "
    "классификации и пороги; цветовая палитра; проекция (при необходимости UTM "
    "для точного масштаба); координатная/градусная сетка; легенда; масштабная "
    "линейка (scale bar); стрелка севера (north arrow); источники и подпись. "
    "Опирайся только на переданные данные, не выдумывай колонки и значения. "
    "Верни только текст промпта без вступлений."
)


# --------------------------------------------------------------------------
# Ключ API
# --------------------------------------------------------------------------
def _get_api_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:
        import streamlit as st

        return st.secrets.get("GEMINI_API_KEY")  # type: ignore[no-any-return]
    except Exception:
        return None


# --------------------------------------------------------------------------
# Чтение документов
# --------------------------------------------------------------------------
def read_document(path: Path, limit: int = MAX_DOC_CHARS) -> tuple[str, str | None]:
    """Возвращает (выдержка, пометка_об_ошибке). Никогда не падает."""
    ext = path.suffix.lower()
    try:
        if ext in {".txt", ".md"}:
            raw = path.read_bytes()
            for enc in ("utf-8-sig", "utf-8", "cp1251"):
                try:
                    text = raw.decode(enc)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                text = raw.decode("utf-8", errors="ignore")
        elif ext == ".pdf":
            try:
                from pypdf import PdfReader
            except ImportError:
                return "", "pypdf не установлен — PDF пропущен"
            reader = PdfReader(str(path))
            parts: list[str] = []
            for page in reader.pages[:10]:
                parts.append(page.extract_text() or "")
                if sum(map(len, parts)) >= limit:
                    break
            text = "\n".join(parts)
        elif ext == ".docx":
            try:
                from docx import Document
            except ImportError:
                return "", "python-docx не установлен — DOCX пропущен"
            doc = Document(str(path))
            text = "\n".join(p.text for p in doc.paragraphs if p.text.strip())
        else:
            return "", "неподдерживаемый тип документа"
    except Exception as exc:  # noqa: BLE001
        return "", f"не удалось прочитать ({type(exc).__name__})"

    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return "", "файл пуст или текст не извлечён"
    return text[:limit] + ("…" if len(text) > limit else ""), None


# --------------------------------------------------------------------------
# Анализ данных
# --------------------------------------------------------------------------
def _num_stats(values: Any) -> dict[str, float] | None:
    import numpy as np

    arr = np.asarray(values, dtype="float64")
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return None
    q = np.quantile(arr, [0.2, 0.4, 0.6, 0.8])
    return {
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "q": [float(x) for x in q],
    }


def _is_id_like(name: str) -> bool:
    return bool(re.search(r"(^|_)(id|fid|oid|objectid|gid|code|index)(_|$)", name.lower()))


def _inspect_vector(path: Path) -> dict[str, Any]:
    import geopandas as gpd

    src = f"zip://{path}" if path.suffix.lower() == ".zip" else str(path)
    gdf = gpd.read_file(src)
    info: dict[str, Any] = {
        "kind": "vector",
        "rows": len(gdf),
        "crs": str(gdf.crs) if gdf.crs else "не задана",
        "geom": ", ".join(sorted({str(g) for g in gdf.geom_type.dropna().unique()})),
        "columns": [c for c in gdf.columns if c != gdf.geometry.name],
        "numeric": {},
        "text_cols": [],
        "bbox": None,
    }
    try:
        g84 = gdf.to_crs(4326) if gdf.crs else gdf
        info["bbox"] = tuple(float(v) for v in g84.total_bounds)
    except Exception:  # noqa: BLE001
        pass
    for col in info["columns"]:
        s = gdf[col]
        if str(s.dtype).startswith(("int", "float", "Int", "Float")):
            st = _num_stats(s.dropna().values)
            if st:
                info["numeric"][col] = st
        elif str(s.dtype) == "object":
            info["text_cols"].append(col)
    return info


def _inspect_csv(path: Path) -> dict[str, Any]:
    import pandas as pd

    df = pd.read_csv(path, sep=None, engine="python", nrows=20000)
    info: dict[str, Any] = {
        "kind": "table",
        "rows": len(df),
        "columns": list(df.columns),
        "numeric": {},
        "text_cols": [],
        "bbox": None,
    }
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            st = _num_stats(df[col].dropna().values)
            if st:
                info["numeric"][col] = st
        else:
            info["text_cols"].append(col)
    lat = next((c for c in df.columns if re.fullmatch(r"(?i)lat|latitude|y|широта", str(c))), None)
    lon = next((c for c in df.columns if re.fullmatch(r"(?i)lon|lng|long|longitude|x|долгота", str(c))), None)
    if lat and lon:
        info["latlon"] = (lat, lon)
        try:
            info["bbox"] = (
                float(df[lon].min()), float(df[lat].min()),
                float(df[lon].max()), float(df[lat].max()),
            )
        except Exception:  # noqa: BLE001
            pass
    return info


def _inspect_raster(path: Path) -> dict[str, Any]:
    import rasterio

    with rasterio.open(path) as ds:
        info: dict[str, Any] = {
            "kind": "raster",
            "size": f"{ds.width}×{ds.height}",
            "bands": ds.count,
            "dtype": ds.dtypes[0],
            "crs": str(ds.crs) if ds.crs else "не задана",
            "res": tuple(round(abs(r), 6) for r in ds.res),
            "nodata": ds.nodata,
            "bbox": None,
            "stats": None,
        }
        try:
            if ds.crs:
                from rasterio.warp import transform_bounds

                info["bbox"] = tuple(transform_bounds(ds.crs, "EPSG:4326", *ds.bounds))
            else:
                info["bbox"] = tuple(ds.bounds)
        except Exception:  # noqa: BLE001
            pass
        try:
            arr = ds.read(
                1,
                out_shape=(min(ds.height, 512), min(ds.width, 512)),
                masked=True,
            )
            info["stats"] = _num_stats(arr.compressed())
        except Exception:  # noqa: BLE001
            pass
    return info


def inspect_file(path: str | Path) -> dict[str, Any]:
    p = Path(path)
    info: dict[str, Any] = {"name": p.name, "kind": "unknown", "note": None}
    ext = p.suffix.lower()
    try:
        if ext in VECTOR_EXTS:
            info.update(_inspect_vector(p))
        elif ext == ".csv":
            info.update(_inspect_csv(p))
        elif ext in RASTER_EXTS:
            info.update(_inspect_raster(p))
        elif ext in DOC_EXTS:
            text, note = read_document(p)
            info.update(kind="document", text=text, note=note)
        else:
            info["note"] = "неизвестный формат, файл пропущен"
    except ImportError as exc:
        info["note"] = f"не хватает библиотеки: {exc.name}"
    except Exception as exc:  # noqa: BLE001
        info["note"] = f"не удалось прочитать ({type(exc).__name__}: {str(exc)[:80]})"
    return info


# --------------------------------------------------------------------------
# Картографические правила
# --------------------------------------------------------------------------
def recommend_projection(bbox: tuple[float, float, float, float] | None) -> str:
    if not bbox:
        return (
            "Охват неизвестен: использовать проекцию, подходящую под охват данных. "
            "Для территории в пределах одной 6° зоны — подходящую UTM (WGS 84 / UTM, "
            "EPSG:326xx для севера, 327xx для юга); для региона — Albers Equal Area "
            "или Lambert Conformal Conic; для мира — Equal Earth (EPSG:8857). "
            "Web Mercator (EPSG:3857) не применять для измерения площадей и расстояний."
        )
    minx, miny, maxx, maxy = bbox
    cx, cy = (minx + maxx) / 2, (miny + maxy) / 2
    width, height = maxx - minx, maxy - miny
    zone = int((cx + 180) // 6) + 1
    zone = max(1, min(60, zone))
    if abs(cy) >= 75:
        return "Полярная стереографическая проекция (EPSG:3413 для Арктики, EPSG:3031 для Антарктики)."
    if width <= 6:
        epsg = (32600 if cy >= 0 else 32700) + zone
        return (
            f"WGS 84 / UTM зона {zone}{'N' if cy >= 0 else 'S'} (EPSG:{epsg}) — охват "
            f"≈{width:.1f}° по долготе укладывается в одну зону, что даёт точный "
            "метрический масштаб; расстояния в метрах/километрах."
        )
    if width <= 30:
        p1 = miny + height / 6
        p2 = maxy - height / 6
        return (
            f"Albers Equal Area (равновеликая) с центральным меридианом {cx:.1f}° и "
            f"стандартными параллелями {p1:.1f}° и {p2:.1f}° (широта центра {cy:.1f}°). "
            "Охват шире одной UTM-зоны, поэтому UTM даст искажения на краях; для "
            "локальных врезок можно использовать UTM зоны "
            f"{zone}."
        )
    return "Equal Earth (EPSG:8857) для обзорной карты крупного региона/мира; для площадей — равновеликая проекция."


def recommend_grid_step(bbox: tuple[float, float, float, float] | None) -> str:
    if not bbox:
        return "шаг подобрать так, чтобы на карте было 4–6 линий по каждой оси"
    span = max(bbox[2] - bbox[0], bbox[3] - bbox[1], 1e-6)
    steps = [0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30]
    step = min(steps, key=lambda s: abs(span / s - 5))
    return f"{step}° (≈{span / step:.0f} линий по большей оси)"


PALETTES = [
    (r"температур|жар|тепл|климат", "RdYlBu_r (дивергентная, холодное→тёплое)", True),
    (r"осадк|вод|влажн|река|озер|гидро", "Blues (последовательная)", False),
    (r"ndvi|растит|лес|зелен|урожай|сельск", "YlGn (последовательная)", False),
    (r"населен|плотност|город|урбан|застрой", "YlOrRd (последовательная)", False),
    (r"высот|рельеф|dem|уклон", "terrain / cividis (гипсометрическая)", False),
    (r"загрязн|pm2|выброс|риск|опасн", "OrRd / Reds (последовательная)", False),
    (r"изменени|разниц|аномал|динамик", "RdBu (дивергентная с центром в нуле)", True),
]


def choose_palette(topic: str, stats: dict | None) -> str:
    low = topic.lower()
    for pattern, palette, _div in PALETTES:
        if re.search(pattern, low):
            return palette
    if stats and stats["min"] < 0 < stats["max"]:
        return "RdBu (дивергентная с центром в нуле)"
    return "viridis (перцептивно равномерная, безопасна для дальтоников)"


def pick_target(infos: list[dict[str, Any]], topic: str) -> tuple[str | None, str | None, dict | None]:
    """Возвращает (имя_файла, колонка/«растр», статистика)."""
    topic_l = topic.lower()
    best: tuple[int, str, str, dict] | None = None
    for inf in infos:
        if inf.get("kind") in {"vector", "table"}:
            for col, st in inf.get("numeric", {}).items():
                if _is_id_like(col) or re.fullmatch(r"(?i)lat|lon|lng|x|y|latitude|longitude", col):
                    continue
                score = 2 if col.lower() in topic_l else 1
                if best is None or score > best[0]:
                    best = (score, inf["name"], col, st)
    if best:
        return best[1], best[2], best[3]
    for inf in infos:
        if inf.get("kind") == "raster":
            return inf["name"], "значения растра (band 1)", inf.get("stats")
    return None, None, None


def _fmt(v: float) -> str:
    return f"{v:.4g}"


def _classification_text(stats: dict | None) -> str:
    if not stats:
        return (
            "5 классов по квантилям (или естественным разрывам Фишера–Дженкса при "
            "выраженной асимметрии); пороги вычислить по данным, указать их в легенде; "
            "NoData/пропуски — отдельный серый класс."
        )
    br = [stats["min"], *stats["q"], stats["max"]]
    parts = [f"{_fmt(br[i])} – {_fmt(br[i + 1])}" for i in range(5)]
    return (
        "5 классов по квантилям (равное число объектов/пикселей в классе). Ориентировочные "
        "пороги: " + "; ".join(parts) + f". Среднее ≈ {_fmt(stats['mean'])}. При сильной "
        "асимметрии заменить на естественные разрывы (Jenks) или логарифмическую шкалу. "
        "NoData/пропуски — отдельный серый класс «нет данных»."
    )


def _data_summary(infos: list[dict[str, Any]]) -> list[str]:
    lines: list[str] = []
    for inf in infos:
        k, n = inf.get("kind"), inf["name"]
        if k == "vector":
            cols = ", ".join(map(str, inf["columns"][:15])) or "—"
            lines.append(
                f"- Вектор «{n}»: {inf['rows']} объектов, геометрия: {inf['geom'] or '—'}, "
                f"CRS: {inf['crs']}; колонки: {cols}."
            )
        elif k == "table":
            cols = ", ".join(map(str, inf["columns"][:15]))
            ll = inf.get("latlon")
            geo = f"; координаты: {ll[0]}/{ll[1]}" if ll else "; координатных колонок не найдено"
            lines.append(f"- Таблица «{n}»: {inf['rows']} строк; колонки: {cols}{geo}.")
        elif k == "raster":
            st = inf.get("stats")
            s = f"; значения {_fmt(st['min'])}…{_fmt(st['max'])}" if st else ""
            lines.append(
                f"- Растр «{n}»: {inf['size']} px, каналов {inf['bands']}, тип {inf['dtype']}, "
                f"CRS {inf['crs']}, размер пикселя {inf['res']}, NoData={inf['nodata']}{s}."
            )
        elif k == "document":
            if inf.get("text"):
                lines.append(f"- Документ «{n}», выдержка: {inf['text']}")
        if inf.get("note"):
            lines.append(f"  ⚠ «{n}»: {inf['note']}.")
    return lines


# --------------------------------------------------------------------------
# Сборка промпта (fallback по правилам)
# --------------------------------------------------------------------------
def _combined_bbox(infos: list[dict[str, Any]]) -> tuple[float, float, float, float] | None:
    boxes = [i["bbox"] for i in infos if i.get("bbox")]
    if not boxes:
        return None
    return (
        min(b[0] for b in boxes), min(b[1] for b in boxes),
        max(b[2] for b in boxes), max(b[3] for b in boxes),
    )


def _requirements_block(topic: str, infos: list[dict[str, Any]]) -> str:
    bbox = _combined_bbox(infos)
    file_name, target, stats = pick_target(infos, topic)
    target_text = (
        f"столбец/слой «{target}» из файла «{file_name}»"
        if target
        else "основной числовой показатель из данных (определить по колонкам; если нет — показать геометрию слоёв)"
    )
    title = topic.strip().rstrip(".") or "Тематическая карта"
    return "\n".join([
        f"1. Заголовок: «{title}»; подзаголовок — территория, период и единицы измерения.",
        f"2. Целевой показатель/слой: {target_text}.",
        f"3. Классификация и пороги: {_classification_text(stats)}",
        f"4. Цветовая палитра: {choose_palette(topic, stats)}; порядок цветов от меньших "
        "значений к большим, контрастные границы, пригодность для печати и дальтоников.",
        f"5. Проекция: {recommend_projection(bbox)} Все слои перепроецировать в одну CRS.",
        f"6. Координатная/градусная сетка: подписанная градусная сетка (graticule) с шагом "
        f"{recommend_grid_step(bbox)}, тонкие светло-серые линии, подписи по краям рамки.",
        "7. Легенда: заголовок с единицами измерения, интервалы классов, отдельный "
        "элемент «нет данных», размещение вне плотной части карты.",
        "8. Масштабная линейка (scale bar): matplotlib-scalebar, в метрах/километрах для "
        "проекции с метрической CRS (при градусной CRS — с поправкой на широту), "
        "нижний левый угол.",
        "9. Стрелка севера (north arrow): буква «N» со стрелкой, верхний правый угол, "
        "с учётом возможного поворота проекции.",
        "10. Оформление: рамка карты, источник данных и дата, подпись авторства; "
        "экспорт PNG (300 dpi) и PDF (векторный).",
    ])


def _fallback_prompt(topic: str, infos: list[dict[str, Any]]) -> str:
    summary = _data_summary(infos)
    parts = [
        "Построй тематическую карту на Python (geopandas, rasterio, matplotlib, "
        "matplotlib-scalebar).",
        f"\nТЕМА/ЗАДАЧА: {topic.strip() or 'не указана — определить по данным'}",
        "\nИСХОДНЫЕ ДАННЫЕ:",
        *(summary or ["- Файлы не загружены: использовать демонстрационные данные."]),
        "\nТРЕБОВАНИЯ К КАРТЕ:",
        _requirements_block(topic, infos),
        "\nНе выдумывай несуществующие колонки; если данных не хватает — сообщи об этом "
        "и предложи ближайший допустимый вариант.",
    ]
    return "\n".join(parts)


# --------------------------------------------------------------------------
# Gemini
# --------------------------------------------------------------------------
_REQUIRED_MARKERS = [
    (r"заголов|тема", "заголовок"),
    (r"классиф|порог", "классификация"),
    (r"палитр|цветов", "палитра"),
    (r"utm|проекц", "проекция"),
    (r"сетк", "сетка"),
    (r"легенд", "легенда"),
    (r"масштабн|scale\s*bar", "scale bar"),
    (r"север|north", "стрелка севера"),
]


def _call_gemini(api_key: str, topic: str, infos: list[dict[str, Any]], fallback: str) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    contents = (
        f"Тема/задача пользователя: {topic or 'не указана'}\n\n"
        "Сводка по данным:\n" + "\n".join(_data_summary(infos) or ["файлов нет"]) +
        "\n\nРекомендации по правилам (учти и улучши):\n" + fallback
    )
    resp = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.4,
            max_output_tokens=2048,
        ),
    )
    text = (resp.text or "").strip()
    if not text:
        raise ValueError("пустой ответ модели")
    return text


# --------------------------------------------------------------------------
# Публичный API
# --------------------------------------------------------------------------
def build_prompt_ex(
    user_text: str,
    file_paths: Iterable[str | Path] | None = None,
    use_ai: bool = True,
) -> dict[str, Any]:
    topic = (user_text or "").strip()
    infos = [inspect_file(p) for p in (file_paths or [])]
    fallback = _fallback_prompt(topic, infos)

    api_key = _get_api_key() if use_ai else None
    if not api_key:
        warn = None if not use_ai else "GEMINI_API_KEY не найден — промпт собран по правилам."
        return {"prompt": fallback, "source": "fallback", "warning": warn}

    try:
        text = _call_gemini(api_key, topic, infos, fallback)
        low = text.lower()
        missing = [name for pat, name in _REQUIRED_MARKERS if not re.search(pat, low)]
        if missing:
            text += (
                "\n\nОБЯЗАТЕЛЬНЫЕ ЭЛЕМЕНТЫ (дополнено автоматически: "
                + ", ".join(missing) + "):\n" + _requirements_block(topic, infos)
            )
        return {"prompt": text, "source": "gemini", "warning": None}
    except Exception as exc:  # noqa: BLE001 — сеть, лимиты, ключ, SDK
        return {
            "prompt": fallback,
            "source": "fallback",
            "warning": f"Gemini недоступен ({type(exc).__name__}) — промпт собран по правилам.",
        }


def build_prompt(
    user_text: str,
    file_paths: Iterable[str | Path] | None = None,
    use_ai: bool = True,
) -> str:
    return build_prompt_ex(user_text, file_paths, use_ai)["prompt"]


if __name__ == "__main__":
    print(build_prompt("Плотность населения по областям Казахстана", [], use_ai=False))
```

## map_config.py

```python
"""map_config.py — текстовый промпт + сводка по данным -> строгий MapConfig.

Публичный API:
    MapConfig                                   — Pydantic-модель настроек карты
    build_map_config(prompt, summary, use_ai)   -> MapConfig
    build_map_config_ex(prompt, summary, use_ai)-> {"config", "source", "warning"}
    fallback_config(prompt, summary)            -> MapConfig (только правила, без API)

summary — dict вида {"kind": "vector|table|raster", "columns": [...],
"numeric_columns": [...], "text_columns": [...]} или просто строка.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator

MODEL_NAME = "gemini-2.5-flash"
DEFAULT_CMAP = "YlOrRd"


class MapConfig(BaseModel):
    title: str = Field("Тематическая карта", description="Заголовок карты")
    subtitle: str = Field("", description="Подзаголовок: территория, период, единицы")
    value_column: Optional[str] = Field(
        None, description="Колонка с показателем (строго из списка колонок) или null"
    )
    classification_method: Literal["quantiles", "equal_interval", "categorical"] = "quantiles"
    num_classes: int = Field(5, ge=3, le=7, description="Число классов, 3..7")
    cmap: str = Field(DEFAULT_CMAP, description="Имя палитры matplotlib, напр. YlOrRd, Blues, viridis")
    show_legend: bool = True
    show_scalebar: bool = True
    show_north_arrow: bool = True
    show_graticule: bool = True
    vectorize_raster: bool = Field(False, description="Векторизовать растр по порогу в полигоны")
    raster_threshold: Optional[float] = Field(None, description="Порог растра или null (тогда медиана)")

    @field_validator("num_classes", mode="before")
    @classmethod
    def _clamp_classes(cls, v: Any) -> int:
        try:
            return max(3, min(7, int(v)))
        except (TypeError, ValueError):
            return 5

    @field_validator("cmap", mode="before")
    @classmethod
    def _check_cmap(cls, v: Any) -> str:
        from matplotlib import colormaps

        v = str(v or "").strip()
        return v if v in colormaps else "viridis"

    @field_validator("title", mode="before")
    @classmethod
    def _title(cls, v: Any) -> str:
        v = str(v or "").strip()
        return v or "Тематическая карта"


# --------------------------------------------------------------------------
# Вспомогательное
# --------------------------------------------------------------------------
def _get_api_key() -> str | None:
    key = os.getenv("GEMINI_API_KEY")
    if key:
        return key
    try:
        import streamlit as st

        return st.secrets.get("GEMINI_API_KEY")  # type: ignore[no-any-return]
    except Exception:
        return None


def _normalize_summary(summary: Any) -> dict[str, Any]:
    base: dict[str, Any] = {"kind": "", "columns": [], "numeric_columns": [], "text_columns": [], "text": ""}
    if isinstance(summary, dict):
        for k in ("kind", "columns", "numeric_columns", "text_columns"):
            if summary.get(k):
                base[k] = summary[k]
        base["columns"] = [str(c) for c in base["columns"]]
        base["numeric_columns"] = [str(c) for c in base["numeric_columns"]]
        base["text_columns"] = [str(c) for c in base["text_columns"]]
    elif isinstance(summary, str):
        base["text"] = summary
        if re.search(r"растр|\.tif", summary.lower()):
            base["kind"] = "raster"
    return base


def _is_service_col(name: str) -> bool:
    low = name.lower()
    return bool(
        re.search(r"(^|_)(id|fid|oid|objectid|gid|index)(_|$)", low)
        or re.fullmatch(r"lat|lon|lng|long|latitude|longitude|x|y|широта|долгота", low)
    )


_CMAP_RULES = [
    (r"температур|жар|тепл|климат", "RdYlBu_r"),
    (r"осадк|вод|влажн|река|озер|гидро", "Blues"),
    (r"ndvi|растит|лес|зелен|урожай|сельск", "YlGn"),
    (r"населен|плотност|город|урбан|застрой", "YlOrRd"),
    (r"высот|рельеф|dem|уклон", "terrain"),
    (r"загрязн|pm2|выброс|риск|опасн", "OrRd"),
    (r"изменени|разниц|аномал|динамик", "RdBu"),
]

_KNOWN_CMAPS = [
    "YlOrRd", "YlOrBr", "YlGnBu", "YlGn", "Blues", "Greens", "Reds", "Oranges", "Purples",
    "Greys", "OrRd", "PuRd", "RdPu", "BuPu", "GnBu", "PuBu", "BuGn", "RdYlBu", "RdYlGn",
    "RdBu", "Spectral", "coolwarm", "viridis", "plasma", "inferno", "magma", "cividis",
    "terrain", "turbo",
]
_CMAP_LOOKUP = {n.lower(): n for n in _KNOWN_CMAPS}


def _extract_cmap(text: str) -> str | None:
    for tok in re.findall(r"[A-Za-z][A-Za-z0-9_]*", text):
        low = tok.lower()
        rev = low.endswith("_r")
        base = low[:-2] if rev else low
        if base in _CMAP_LOOKUP:
            return _CMAP_LOOKUP[base] + ("_r" if rev else "")
    return None


def _to_float(s: str) -> float | None:
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


# --------------------------------------------------------------------------
# Fallback по ключевым словам
# --------------------------------------------------------------------------
def fallback_config(prompt: str, summary: Any = None) -> MapConfig:
    text = prompt or ""
    s = _normalize_summary(summary)
    low = text.lower()

    # убираем шаблонные строки prompt_builder, чтобы не ловить ложные ключевые слова
    clean = re.sub(r"(?m)^\s*3\.[^\n]*$", "", low)
    clean = re.sub(r"(?m)^\s*-\s*вектор\s+«[^\n]*$", "", clean)

    def has(pattern: str, src: str = clean) -> bool:
        return bool(re.search(pattern, src))

    # --- заголовок
    title = ""
    m = re.search(r"заголовок[^«\n]*«([^»]+)»", text, flags=re.I)
    if m:
        title = m.group(1)
    if not title:
        m = re.search(r"тема/задача:\s*(.+)", text, flags=re.I)
        if m:
            title = m.group(1)
    if not title:
        title = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
    title = re.sub(r"\s+", " ", title).strip(" .:;")[:90] or "Тематическая карта"

    # --- колонка показателя
    value_column: str | None = None
    for col in sorted(s["columns"], key=len, reverse=True):
        if not _is_service_col(col) and col.lower() in low:
            value_column = col
            break
    if value_column is None and s["kind"] != "raster":
        value_column = next(
            (c for c in s["numeric_columns"] if not _is_service_col(c)), None
        )

    # --- классификация
    method: str = "quantiles"
    if has(r"категори|по\s+типам|тип\w*\s+(?:объект|земл|покрыт)") or (
        value_column and value_column in s["text_columns"]
    ):
        method = "categorical"
    elif has(r"равн\w+\s+интервал|equal[\s_]interval"):
        method = "equal_interval"

    n = 5
    m = re.search(r"(\d)\s*(?:класс|интервал|градац)", clean)
    if m:
        n = max(3, min(7, int(m.group(1))))

    # --- палитра
    cmap = _extract_cmap(text)
    if cmap is None:
        cmap = next((c for pat, c in _CMAP_RULES if re.search(pat, clean)), "viridis")
    if cmap == "viridis" and not any(re.search(p, clean) for p, _ in _CMAP_RULES):
        cmap = DEFAULT_CMAP if s["kind"] != "raster" else "viridis"

    # --- элементы оформления
    show_legend = not has(r"без\s+(?:\w+\s+){0,2}легенд")
    show_scalebar = not has(r"без\s+(?:\w+\s+){0,2}масштаб")
    show_north = not has(r"без\s+(?:\w+\s+){0,2}(?:стрелк|севера)")
    graticule = has(r"сетк|градус|graticule|координатн") and not has(r"без\s+(?:\w+\s+){0,2}сетк")

    # --- растр: векторизация и порог
    vectorize = has(r"вектор|порог|полигон|threshold")
    threshold: float | None = None
    m = re.search(r"порог\w*[^\d\-+\n]{0,25}(-?\d+(?:[.,]\d+)?)", clean) or re.search(
        r"(?:выше|ниже|больше|меньше|>=|<=|≥|≤|>|<)\s*(-?\d+(?:[.,]\d+)?)", clean
    )
    if m:
        threshold = _to_float(m.group(1))
        vectorize = True

    subtitle = f"Показатель: {value_column}" if value_column else ""

    return MapConfig(
        title=title,
        subtitle=subtitle,
        value_column=value_column,
        classification_method=method,  # type: ignore[arg-type]
        num_classes=n,
        cmap=cmap,
        show_legend=show_legend,
        show_scalebar=show_scalebar,
        show_north_arrow=show_north,
        show_graticule=graticule,
        vectorize_raster=vectorize,
        raster_threshold=threshold,
    )


# --------------------------------------------------------------------------
# Gemini (structured output)
# --------------------------------------------------------------------------
_SYSTEM = (
    "Ты — картограф. Преобразуй описание карты и сводку по данным в настройки карты. "
    "Отвечай строго JSON по схеме. value_column выбирай ТОЛЬКО из списка колонок "
    "(иначе null). cmap — валидное имя палитры matplotlib. num_classes от 3 до 7. "
    "vectorize_raster=true только если речь о растре и векторизации/пороге; "
    "raster_threshold — число из текста или null. Элементы оформления включены, "
    "если пользователь явно не просит их убрать."
)


def _call_gemini(api_key: str, prompt: str, summary: dict[str, Any]) -> MapConfig:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key)
    contents = (
        "ОПИСАНИЕ КАРТЫ:\n" + (prompt or "")[:6000]
        + "\n\nСВОДКА ПО ДАННЫМ:\n" + json.dumps(summary, ensure_ascii=False)
    )
    resp = client.models.generate_content(
        model=MODEL_NAME,
        contents=contents,
        config=types.GenerateContentConfig(
            system_instruction=_SYSTEM,
            response_mime_type="application/json",
            response_schema=MapConfig,
            temperature=0.2,
        ),
    )
    parsed = getattr(resp, "parsed", None)
    if isinstance(parsed, MapConfig):
        return parsed
    if isinstance(parsed, dict):
        return MapConfig.model_validate(parsed)
    return MapConfig.model_validate_json(resp.text or "")


def _sanitize(cfg: MapConfig, summary: dict[str, Any]) -> MapConfig:
    cols = summary["columns"]
    if cfg.value_column and cols and cfg.value_column not in cols:
        match = next((c for c in cols if c.lower() == cfg.value_column.lower()), None)
        cfg = cfg.model_copy(update={"value_column": match})
    return cfg


# --------------------------------------------------------------------------
# Публичный API
# --------------------------------------------------------------------------
def build_map_config_ex(prompt: str, summary: Any = None, use_ai: bool = True) -> dict[str, Any]:
    norm = _normalize_summary(summary)
    fb = fallback_config(prompt, norm)
    key = _get_api_key() if use_ai else None
    if not key:
        warn = "GEMINI_API_KEY не найден — настройки определены по ключевым словам." if use_ai else None
        return {"config": fb, "source": "fallback", "warning": warn}
    try:
        cfg = _sanitize(_call_gemini(key, prompt, norm), norm)
        return {"config": cfg, "source": "gemini", "warning": None}
    except Exception as exc:  # noqa: BLE001 — сеть, лимиты, невалидный JSON
        return {
            "config": fb,
            "source": "fallback",
            "warning": f"Gemini недоступен ({type(exc).__name__}) — использованы правила.",
        }


def build_map_config(prompt: str, summary: Any = None, use_ai: bool = True) -> MapConfig:
    return build_map_config_ex(prompt, summary, use_ai)["config"]


if __name__ == "__main__":
    demo = "Карта плотности населения по районам, 5 классов, палитра YlOrRd, с градусной сеткой"
    print(build_map_config(demo, {"columns": ["name", "density"], "numeric_columns": ["density"]}, False).model_dump_json(indent=2))
```

## map_builder.py

```python
"""map_builder.py — построение карты (PNG 300 DPI, PDF, опционально GeoJSON).

build_map(data_path=None, config=None, out_dir=None) -> dict:
    {"png", "pdf", "geojson" | None, "utm_epsg", "info", "warnings"}
Поддержка: .geojson/.json/.gpkg/.shp/.zip (shapefile), .csv (lon/lat), .tif/.tiff.
Без data_path рисуется встроенный демо-пример.
"""
from __future__ import annotations

import re
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import geopandas as gpd  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib_scalebar.scalebar import ScaleBar  # noqa: E402
from shapely.geometry import Point, box, shape  # noqa: E402

from map_config import MapConfig  # noqa: E402

MAX_PX = 1200
NODATA_COLOR = "#d9d9d9"
QUALITATIVE = {"tab10", "tab20", "Set1", "Set2", "Set3", "Paired", "Accent", "Dark2", "Pastel1", "Pastel2"}
LON_RE = re.compile(r"(?i)^(lon|lng|long|longitude|x|долгота)$")
LAT_RE = re.compile(r"(?i)^(lat|latitude|y|широта)$")


# --------------------------------------------------------------------------
# Демо-данные и геодезия
# --------------------------------------------------------------------------
def make_demo_gdf() -> gpd.GeoDataFrame:
    values = [38, 64, 91, 27, 55, 83, 12, 46, 70]
    zones = ["Север", "Центр", "Юг"]
    rows, k = [], 0
    for j in range(3):
        for i in range(3):
            rows.append({
                "name": f"Район {k + 1}",
                "value": values[k],
                "zone": zones[2 - j],
                "geometry": box(69 + i, 50 + j, 70 + i, 51 + j),
            })
            k += 1
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def _utm_epsg(lon: float, lat: float) -> int:
    zone = max(1, min(60, int((lon + 180) // 6) + 1))
    return (32600 if lat >= 0 else 32700) + zone


def _meters_per_degree_lon(lon: float, lat: float, epsg: int) -> float:
    pts = gpd.GeoSeries([Point(lon - 0.05, lat), Point(lon + 0.05, lat)], crs=4326).to_crs(epsg)
    return float(pts.iloc[0].distance(pts.iloc[1]) / 0.1)


def _get_cmap(name: str, warnings: list[str]):
    try:
        return plt.get_cmap(name), name
    except ValueError:
        warnings.append(f"Палитра «{name}» не найдена — использована viridis.")
        return plt.get_cmap("viridis"), "viridis"


# --------------------------------------------------------------------------
# Загрузка
# --------------------------------------------------------------------------
def _find_col(df: pd.DataFrame, rx: re.Pattern[str]) -> str | None:
    return next((c for c in df.columns if rx.match(str(c).strip())), None)


def _load_vector(path: Path) -> gpd.GeoDataFrame:
    ext = path.suffix.lower()
    if ext == ".csv":
        df = pd.read_csv(path, sep=None, engine="python")
        lon, lat = _find_col(df, LON_RE), _find_col(df, LAT_RE)
        if not lon or not lat:
            raise ValueError("В CSV не найдены колонки lon/lat (longitude/latitude, x/y, долгота/широта).")
        df[lon] = pd.to_numeric(df[lon], errors="coerce")
        df[lat] = pd.to_numeric(df[lat], errors="coerce")
        df = df.dropna(subset=[lon, lat]).reset_index(drop=True)
        gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df[lon], df[lat]), crs="EPSG:4326")
    else:
        gdf = gpd.read_file(f"zip://{path}" if ext == ".zip" else str(path))
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty].copy()
    if gdf.empty:
        raise ValueError("В файле нет геометрий для отрисовки.")
    if gdf.crs is None:
        gdf = gdf.set_crs(4326)
    return gdf.to_crs(4326)


def _read_raster_4326(path: Path, warnings: list[str]):
    import rasterio
    from rasterio.enums import Resampling
    from rasterio.transform import array_bounds, from_bounds
    from rasterio.warp import calculate_default_transform, reproject

    with rasterio.open(path) as ds:
        crs = ds.crs
        if crs is None or crs.to_epsg() == 4326:
            if crs is None:
                warnings.append("У растра не задана CRS — предполагается EPSG:4326.")
            k = max(1.0, max(ds.width, ds.height) / MAX_PX)
            w, h = max(1, int(ds.width / k)), max(1, int(ds.height / k))
            data = ds.read(1, out_shape=(h, w), masked=True, resampling=Resampling.nearest)
            arr = np.where(np.ma.getmaskarray(data), np.nan, np.asarray(data.data, dtype="float32"))
            b = ds.bounds
            west, south, east, north = b.left, b.bottom, b.right, b.top
        else:
            t0, w0, h0 = calculate_default_transform(crs, "EPSG:4326", ds.width, ds.height, *ds.bounds)
            west, south, east, north = array_bounds(h0, w0, t0)
            k = max(1.0, max(w0, h0) / MAX_PX)
            w, h = max(1, int(w0 / k)), max(1, int(h0 / k))
            arr = np.full((h, w), np.nan, dtype="float32")
            reproject(
                source=rasterio.band(ds, 1),
                destination=arr,
                src_crs=crs,
                dst_crs="EPSG:4326",
                dst_transform=from_bounds(west, south, east, north, w, h),
                src_nodata=ds.nodata,
                dst_nodata=np.nan,
                resampling=Resampling.nearest,
            )
    arr = np.asarray(arr, dtype="float32")
    arr[~np.isfinite(arr)] = np.nan
    return arr, from_bounds(west, south, east, north, arr.shape[1], arr.shape[0]), (west, south, east, north)


# --------------------------------------------------------------------------
# Оформление карты
# --------------------------------------------------------------------------
def _nice_step(span: float) -> float:
    for s in (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 5, 10, 15, 30):
        if span / s <= 6:
            return s
    return 30


def _fmt_lon(v: float, _pos=None) -> str:
    v = round(v, 4)
    return f"{abs(v):g}°{'E' if v >= 0 else 'W'}"


def _fmt_lat(v: float, _pos=None) -> str:
    v = round(v, 4)
    return f"{abs(v):g}°{'N' if v >= 0 else 'S'}"


def _decorate(ax, bounds, cfg: MapConfig, utm: int, footer: str) -> None:
    west, south, east, north = bounds
    lon0, lat0 = (west + east) / 2, (south + north) / 2
    mx = max((east - west) * 0.05, 0.005)
    my = max((north - south) * 0.05, 0.005)
    ax.set_xlim(west - mx, east + mx)
    ax.set_ylim(south - my, north + my)
    ax.set_aspect(1 / np.cos(np.radians(lat0)))

    if cfg.show_graticule:
        x0, x1 = ax.get_xlim()
        y0, y1 = ax.get_ylim()
        sx, sy = _nice_step(x1 - x0), _nice_step(y1 - y0)
        ax.set_xticks(np.arange(np.ceil(x0 / sx) * sx, x1 + 1e-9, sx))
        ax.set_yticks(np.arange(np.ceil(y0 / sy) * sy, y1 + 1e-9, sy))
        ax.xaxis.set_major_formatter(plt.FuncFormatter(_fmt_lon))
        ax.yaxis.set_major_formatter(plt.FuncFormatter(_fmt_lat))
        ax.tick_params(labelsize=8)
        ax.grid(True, linestyle="--", linewidth=0.4, color="grey", alpha=0.6)
        ax.set_axisbelow(False)
    else:
        ax.set_xticks([])
        ax.set_yticks([])

    if cfg.show_scalebar:
        ax.add_artist(ScaleBar(
            _meters_per_degree_lon(lon0, lat0, utm), "m",
            location="lower left", length_fraction=0.22, box_alpha=0.8, border_pad=0.6,
        ))

    if cfg.show_north_arrow:
        ax.annotate(
            "", xy=(0.95, 0.93), xytext=(0.95, 0.82), xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", color="black", lw=2, mutation_scale=18),
        )
        ax.text(0.95, 0.95, "N", transform=ax.transAxes, ha="center", va="bottom",
                fontsize=15, fontweight="bold")

    ax.set_title(cfg.title, loc="left", fontsize=16, fontweight="bold", pad=30 if cfg.subtitle else 12)
    if cfg.subtitle:
        ax.text(0, 1.012, cfg.subtitle, transform=ax.transAxes, fontsize=10, color="dimgray", va="bottom")
    ax.annotate(footer, xy=(0, 0), xycoords="axes fraction", xytext=(0, -34 if cfg.show_graticule else -10),
                textcoords="offset points", fontsize=7.5, color="dimgray", va="top")


def _place_legend(ax, handles: list, title: str, cfg: MapConfig) -> None:
    if cfg.show_legend and handles:
        ax.legend(handles=handles, title=title, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                  frameon=False, borderaxespad=0, fontsize=9, title_fontsize=10)


# --------------------------------------------------------------------------
# Векторные слои
# --------------------------------------------------------------------------
def _pick_value_column(gdf: gpd.GeoDataFrame, requested: str | None, warnings: list[str]) -> str | None:
    geom = gdf.geometry.name
    if requested and requested in gdf.columns and requested != geom:
        return requested
    if requested:
        warnings.append(f"Колонка «{requested}» не найдена — выбрана автоматически.")
    for c in gdf.columns:
        if c == geom or re.search(r"(?i)^(id|fid|oid|objectid|gid)$|^(lat|lon|x|y)$", str(c)):
            continue
        if pd.api.types.is_numeric_dtype(gdf[c]) and not pd.api.types.is_bool_dtype(gdf[c]):
            return c
    return None


def _style_vector(gdf: gpd.GeoDataFrame, col: str | None, cfg: MapConfig, cmap, warnings: list[str]):
    """Возвращает (список цветов по строкам, легенда-handles)."""
    if col is None:
        warnings.append("Показатель не найден — рисуется только геометрия.")
        return ["#7aa6c2"] * len(gdf), []

    s = gdf[col]
    numeric = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)

    if cfg.classification_method == "categorical" or not numeric:
        top = list(s.value_counts().index[:12])
        if cmap.name in QUALITATIVE:
            pal = [cmap(i) for i in range(len(top))]
        else:
            pal = list(cmap(np.linspace(0.1, 0.9, max(len(top), 2)))[: len(top)])
        cmap_map = dict(zip(top, pal))
        colors, other = [], False
        for v in s:
            if pd.isna(v):
                colors.append(NODATA_COLOR)
            elif v in cmap_map:
                colors.append(cmap_map[v])
            else:
                colors.append("#a0a0a0")
                other = True
        handles = [Patch(facecolor=c, edgecolor="grey", label=str(k)) for k, c in cmap_map.items()]
        if other:
            handles.append(Patch(facecolor="#a0a0a0", edgecolor="grey", label="Прочие"))
        if s.isna().any():
            handles.append(Patch(facecolor=NODATA_COLOR, edgecolor="grey", label="Нет данных"))
        return colors, handles

    vals = s.to_numpy(dtype=float)
    ok = np.isfinite(vals)
    if not ok.any():
        warnings.append(f"В колонке «{col}» нет числовых значений.")
        return [NODATA_COLOR] * len(gdf), []
    lo, hi = float(vals[ok].min()), float(vals[ok].max())
    n = cfg.num_classes
    if lo == hi:
        breaks = np.array([lo, hi])
    elif cfg.classification_method == "equal_interval":
        breaks = np.linspace(lo, hi, n + 1)
    else:
        breaks = np.unique(np.quantile(vals[ok], np.linspace(0, 1, n + 1)))
        if len(breaks) < 3:
            breaks = np.linspace(lo, hi, n + 1)
    k = len(breaks) - 1
    pal = cmap(np.linspace(0.08, 0.95, k)) if k > 1 else [cmap(0.55)]
    idx = np.digitize(vals, breaks[1:-1], right=True) if k > 1 else np.zeros(len(vals), dtype=int)
    colors = [pal[i] if good else NODATA_COLOR for i, good in zip(idx, ok)]
    if k == 1:
        handles = [Patch(facecolor=pal[0], edgecolor="grey", label=f"{lo:.4g}")]
    else:
        handles = [Patch(facecolor=pal[i], edgecolor="grey", label=f"{breaks[i]:.4g} – {breaks[i + 1]:.4g}")
                   for i in range(k)]
    if (~ok).any():
        handles.append(Patch(facecolor=NODATA_COLOR, edgecolor="grey", label="Нет данных"))
    return colors, handles


def _build_vector(gdf: gpd.GeoDataFrame, cfg: MapConfig, warnings: list[str]):
    west, south, east, north = (float(v) for v in gdf.total_bounds)
    lon0, lat0 = (west + east) / 2, (south + north) / 2
    utm = _utm_epsg(lon0, lat0)

    cmap, _ = _get_cmap(cfg.cmap, warnings)
    col = _pick_value_column(gdf, cfg.value_column, warnings)
    colors, handles = _style_vector(gdf, col, cfg, cmap, warnings)

    gtypes = set(gdf.geom_type)
    all_poly = all("Polygon" in g for g in gtypes)
    all_pts = all("Point" in g for g in gtypes)
    if all_poly:
        kw: dict[str, Any] = dict(edgecolor="white", linewidth=0.5)
    elif all_pts:
        kw = dict(markersize=28, edgecolor="black", linewidth=0.3)
    else:
        kw = dict(linewidth=1.5)

    fig, ax = plt.subplots(figsize=(11, 8.5))
    gdf.plot(ax=ax, color=colors, **kw)

    area_txt = ""
    if all_poly:
        area = float(gdf.to_crs(_utm_epsg(lon0, lat0)).area.sum() / 1e6)
        area_txt = f" · Площадь объектов: {area:,.0f} км²".replace(",", " ")
    footer = f"Отображение: WGS 84 (EPSG:4326) · Масштаб и площади: UTM (EPSG:{utm}){area_txt}"

    _decorate(ax, (west, south, east, north), cfg, utm, footer)
    _place_legend(ax, handles, col or "", cfg)
    return fig, utm, None, f"Векторный слой: {len(gdf)} объектов, показатель: {col or '—'}."


# --------------------------------------------------------------------------
# Растр
# --------------------------------------------------------------------------
def _vectorize(arr: np.ndarray, transform, thr: float, utm: int) -> gpd.GeoDataFrame:
    from rasterio.features import shapes

    valid = np.isfinite(arr)
    cls = np.where(valid, arr >= thr, False).astype("uint8")
    rows = [
        {"class_id": int(v), "class_label": f"≥ {thr:.4g}" if v == 1 else f"< {thr:.4g}", "geometry": shape(g)}
        for g, v in shapes(cls, mask=valid, transform=transform)
    ]
    if not rows:
        raise ValueError("Векторизация не дала полигонов (нет валидных пикселей).")
    gdf = gpd.GeoDataFrame(rows, geometry="geometry", crs="EPSG:4326")
    gdf["area_km2"] = gdf.to_crs(utm).area / 1e6
    return gdf


def _build_raster(path: Path, cfg: MapConfig, warnings: list[str]):
    arr, transform, bounds = _read_raster_4326(path, warnings)
    west, south, east, north = bounds
    utm = _utm_epsg((west + east) / 2, (south + north) / 2)
    if not np.isfinite(arr).any():
        raise ValueError("Растр не содержит валидных пикселей.")
    cmap, _ = _get_cmap(cfg.cmap, warnings)
    label = cfg.value_column or "Значение растра"

    fig, ax = plt.subplots(figsize=(11, 8.5))
    vec_gdf, info = None, "Растр отображён как непрерывная шкала."

    if cfg.vectorize_raster:
        thr = cfg.raster_threshold if cfg.raster_threshold is not None else float(np.nanmedian(arr))
        vec_gdf = _vectorize(arr, transform, thr, utm)
        palette = {1: cmap(0.85), 0: cmap(0.2)}
        vec_gdf.plot(ax=ax, color=[palette[i] for i in vec_gdf["class_id"]], edgecolor="none")
        total = vec_gdf["area_km2"].sum() or 1.0
        handles = []
        for cid in (1, 0):
            part = vec_gdf[vec_gdf["class_id"] == cid]
            if part.empty:
                continue
            share = part["area_km2"].sum() / total * 100
            handles.append(Patch(facecolor=palette[cid], edgecolor="grey",
                                 label=f"{part['class_label'].iloc[0]} ({share:.0f}% площади)"))
        _place_legend(ax, handles, label, cfg)
        info = f"Растр векторизован по порогу {thr:.4g}: {len(vec_gdf)} полигонов."
    else:
        vmin, vmax = (float(v) for v in np.nanpercentile(arr, [2, 98]))
        if vmin == vmax:
            vmin, vmax = float(np.nanmin(arr)), float(np.nanmax(arr)) + 1e-9
        im = ax.imshow(arr, extent=(west, east, south, north), origin="upper", cmap=cmap,
                       vmin=vmin, vmax=vmax, interpolation="nearest")
        if cfg.show_legend:
            fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03, label=label)

    footer = f"Отображение: WGS 84 (EPSG:4326) · Масштаб и площади: UTM (EPSG:{utm}) · Размер сетки: {arr.shape[1]}×{arr.shape[0]} px"
    _decorate(ax, bounds, cfg, utm, footer)
    return fig, utm, vec_gdf, info


# --------------------------------------------------------------------------
# Публичная функция
# --------------------------------------------------------------------------
def build_map(data_path: str | Path | None = None, config: Any = None, out_dir: str | Path | None = None) -> dict[str, Any]:
    cfg = config if isinstance(config, MapConfig) else MapConfig.model_validate(config or {})
    warnings: list[str] = []
    out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="map_"))
    out.mkdir(parents=True, exist_ok=True)

    if data_path:
        path = Path(data_path)
        stem = re.sub(r"[^\w\-]+", "_", path.stem) or "map"
        if path.suffix.lower() in {".tif", ".tiff"}:
            fig, utm, vec_gdf, info = _build_raster(path, cfg, warnings)
        else:
            fig, utm, vec_gdf, info = _build_vector(_load_vector(path), cfg, warnings)
    else:
        stem = "demo"
        fig, utm, vec_gdf, info = _build_vector(make_demo_gdf(), cfg, warnings)
        info = "Демо-пример. " + info

    stamp = int(time.time())
    png, pdf = out / f"{stem}_{stamp}.png", out / f"{stem}_{stamp}.pdf"
    try:
        fig.savefig(png, dpi=300, bbox_inches="tight", facecolor="white")
        fig.savefig(pdf, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)

    geojson = None
    if vec_gdf is not None:
        geojson = out / f"{stem}_{stamp}.geojson"
        vec_gdf.to_file(geojson, driver="GeoJSON")

    return {
        "png": str(png),
        "pdf": str(pdf),
        "geojson": str(geojson) if geojson else None,
        "utm_epsg": utm,
        "info": info,
        "warnings": warnings,
    }


if __name__ == "__main__":
    print(build_map(None, {"title": "Демо: плотность населения", "subtitle": "Условные районы"}))
```
