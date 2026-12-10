# project-map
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
