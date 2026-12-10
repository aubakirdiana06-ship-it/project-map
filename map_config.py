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
