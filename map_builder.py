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
