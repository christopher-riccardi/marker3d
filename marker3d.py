"""Read-only 3D explorer for spatial feature counts in one AnnData file.

Run with::

    panel serve --show marker3d.py

Enter the path to an H5AD file in the app and click ``Load H5AD``. The matrix
is expected to contain observations in rows and features in columns.
Coordinates are read from a recognized pair of ``adata.obs`` columns or a
spatial ``adata.obsm`` array. Values can represent one matrix feature, one
numeric ``adata.obs`` field, or an aggregation over features sharing a
categorical ``adata.var`` value.

The app has no project metadata dependency and never edits the input H5AD or
any sidecar file.

Christopher Riccardi, Postdoc at CHLA, 2026
"""
from __future__ import annotations

import html
import traceback
from dataclasses import dataclass
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import panel as pn
import plotly.graph_objects as go
import scipy.sparse as sp
from scipy.ndimage import binary_closing, gaussian_filter


pn.extension("plotly", sizing_mode="stretch_width")
pn.config.raw_css.append(
    "body, .bk, .bk-root { font-family: Arial, sans-serif !important; }"
)

APP_TITLE = "Marker3D — AnnData explorer"
DEFAULT_CAMERA = dict(eye=dict(x=1.5, y=-1.5, z=0.9))
COLOR_SCALES = ["Viridis", "Magma", "Inferno", "Plasma", "Cividis", "Turbo"]
THEMES = {
    "Dark": {
        "bg": "#111827",
        "fg": "#f3f4f6",
        "grid": "#4b5563",
        "zero": "#1f2937",
    },
    "Light": {
        "bg": "#ffffff",
        "fg": "#111827",
        "grid": "#d1d5db",
        "zero": "#f3f4f6",
    },
}

KNOWN_OBS_COORDINATE_PAIRS = (
    ("centroid_x_um", "centroid_y_um"),
    ("cell_centroid_x_um", "cell_centroid_y_um"),
    ("nucleus_centroid_x_um", "nucleus_centroid_y_um"),
    ("centroid_x", "centroid_y"),
    ("cell_centroid_x", "cell_centroid_y"),
    ("nucleus_centroid_x", "nucleus_centroid_y"),
    ("x_centroid", "y_centroid"),
    ("x_um", "y_um"),
    ("x", "y"),
    ("X", "Y"),
) #can expand to user-specific too 


def _as_1d(values) -> np.ndarray:
    """Convert dense, matrix, or sparse column results to a flat array."""
    if sp.issparse(values):
        values = values.toarray()
    return np.asarray(values).ravel().astype(float, copy=False)


def _safe_label(value) -> str:
    if pd.isna(value):
        return "<missing>"
    return str(value)


@dataclass
class CoordinateSet:
    label: str
    values: np.ndarray


class AnnDataStore:
    """A loaded H5AD and the choices that Marker3D can display."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        if not self.path.exists():
            raise FileNotFoundError(self.path)
        if self.path.suffix.lower() != ".h5ad":
            raise ValueError(f"Expected an .h5ad file, received {self.path.name}")

        self.adata = ad.read_h5ad(self.path)
        if self.adata.n_obs == 0 or self.adata.n_vars == 0:
            raise ValueError("The H5AD matrix has no observations or no features")
        self.feature_names = self.adata.var_names.astype(str).tolist()
        self.feature_position = {
            name: index for index, name in enumerate(self.feature_names)
        }
        if len(self.feature_position) != len(self.feature_names):
            raise ValueError("adata.var_names must be unique")

        self.coordinates = self._discover_coordinates()
        if not self.coordinates:
            raise ValueError(
                "No x/y centroid coordinates were found. Add numeric obs columns "
                "such as centroid_x_um and centroid_y_um, or a two-column "
                "adata.obsm['spatial']."
            )
        self.matrix_sources = {"X (adata.X)": "X"}
        for layer_name, layer in self.adata.layers.items():
            if layer.shape == self.adata.shape and np.issubdtype(
                layer.dtype, np.number
            ):
                self.matrix_sources[f"Layer: {layer_name}"] = f"layer:{layer_name}"
        self.observation_fields = self._discover_numeric_observation_fields()
        self.category_fields = self._discover_category_fields()

    def _discover_coordinates(self) -> dict[str, CoordinateSet]:
        found: dict[str, CoordinateSet] = {}
        obs = self.adata.obs
        for x_name, y_name in KNOWN_OBS_COORDINATE_PAIRS:
            if x_name not in obs or y_name not in obs:
                continue
            x = pd.to_numeric(obs[x_name], errors="coerce").to_numpy(dtype=float)
            y = pd.to_numeric(obs[y_name], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(x).any() and np.isfinite(y).any():
                label = f"obs: {x_name}, {y_name}"
                found[label] = CoordinateSet(label, np.column_stack((x, y)))

        # Only spatial-looking obsm keys count. An embedding or QC matrix should
        # not quietly become a coordinate source just because it has two columns.
        preferred = ["spatial", "X_spatial", "centroids", "coordinates"]
        coordinate_words = ("spatial", "coord", "centroid")
        named_candidates = [
            name
            for name in self.adata.obsm
            if any(word in str(name).lower() for word in coordinate_words)
        ]
        obsm_names = preferred + [
            name for name in named_candidates if name not in preferred
        ]
        for name in obsm_names:
            if name not in self.adata.obsm:
                continue
            array = self.adata.obsm[name]
            if sp.issparse(array):
                array = array.toarray()
            array = np.asarray(array)
            if (
                array.ndim != 2
                or array.shape[0] != self.adata.n_obs
                or array.shape[1] < 2
            ):
                continue
            try:
                xy = array[:, :2].astype(float)
            except (TypeError, ValueError):
                continue
            if np.isfinite(xy).any():
                label = f"obsm: {name}[:, :2]"
                found[label] = CoordinateSet(label, xy)
        return found

    def _discover_numeric_observation_fields(self) -> list[str]:
        """Find obs columns that can be displayed as continuous values."""
        fields: list[str] = []
        for name in self.adata.obs.columns:
            series = self.adata.obs[name]
            if pd.api.types.is_bool_dtype(series.dtype):
                continue
            if not pd.api.types.is_numeric_dtype(series.dtype):
                continue
            values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
            if np.isfinite(values).any():
                fields.append(str(name))
        return fields

    def _discover_category_fields(self) -> list[str]:
        """Find useful categorical, string, boolean, and low-cardinality var fields."""
        fields: list[str] = []
        maximum_categories = min(200, max(20, int(np.sqrt(self.adata.n_vars) * 4)))
        for name in self.adata.var.columns:
            series = self.adata.var[name]
            unique = int(series.nunique(dropna=False))
            if unique < 1 or unique >= self.adata.n_vars:
                continue
            categorical_type = (
                isinstance(series.dtype, pd.CategoricalDtype)
                or pd.api.types.is_object_dtype(series.dtype)
                or pd.api.types.is_string_dtype(series.dtype)
                or pd.api.types.is_bool_dtype(series.dtype)
            )
            low_cardinality_numeric = (
                pd.api.types.is_numeric_dtype(series.dtype)
                and unique <= maximum_categories
            )
            if categorical_type or low_cardinality_numeric:
                fields.append(str(name))
        return fields

    def matrix(self, source: str):
        if source == "X":
            return self.adata.X
        if source.startswith("layer:"):
            return self.adata.layers[source.removeprefix("layer:")]
        raise KeyError(source)

    def feature_values(self, source: str, feature_name: str) -> np.ndarray:
        position = self.feature_position[feature_name]
        return _as_1d(self.matrix(source)[:, position])

    def observation_values(self, field: str) -> np.ndarray:
        return pd.to_numeric(self.adata.obs[field], errors="coerce").to_numpy(
            dtype=float
        )

    def category_options(self, field: str) -> dict[str, str]:
        labels = self.adata.var[field].astype(object).map(_safe_label)
        counts = labels.value_counts(dropna=False)
        ordered = sorted(counts.index.astype(str), key=lambda value: value.lower())
        return {
            f"{value} ({int(counts[value]):,} features)": value
            for value in ordered
        }

    def category_indices(self, field: str, category: str) -> np.ndarray:
        labels = (
            self.adata.var[field]
            .astype(object)
            .map(_safe_label)
            .to_numpy(dtype=str)
        )
        return np.flatnonzero(labels == str(category))

    def aggregate_values(
        self, source: str, indices: np.ndarray, method: str
    ) -> np.ndarray:
        if not len(indices):
            raise ValueError("The selected category contains no features")
        subset = self.matrix(source)[:, indices]
        if method == "sum":
            return _as_1d(subset.sum(axis=1))
        if method == "mean":
            return _as_1d(subset.sum(axis=1)) / len(indices)
        if method == "max":
            if sp.issparse(subset):
                result = subset.max(axis=1)
                return _as_1d(result)
            return np.asarray(subset).max(axis=1).astype(float)
        if method == "detected":
            return _as_1d((subset > 0).sum(axis=1))
        raise KeyError(method)


# Spatial surface helpers


def pixel_size(xy: np.ndarray, target_pixels: int = 260) -> float:
    """Choose a pixel size that builds the surface at its display resolution."""
    span = float(np.ptp(np.asarray(xy, float), axis=0).max())
    if not np.isfinite(span) or span <= 0:
        return 1.0

    # rasterize() adds a one-pixel border on each side and includes both ends.
    # Reserving three pixels keeps the longest grid dimension near the requested
    # size, so no spatially destructive stride-downsampling is needed later.
    interior_pixels = max(int(target_pixels) - 3, 1)
    return span / interior_pixels


def tissue_mask(density: np.ndarray, px_um: float) -> np.ndarray:
    positive = density[density > 0]
    if not positive.size:
        return np.zeros(density.shape, dtype=bool)
    core = density >= max(float(np.quantile(positive, 0.05)), 0.03)
    radius = max(int(round(20.0 / px_um)), 1)
    yy, xx = np.ogrid[-radius:radius + 1, -radius:radius + 1]
    structure = (xx * xx + yy * yy) <= radius * radius
    return binary_closing(core, structure=structure)


def rasterize(xy: np.ndarray, values: np.ndarray, px_um: float, smooth_um: float):
    """Turn per-observation values into a smoothed local-mean surface."""
    x0, y0 = xy.min(axis=0) - px_um
    x1, y1 = xy.max(axis=0) + px_um
    width = int(np.ceil((x1 - x0) / px_um)) + 1
    height = int(np.ceil((y1 - y0) / px_um)) + 1
    ix = np.clip(((xy[:, 0] - x0) / px_um).astype(int), 0, width - 1)
    iy = np.clip(((y1 - xy[:, 1]) / px_um).astype(int), 0, height - 1)
    flat = iy * width + ix
    finite = np.isfinite(values)
    value_sum = np.bincount(
        flat[finite], weights=values[finite], minlength=height * width
    ).reshape(height, width)
    cell_count = np.bincount(flat[finite], minlength=height * width).reshape(
        height, width
    ).astype(float)
    sigma = max(float(smooth_um) / px_um, 0.5)
    smoothed_sum = gaussian_filter(value_sum, sigma, mode="constant")
    smoothed_count = gaussian_filter(cell_count, sigma, mode="constant")
    on_tissue = tissue_mask(smoothed_count, px_um)
    grid = np.where(on_tissue, smoothed_sum / np.maximum(smoothed_count, 1e-9), np.nan)
    return grid, (x0, y1, px_um, width, height)


def extent_affine(xy: np.ndarray, px_um: float):
    x0, y0 = xy.min(axis=0) - px_um
    x1, y1 = xy.max(axis=0) + px_um
    width = int(np.ceil((x1 - x0) / px_um)) + 1
    height = int(np.ceil((y1 - y0) / px_um)) + 1
    return x0, y1, px_um, width, height


def plane_trace(affine, level: float, color: str = "#39d3ff"):
    x0, y1, px_um, width, height = affine
    x1, y0 = x0 + width * px_um, y1 - height * px_um
    return go.Surface(
        x=np.array([x0, x1]),
        y=np.array([y0, y1]),
        z=np.full((2, 2), level),
        showscale=False,
        opacity=0.28,
        colorscale=[[0, color], [1, color]],
        hoverinfo="skip",
        contours=dict(
            x=dict(highlight=False), y=dict(highlight=False), z=dict(highlight=False)
        ),
        lighting=dict(ambient=1.0, diffuse=0.0, specular=0.0),
    )


STORE: AnnDataStore | None = None
SUSPEND = False
VIEWPORT: dict[str, float] = {}


# Data controls
h5ad_path = pn.widgets.TextInput(
    name="H5AD file",
    value="",
    placeholder="Full path to one .h5ad file",
    width=310,
)
load_button = pn.widgets.Button(name="Load H5AD", button_type="primary", width=310)
file_status = pn.pane.HTML(width=310)

coordinate_source = pn.widgets.Select(
    name="Centroid coordinates", options=[], width=310
)
matrix_source = pn.widgets.Select(name="Matrix", options=[], width=310)
value_mode = pn.widgets.Select(
    name="Value source",
    options=["Single feature"],
    value="Single feature",
    width=310,
)
feature_search = pn.widgets.TextInput(
    name="Filter features",
    placeholder="Type part of a feature name",
    width=310,
)
feature = pn.widgets.Select(name="Feature", options=[], width=310)
feature_status = pn.pane.HTML(width=310)
observation_field = pn.widgets.Select(
    name="Numeric adata.obs field", options=[], width=310, visible=False
)
category_field = pn.widgets.Select(
    name="adata.var field", options=[], width=310, visible=False
)
category_value = pn.widgets.Select(
    name="Category", options=[], width=310, visible=False
)
aggregation = pn.widgets.Select(
    name="Aggregation",
    options={
        "Sum of counts": "sum",
        "Mean count per feature": "mean",
        "Maximum feature count": "max",
        "Number of detected features": "detected",
    },
    value="sum",
    width=310,
    visible=False,
)


# Display controls
view = pn.widgets.RadioButtonGroup(
    name="View",
    options=["Smoothed surface", "Individual centroids"],
    value="Smoothed surface",
    width=310,
)
transform = pn.widgets.Select(
    name="Display transform",
    options={"Raw values": "raw", "log1p": "log1p"},
    value="raw",
    width=310,
)
winsor = pn.widgets.FloatSlider(
    name="Upper display quantile",
    start=0.90,
    end=1.0,
    value=1.0,
    step=0.005,
    width=310,
)
smoothing = pn.widgets.FloatSlider(
    name="Gaussian bandwidth (coordinate units)",
    start=2.0,
    end=100.0,
    value=30.0,
    step=2.0,
    width=310,
)
resolution = pn.widgets.IntSlider(
    name="Surface resolution",
    start=80,
    end=420,
    value=260,
    step=20,
    width=310,
)
point_size = pn.widgets.FloatSlider(
    name="Point size",
    start=0.3,
    end=8.0,
    value=1.6,
    step=0.1,
    width=310,
    visible=False,
)
z_exaggeration = pn.widgets.FloatSlider(
    name="Z exaggeration",
    start=0.0,
    end=3.0,
    value=1.0,
    step=0.05,
    width=310,
)
color_scale = pn.widgets.Select(
    name="Color scale", options=COLOR_SCALES, value="Viridis", width=310
)
background = pn.widgets.Select(
    name="Background", options=list(THEMES), value="Dark", width=310
)
show_plane = pn.widgets.Checkbox(name="Show horizontal plane", value=False, width=310)
plane_height = pn.widgets.FloatSlider(
    name="Plane height",
    start=0.0,
    end=1.0,
    value=0.5,
    step=0.02,
    width=310,
)
reset_button = pn.widgets.Button(name="Reset camera", width=310)
plot_status = pn.pane.HTML(width=310)

plot_pane = pn.pane.Plotly(
    config={
        "displaylogo": False,
        "responsive": True,
        "toImageButtonOptions": {"scale": 3},
    },
    sizing_mode="stretch_both",
    min_height=680,
)


# Figure state and rendering


def carried_camera(reset: bool = False):
    previous = plot_pane.object
    if previous is not None and previous.layout.width and previous.layout.height:
        VIEWPORT.update(
            width=float(previous.layout.width),
            height=float(previous.layout.height),
        )
    if reset or previous is None:
        return DEFAULT_CAMERA
    try:
        camera = previous.layout.scene.camera
        return DEFAULT_CAMERA if camera is None or camera.eye is None else camera
    except Exception:
        return DEFAULT_CAMERA


def selected_values():
    if STORE is None:
        raise RuntimeError("Load an H5AD file first")
    source = matrix_source.value
    if value_mode.value == "Single feature":
        if feature.value not in STORE.feature_position:
            raise ValueError("Select a feature")
        values = STORE.feature_values(source, feature.value)
        label = str(feature.value)
        detail = "one feature"
        feature_count = 1
    elif value_mode.value == "Numeric obs":
        if observation_field.value not in STORE.observation_fields:
            raise ValueError("Select a numeric adata.obs field")
        values = STORE.observation_values(observation_field.value)
        label = str(observation_field.value)
        detail = "numeric adata.obs field"
        feature_count = None
    else:
        if not category_field.value or category_value.value is None:
            raise ValueError("Select an adata.var category")
        indices = STORE.category_indices(category_field.value, category_value.value)
        values = STORE.aggregate_values(source, indices, aggregation.value)
        label = f"{category_field.value} = {category_value.value}"
        method_label = next(
            name
            for name, value in aggregation.options.items()
            if value == aggregation.value
        )
        detail = method_label.lower()
        feature_count = len(indices)
    return values, label, detail, feature_count


def display_values(raw_values: np.ndarray):
    values = np.asarray(raw_values, dtype=float).copy()
    finite = values[np.isfinite(values)]
    cap = float(np.quantile(finite, winsor.value)) if finite.size else 0.0
    values = np.minimum(values, cap)
    transform_label = f"values capped at q={winsor.value:.3f} ({cap:,.3g})"
    if transform.value == "log1p":
        if np.nanmin(values) < 0:
            raise ValueError(
                "log1p is unavailable because the selected values include negatives"
            )
        values = np.log1p(values)
        transform_label = "log1p of " + transform_label
    return values, cap, transform_label


def colorbar(theme_values, title: str):
    return dict(
        title=dict(text=title, font=dict(color=theme_values["fg"], size=10)),
        tickfont=dict(color=theme_values["fg"], size=9),
        len=0.58,
        thickness=12,
    )


def build_figure(camera=None):
    if STORE is None:
        return go.Figure()
    coordinate = STORE.coordinates[coordinate_source.value]
    all_xy = coordinate.values
    raw_values, label, detail, feature_count = selected_values()
    values, _cap, transform_label = display_values(raw_values)
    valid = np.isfinite(all_xy).all(axis=1) & np.isfinite(values)
    xy = all_xy[valid]
    values = values[valid]
    if not len(values):
        raise ValueError(
            "No observations have both finite coordinates and finite values"
        )

    theme = THEMES[background.value]
    px_um = pixel_size(xy, int(resolution.value))
    if view.value == "Smoothed surface":
        grid, affine = rasterize(xy, values, px_um, float(smoothing.value))
        finite = grid[np.isfinite(grid)]
    else:
        grid = None
        affine = extent_affine(xy, px_um)
        finite = values[np.isfinite(values)]
    data_min = float(finite.min()) if finite.size else 0.0
    data_max = float(finite.max()) if finite.size else 0.0
    zmin, zmax = min(0.0, data_min), max(0.0, data_max)
    if zmax <= zmin:
        zmax = zmin + 1.0

    if grid is not None:
        x0, y1, px_um, width, height = affine
        shown = grid
        xs = x0 + np.arange(width) * px_um
        ys = y1 - np.arange(height) * px_um
        field_trace = go.Surface(
            x=xs,
            y=ys,
            z=shown,
            surfacecolor=shown,
            colorscale=color_scale.value,
            cmin=zmin,
            cmax=zmax,
            connectgaps=False,
            showscale=True,
            colorbar=colorbar(theme, label),
            contours=dict(
                x=dict(highlight=False),
                y=dict(highlight=False),
                z=dict(highlight=False),
            ),
            lighting=dict(ambient=0.72, diffuse=0.75, specular=0.12, roughness=0.9),
            hoverinfo="x+y+z",
            xhoverformat=".2f",
            yhoverformat=".2f",
            zhoverformat=".3f",
        )
    else:
        order = np.argsort(values, kind="stable")
        field_trace = go.Scatter3d(
            x=xy[order, 0],
            y=xy[order, 1],
            z=values[order],
            mode="markers",
            marker=dict(
                size=point_size.value,
                color=values[order],
                colorscale=color_scale.value,
                cmin=zmin,
                cmax=zmax,
                opacity=0.85,
                showscale=True,
                colorbar=colorbar(theme, label),
            ),
            hoverinfo="x+y+z",
            xhoverformat=".2f",
            yhoverformat=".2f",
            zhoverformat=".3f",
        )

    traces = [field_trace]
    if show_plane.value:
        traces.append(plane_trace(affine, zmin + plane_height.value * (zmax - zmin)))

    span = float(np.ptp(xy, axis=0).max()) or 1.0
    in_plane = np.ptp(xy, axis=0) / span
    figure = go.Figure(traces)
    figure.update_layout(
        font=dict(family="Arial, sans-serif", color=theme["fg"]),
        paper_bgcolor=theme["bg"],
        plot_bgcolor=theme["bg"],
        margin=dict(l=0, r=0, t=58, b=0),
        autosize=True,
        title=dict(
            text=(
                f"{html.escape(STORE.path.name)} · {html.escape(label)}<br>"
                f"<span style='font-size:11px;color:{theme['fg']}99'>"
                f"{html.escape(detail)} · {html.escape(transform_label)}"
                + (
                    f" · {smoothing.value:g} coordinate-unit Gaussian bandwidth"
                    if grid is not None
                    else " · individual observations"
                )
                + "</span>"
            ),
            font=dict(color=theme["fg"], size=15),
            x=0.012,
            xanchor="left",
        ),
        scene=dict(
            xaxis=dict(
                title="centroid x",
                backgroundcolor=theme["zero"],
                gridcolor=theme["grid"],
                color=theme["fg"],
                showbackground=True,
                zerolinecolor=theme["grid"],
                showspikes=False,
            ),
            yaxis=dict(
                title="centroid y",
                backgroundcolor=theme["zero"],
                gridcolor=theme["grid"],
                color=theme["fg"],
                showbackground=True,
                zerolinecolor=theme["grid"],
                showspikes=False,
            ),
            zaxis=dict(
                title=label,
                backgroundcolor=theme["zero"],
                gridcolor=theme["grid"],
                color=theme["fg"],
                showbackground=True,
                zerolinecolor=theme["grid"],
                showspikes=False,
                range=[zmin, zmax],
            ),
            aspectmode="manual",
            aspectratio=dict(
                x=float(in_plane[0]),
                y=float(in_plane[1]),
                z=max(0.02, 0.45 * z_exaggeration.value),
            ),
            camera=camera or DEFAULT_CAMERA,
        ),
        uirevision=str(STORE.path),
    )

    nonzero = int(np.count_nonzero(values))
    if feature_count is None:
        contributor = "one numeric <b>adata.obs</b> field"
    else:
        contributor = (
            f"<b>{feature_count:,}</b> contributing "
            f"feature{'s' if feature_count != 1 else ''}"
        )
    plot_status.object = (
        "<div style='font-size:11px;color:#888'>"
        f"<b>{len(values):,}</b> observations with finite coordinates · "
        f"<b>{nonzero:,}</b> non-zero displayed values<br>"
        f"{contributor} · "
        f"coordinates: <b>{html.escape(coordinate.label)}</b>"
        "</div>"
    )
    return figure


# UI callbacks


def show_error(target: pn.pane.HTML):
    target.object = (
        "<pre style='font-size:10px;color:#e4713b;white-space:pre-wrap'>"
        + html.escape(traceback.format_exc()[-2400:])
        + "</pre>"
    )


def refresh(*_events, reset_camera: bool = False):
    if SUSPEND or STORE is None:
        return
    try:
        plot_pane.object = build_figure(camera=carried_camera(reset=reset_camera))
    except Exception:
        show_error(plot_status)


def rebuild_category_values(*_events, draw: bool = True):
    global SUSPEND
    if STORE is None or not category_field.value:
        return
    options = STORE.category_options(category_field.value)
    SUSPEND = True
    try:
        category_value.options = options
        category_value.value = next(iter(options.values())) if options else None
    finally:
        SUSPEND = False
    if draw:
        refresh()


def filter_feature_options(*_events):
    """Filter the ordinary Select widget without relying on browser autocomplete."""
    global SUSPEND
    if STORE is None or SUSPEND:
        return
    query = feature_search.value.strip().casefold()
    matches = [
        name
        for name in STORE.feature_names
        if not query or query in name.casefold()
    ]
    previous = feature.value
    SUSPEND = True
    try:
        feature.options = matches
        feature.value = (
            previous if previous in matches else (matches[0] if matches else None)
        )
        feature_status.object = (
            f"<div style='font-size:11px;color:#888'>{len(matches):,} of "
            f"{len(STORE.feature_names):,} features shown</div>"
        )
    finally:
        SUSPEND = False
    if feature.value != previous:
        refresh()


def on_mode_change(*_events):
    single_feature = value_mode.value == "Single feature"
    numeric_obs = value_mode.value == "Numeric obs"
    aggregate = value_mode.value == "Aggregate var category"
    matrix_source.visible = not numeric_obs
    feature_search.visible = single_feature
    feature.visible = single_feature
    feature_status.visible = single_feature
    observation_field.visible = numeric_obs
    category_field.visible = aggregate
    category_value.visible = aggregate
    aggregation.visible = aggregate
    refresh()


def on_view_change(*_events):
    points = view.value == "Individual centroids"
    point_size.visible = points
    smoothing.visible = not points
    resolution.visible = not points
    refresh()


def load_h5ad(*_events):
    global STORE, SUSPEND
    try:
        new_store = AnnDataStore(h5ad_path.value)
        SUSPEND = True
        try:
            STORE = new_store
            coordinate_source.options = list(STORE.coordinates)
            coordinate_source.value = next(iter(STORE.coordinates))
            matrix_source.options = STORE.matrix_sources
            matrix_source.value = "X"
            feature_search.value = ""
            feature.options = STORE.feature_names
            feature.value = STORE.feature_names[0]
            feature_status.object = (
                "<div style='font-size:11px;color:#888'>"
                f"{len(STORE.feature_names):,} of "
                f"{len(STORE.feature_names):,} features shown</div>"
            )
            observation_field.options = STORE.observation_fields
            observation_field.value = (
                STORE.observation_fields[0] if STORE.observation_fields else None
            )
            category_field.options = STORE.category_fields
            category_field.value = (
                STORE.category_fields[0] if STORE.category_fields else None
            )
            modes = ["Single feature"]
            if STORE.observation_fields:
                modes.append("Numeric obs")
            if STORE.category_fields:
                modes.append("Aggregate var category")
            value_mode.value = "Single feature"
            value_mode.options = modes
            file_status.object = (
                "<div style='font-size:11px;color:#8bd17c'>"
                f"Loaded <b>{html.escape(STORE.path.name)}</b><br>"
                f"{STORE.adata.n_obs:,} observations × "
                f"{STORE.adata.n_vars:,} features · "
                f"{len(STORE.coordinates)} coordinate source(s) · "
                f"{len(STORE.observation_fields)} numeric obs field(s) · "
                f"{len(STORE.category_fields)} categorical var field(s)"
                "</div>"
            )
        finally:
            SUSPEND = False
        if STORE.category_fields:
            rebuild_category_values(draw=False)
        on_mode_change()
        refresh(reset_camera=True)
    except Exception:
        STORE = None
        show_error(file_status)


def reset_camera(*_events):
    refresh(reset_camera=True)


# Connect controls and assemble the page
load_button.on_click(load_h5ad)
feature_search.param.watch(filter_feature_options, "value")
value_mode.param.watch(on_mode_change, "value")
category_field.param.watch(rebuild_category_values, "value")
view.param.watch(on_view_change, "value")
for widget in (
    coordinate_source,
    matrix_source,
    feature,
    observation_field,
    category_value,
    aggregation,
    transform,
    color_scale,
    background,
    show_plane,
):
    widget.param.watch(refresh, "value")
for slider in (winsor, smoothing, resolution, point_size, z_exaggeration, plane_height):
    slider.param.watch(refresh, "value_throttled")
reset_button.on_click(reset_camera)

if h5ad_path.value:
    load_h5ad()
else:
    file_status.object = (
        "<div style='font-size:11px;color:#888'>Enter the path to an H5AD file, "
        "then click <b>Load H5AD</b>.</div>"
    )

main_controls = pn.Column(
    pn.pane.HTML(
        "<h3 style='margin:0 0 6px 0'>Marker3D</h3>"
        "<div style='font-size:11px;color:#888;margin-bottom:8px'>"
        "Read-only spatial exploration of one AnnData object. Select a matrix feature, "
        "a numeric adata.obs field, or combine features by an adata.var category. "
        "Drag the plot to rotate."
        "</div>"
    ),
    h5ad_path,
    load_button,
    file_status,
    pn.pane.HTML("<hr style='opacity:.25'><b style='font-size:12px'>Data</b>"),
    coordinate_source,
    matrix_source,
    value_mode,
    feature_search,
    feature,
    feature_status,
    observation_field,
    category_field,
    category_value,
    aggregation,
    width=330,
)

advanced_controls = pn.Card(
    view,
    transform,
    winsor,
    smoothing,
    resolution,
    point_size,
    z_exaggeration,
    color_scale,
    background,
    show_plane,
    plane_height,
    reset_button,
    title="Display options",
    collapsed=True,
    width=330,
)



controls = pn.Column(main_controls, advanced_controls, plot_status, width=340)


pn.template.FastListTemplate(
    title=APP_TITLE,
    sidebar=[controls],
    main=[plot_pane],
    theme="dark",
    sidebar_width=360,
).servable()

