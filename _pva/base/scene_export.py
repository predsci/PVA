"""glTF scene export for the headless renderer (SCHEMA, "Headless mode").

Qt-free: pyvista, numpy and the standard library only, so the headless
import chain stays clear of PySide6.

:func:`export_scene` writes the plotter's current actors as a JSON glTF
file (pyvista's ``export_gltf``) plus a ``<out>.scene.json`` sidecar
carrying what glTF cannot: per-actor styling (line width, point size,
opacity, colormap samples), the plotter background, and the camera in
VTK (Z-up) coordinates.  A web viewer pairs each glTF mesh node with its
sidecar actor by order.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv

__all__ = ["SceneExport", "export_scene", "colormap_samples"]

#: Colormap samples written per colored actor / scalar bar.
SAMPLE_COUNT = 32

#: The actor rotation pyvista's ``export_gltf`` applies (-90 degrees about
#: X, then -90 about Z) to turn VTK's Z-up into glTF's Y-up; a viewer
#: inverts it to recover VTK coordinates.
ROTATION = "pyvista_export_gltf"


@dataclass(slots=True)
class SceneExport:
    """The result of :func:`export_scene`.

    Parameters
    ----------
    gltf : Path
        The written glTF file.
    sidecar : Path
        The written ``.scene.json`` sidecar.
    actors : list of dict
        The exported actor entries, in glTF mesh-node order.
    skipped : list of dict
        Actors left out of the glTF (volumes).
    """

    gltf: Path
    sidecar: Path
    actors: list[dict[str, Any]] = field(default_factory=list)
    skipped: list[dict[str, Any]] = field(default_factory=list)


def colormap_samples(lut: Any, scalar_range: tuple[float, float]) -> list[list[float]]:
    """``SAMPLE_COUNT`` RGBA rows of ``lut`` evenly spaced over
    ``scalar_range`` (geometrically spaced for a log-scale table)."""
    lo, hi = float(scalar_range[0]), float(scalar_range[1])
    if getattr(lut, "log_scale", False) and lo > 0.0 and hi > 0.0:
        values = np.geomspace(lo, hi, SAMPLE_COUNT)
    else:
        values = np.linspace(lo, hi, SAMPLE_COUNT)
    rgba = np.asarray(lut(values), dtype=float)
    if rgba.max(initial=0.0) > 1.0:
        rgba = rgba / 255.0
    return [[round(float(c), 4) for c in row] for row in rgba]


def _colormap(mapper: Any, title: str) -> dict[str, Any]:
    lut = mapper.lookup_table
    scalar_range = tuple(float(v) for v in mapper.scalar_range)
    cmap = getattr(lut, "cmap", None)
    name = getattr(cmap, "name", None) or str(cmap or "")
    return {
        "name": name,
        "range": list(scalar_range),
        "log": bool(getattr(lut, "log_scale", False)),
        "samples": colormap_samples(lut, scalar_range),
        "title": title,
    }


def _bar_titles(plotter: Any) -> dict[int, str]:
    """Mapper address -> scalar bar title, for every bar the plotter
    tracks."""
    titles: dict[int, str] = {}
    bars = getattr(plotter, "scalar_bars", None)
    by_title = getattr(bars, "_scalar_bar_mappers", {}) or {}
    for title, mappers in by_title.items():
        for mapper in mappers:
            titles[id(mapper)] = str(title)
    return titles


def _is_volume(actor: Any) -> bool:
    return isinstance(actor, pv.Volume)


def _mapped_dataset(actor: Any) -> Any:
    """The dataset ``actor``'s mapper renders, after updating its pipeline.

    A pipeline-connected mapper reads empty until it is updated, so the
    input is pulled explicitly.
    """
    actor.mapper.Update()
    return pv.wrap(actor.mapper.GetInputAsDataSet())


def _cell_array_name(mapper: Any, dataset: Any) -> str | None:
    """The cell-data array ``mapper`` colors by, or ``None`` when it maps
    point data (or nothing)."""
    if not mapper.scalar_visibility:
        return None
    name = str(mapper.array_name or "")
    if not name or name not in dataset.cell_data:
        return None
    mode = str(mapper.scalar_map_mode)
    if mode in ("cell", "cell_field"):
        return name
    if mode == "default" and name not in dataset.point_data:
        return name
    return None


def _with_point_scalars(actor: Any, dataset: Any) -> Any:
    """Move the mapper's cell scalars onto the points before export.

    vtkGLTFExporter writes the colored scalars as one ``COLOR_0`` row per
    vertex, so a mapper that colors by cell data (per-segment line
    colors, a cell-valued surface) would leave a color array shorter than
    ``POSITION`` and an invalid file.  Each point takes the average of
    the cells around it (exact wherever one cell's neighbors share its
    value, as the segments of one field line do), the mapper is pointed
    at the converted copy, and the copy is returned.
    """
    mapper = actor.mapper
    name = _cell_array_name(mapper, dataset)
    if name is None:
        return dataset
    cells = np.asarray(dataset.cell_data[name])
    converted = dataset.cell_data_to_point_data(pass_cell_data=False)
    values = np.asarray(converted.point_data[name])
    if cells.dtype == np.uint8:
        values = np.clip(np.rint(values), 0, 255).astype(np.uint8)
    moved = dataset.copy(deep=False)
    moved.point_data[name] = values
    mapper.SetInputData(moved)
    mapper.scalar_map_mode = "point"
    return moved


def _kind(actor: Any, dataset: Any) -> str:
    """Classify a surface-pipeline actor by its dataset and style."""
    style = str(getattr(actor.prop, "style", "surface")).lower()
    if style == "points":
        return "points"
    if style == "wireframe":
        return "wireframe"
    if isinstance(dataset, pv.PolyData):
        if dataset.n_lines > 0 and dataset.n_faces == 0:
            return "lines"
        if dataset.n_verts > 0 and dataset.n_faces == 0 and dataset.n_lines == 0:
            return "points"
    return "surface"


def _hex(color: Any) -> str:
    return pv.Color(color).hex_rgb


def _entry(
    index: int,
    node_id: int | None,
    title: str,
    actor: Any,
    dataset: Any,
    bar_titles: dict[int, str],
) -> dict[str, Any]:
    mapper = actor.mapper
    prop = actor.prop
    kind = _kind(actor, dataset)
    entry: dict[str, Any] = {
        "index": index,
        "node_id": node_id,
        "title": title,
        "kind": kind,
        "line_width": float(prop.line_width),
        "point_size": float(prop.point_size),
        "opacity": float(prop.opacity),
        "render_points_as_spheres": bool(prop.render_points_as_spheres),
        "render_lines_as_tubes": bool(prop.render_lines_as_tubes),
        "n_points": int(dataset.n_points),
        "n_cells": int(dataset.n_cells),
        "colormap": None,
        "color": None,
    }
    if mapper.scalar_visibility and mapper.color_mode != "direct":
        array = bar_titles.get(id(mapper)) or str(mapper.array_name or "")
        entry["colormap"] = _colormap(mapper, array)
        mapper.interpolate_before_map = False
    elif not mapper.scalar_visibility:
        entry["color"] = [round(float(c), 4) for c in pv.Color(prop.color).float_rgb]
    return entry


def export_scene(
    plotter: Any,
    out: Path,
    *,
    actors: dict[int, Any],
    sun_actor: Any = None,
    titles: dict[int, str] | None = None,
    source: str = "",
    plotter_info: dict[str, Any] | None = None,
) -> SceneExport:
    """Write ``plotter``'s scene to ``out`` (glTF) and ``out`` with the
    suffix ``.scene.json`` (sidecar).

    The plotter is modified: volume actors, scalar bars and the axes
    widget are removed (``export_gltf`` rewrites volume actors in
    place), colormapped mappers stop interpolating scalars before
    mapping so the glTF carries per-vertex ``COLOR_0``, and cell scalars
    move onto the points (:func:`_with_point_scalars`).

    The sidecar ``index`` of each actor is its position among the exported
    meshes.  The glTF exporter writes one mesh node per visible,
    non-empty actor in ``plotter.renderer.actors`` order, so entries are
    collected in that same order with invisible and empty actors skipped.

    Parameters
    ----------
    plotter : pyvista.Plotter
        The rendered plotter.
    out : Path
        The glTF output path.
    actors : dict of int to pyvista.Actor
        Node id -> actor, as the headless viewport tracks them.
    sun_actor : pyvista.Actor, optional
        The sun glyph, exported under the title ``"Sun"``.
    titles : dict of int to str, optional
        Node id -> display title.
    source : str, optional
        The session path recorded in the sidecar.
    plotter_info : dict, optional
        ``id``, ``title``, ``frame`` and ``show_axes`` of the target
        Plotter node.
    """
    out = Path(out)
    titles = titles or {}
    owner = {id(actor): node_id for node_id, actor in actors.items()}
    bar_titles = _bar_titles(plotter)

    exported: list[Any] = []
    entries: list[dict[str, Any]] = []
    skipped: list[dict[str, Any]] = []
    volumes: list[Any] = []
    bars: list[dict[str, Any]] = []

    for name, actor in list(plotter.renderer.actors.items()):
        if not isinstance(actor, (pv.Actor, pv.Volume)):
            continue
        if not actor.GetVisibility():
            continue
        is_sun = sun_actor is not None and actor is sun_actor
        node_id = owner.get(id(actor))
        if is_sun:
            title = "Sun"
        elif node_id is not None:
            title = titles.get(node_id, str(name))
        else:
            title = str(name)
        if _is_volume(actor):
            skipped.append(
                {"node_id": node_id, "title": title, "kind": "volume", "exported": False}
            )
            volumes.append(actor)
            continue
        dataset = _with_point_scalars(actor, _mapped_dataset(actor))
        if dataset.n_cells == 0:
            # vtkGLTFExporter writes no mesh for an empty input, so the
            # actor must not consume an index.
            skipped.append(
                {"node_id": node_id, "title": title, "kind": "empty", "exported": False}
            )
            continue
        entries.append(_entry(len(exported), node_id, title, actor, dataset, bar_titles))
        exported.append(actor)

    for actor in volumes:
        plotter.remove_actor(actor)
    seen: set[str] = set()
    bar_names = set(plotter.scalar_bars.keys())
    for entry in entries:
        cm = entry["colormap"]
        if (
            cm is not None
            and cm["title"] in bar_names
            and cm["title"] not in seen
        ):
            seen.add(cm["title"])
            bars.append({"title": cm["title"], "colormap": cm})
    for title in list(plotter.scalar_bars.keys()):
        plotter.remove_scalar_bar(title, render=False)
    plotter.hide_axes()
    plotter.render()

    plotter.export_gltf(str(out), inline_data=True, rotate_scene=True, save_normals=True)

    camera = plotter.camera
    info = dict(plotter_info or {})
    sidecar_doc = {
        "version": 1,
        "source": source,
        "plotter": {
            "id": info.get("id"),
            "title": info.get("title"),
            "frame": info.get("frame"),
            "background": _hex(plotter.background_color),
            "show_axes": bool(info.get("show_axes", False)),
        },
        "camera": {
            "position": [float(v) for v in camera.position],
            "focal_point": [float(v) for v in camera.focal_point],
            "up": [float(v) for v in camera.up],
            "view_angle": float(camera.view_angle),
            "clipping_range": [float(v) for v in camera.clipping_range],
            "parallel": bool(camera.parallel_projection),
        },
        "rotation": ROTATION,
        "window_size": [int(v) for v in plotter.window_size],
        "scalar_bars": bars,
        "actors": entries,
        "skipped": skipped,
    }
    sidecar = out.with_suffix(".scene.json")
    sidecar.write_text(
        json.dumps(sidecar_doc, sort_keys=True, indent=2) + "\n", encoding="utf-8"
    )
    return SceneExport(gltf=out, sidecar=sidecar, actors=entries, skipped=skipped)
