"""Standalone HTML export of a plotter's scene (SCHEMA, "Capture" --
File ▸ Export ▸ Save as HTML…).

Qt-free: the standard library plus trame-vtk's vtk.js scene
serializers, imported lazily inside :func:`scene_payload` so a missing
``trame-vtk`` surfaces as a clear :class:`HtmlExportError` at export
time rather than at app import (the headless import chain stays clear
of it too).

:func:`export_html` walks the plotter's render window with the same
serializers trame's ``VtkLocalView.export`` uses -- every visible
actor's mesh, mapper, property, lookup table / color transfer function,
the scalar bars, axes, lights, camera and background -- packs the
result as the ``index.json``-in-a-zip payload vtk.js's
``OfflineLocalView`` loads, and embeds it base64 into trame-vtk's
bundled ``static_viewer.html``: one self-contained page (vtk.js
included, no network access needed) a user can open in any browser,
drop on a web server (``predsci.com/~user/``) or hand to a colleague.
No trame server is involved -- the serializers are plain Python over
the live VTK objects, so this works from the Qt viewport and from a
headless off-screen plotter alike.

What the page cannot carry: text actors / corner annotations and the
viewport's letterbox bars (vtk.js has no serializer for them -- they
are silently left out), and volumes render through vtk.js's own volume
mapper (close to, not identical to, VTK's).
"""

from __future__ import annotations

import io
import json
import zipfile
from html import escape
from pathlib import Path
from typing import Any

from .errors import PvaError
from .paths import atomic_target

__all__ = ["HtmlExportError", "HTML_SUFFIXES", "scene_payload", "export_html"]

#: Suffixes :func:`export_html` accepts as-is; anything else gets ``.html``.
HTML_SUFFIXES = (".html", ".htm")

#: The ``<title>`` trame-vtk's bundled viewer page ships with --
#: replaced by the caller's ``title`` when one is given.
_VIEWER_TITLE = "VTK.js | Example - OfflineLocalView"


class HtmlExportError(PvaError):
    """Save as HTML could not run: trame-vtk is missing, or the render
    window has nothing serializable."""


def _trame() -> tuple[Any, Any]:
    """trame-vtk's ``serializers`` package and ``vtksz2html`` tool, or
    :class:`HtmlExportError` when the package is not installed."""
    try:
        from trame_vtk.modules.vtk import serializers
        from trame_vtk.tools import vtksz2html
    except ImportError as exc:  # pragma: no cover -- env without trame-vtk
        raise HtmlExportError(
            "Save as HTML needs the trame-vtk package (pip install trame-vtk)"
        ) from exc
    return serializers, vtksz2html


def scene_payload(render_window: Any) -> dict[str, Any]:
    """The standalone ``{"hashes": ..., "scene": ...}`` description of
    ``render_window`` that vtk.js's ``OfflineLocalView`` loads -- what
    trame's ``viewport.geometry.view.get.export`` RPC returns, computed
    here without a server.

    ``scene`` is the serialized render window (renderers, camera,
    lights, view props); ``hashes`` maps every data array the scene
    references to its base64 content.  A fresh
    ``SynchronizationContext`` per call: nothing is cached across
    exports, and the ``ignore_last_dependencies`` flag is set so every
    actor is written in full rather than as a delta against a previous
    push.

    Raises
    ------
    HtmlExportError
        No trame-vtk, no renderer, or a scene the serializers could not
        describe at all (an empty render window still exports: a page
        with just the background).
    """
    serializers, _ = _trame()
    serializers.initialize_serializers()
    renderer = render_window.GetRenderers().GetFirstRenderer()
    if renderer is None:
        raise HtmlExportError("the plotter has no renderer to export")
    camera = renderer.GetActiveCamera()
    context = serializers.SynchronizationContext()
    context.set_ignore_last_dependencies(True)
    try:
        window_id = serializers.reference_id(render_window)
        scene = serializers.serialize(None, render_window, window_id, context, 1)
    finally:
        context.set_ignore_last_dependencies(False)
    if not scene:
        raise HtmlExportError("the scene could not be serialized")
    scene["extra"] = {
        "vtkRefId": window_id,
        "centerOfRotation": [float(v) for v in camera.GetFocalPoint()],
        "camera": serializers.reference_id(camera),
    }
    hashes: dict[str, dict[str, Any]] = {}
    for entry in serializers.extract_array_hash(scene):
        data_hash = entry["hash"]
        if data_hash in hashes:
            continue
        hashes[data_hash] = dict(
            entry, content=context.get_cached_data_array(data_hash, False)
        )
    return {"hashes": hashes, "scene": scene}


def _vtksz(payload: dict[str, Any]) -> bytes:
    """``payload`` as the zipped ``index.json`` the viewer expects."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w") as archive:
        archive.writestr("index.json", json.dumps(payload), zipfile.ZIP_DEFLATED)
    return buffer.getvalue()


def export_html(
    render_window: Any, path: str | Path, *, title: str | None = None
) -> Path:
    """Write ``render_window``'s scene as a standalone HTML page at
    ``path`` and return the written path.

    Parameters
    ----------
    render_window : vtkRenderWindow
        A plotter's ``render_window`` -- rendered at least once (the
        caller renders first, as :meth:`~_pva.views.viewport.
        PlotViewport.screenshot` does).
    path : str or Path
        The destination; a suffix outside :data:`HTML_SUFFIXES` gets
        ``.html`` appended.  The parent directory must exist.
    title : str, optional
        The page's ``<title>`` (HTML-escaped); the viewer's own stock
        title when omitted.

    Written atomically (:func:`~_pva.base.paths.atomic_target`): a
    failed export never leaves a half-written page behind.

    Raises
    ------
    HtmlExportError
        See :func:`scene_payload`.
    OSError
        The page could not be written.
    """
    _, vtksz2html = _trame()
    out = Path(path)
    if out.suffix.lower() not in HTML_SUFFIXES:
        out = out.with_name(out.name + HTML_SUFFIXES[0])
    payload = scene_payload(render_window)
    page = io.StringIO()
    vtksz2html.write_html(_vtksz(payload), page)
    html = page.getvalue()
    if title:
        html = html.replace(
            f"<title>{_VIEWER_TITLE}</title>", f"<title>{escape(title)}</title>", 1
        )
    with atomic_target(out) as tmp:
        tmp.write_text(html, encoding="utf-8")
    return out
