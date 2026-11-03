"""Tests for _pva/base/html_export.py: the standalone HTML scene export
behind File ▸ Export ▸ Save as HTML… (SCHEMA, "Capture").

Qt-free; renders through an off-screen pyvista plotter.  Skipped as a
whole when trame-vtk (the serializers + bundled viewer page) is not
installed in the test env.
"""

from __future__ import annotations

import base64
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("trame_vtk")

from _pva.base.html_export import (  # noqa: E402
    HTML_SUFFIXES,
    HtmlExportError,
    export_html,
    scene_payload,
)


@pytest.fixture
def plotter():
    import pyvista as pv

    pl = pv.Plotter(off_screen=True)
    sphere = pv.Sphere()
    sphere["alpha"] = np.linspace(0.0, 1.0, sphere.n_points)
    pl.add_mesh(sphere, scalars="alpha", cmap="viridis")
    pl.add_mesh(pv.Cube().translate((2.0, 0.0, 0.0)), color="red", style="wireframe")
    pl.set_background("#202020")
    pl.render()
    yield pl
    pl.close()


def _payload(page: Path) -> dict:
    """The ``{"hashes", "scene"}`` payload embedded in ``page``."""
    match = re.search(r'const base64Str = "([^"]+)"', page.read_text())
    assert match is not None
    archive = zipfile.ZipFile(io.BytesIO(base64.b64decode(match.group(1))))
    assert archive.namelist() == ["index.json"]
    return json.loads(archive.read("index.json"))


def _types(node: dict) -> set[str]:
    found = {node["type"]}
    for child in node.get("dependencies", []):
        found |= _types(child)
    return found


class TestExportHtml:
    def test_writes_a_self_contained_page_carrying_the_scene(self, plotter, tmp_path):
        out = export_html(plotter.render_window, tmp_path / "scene.html")

        assert out == tmp_path / "scene.html"
        text = out.read_text()
        # The bundled vtk.js viewer plus the one embedded payload.
        assert "window.OfflineLocalView" in text
        assert "OfflineLocalView.load(container, { base64Str })" in text
        payload = _payload(out)
        scene = payload["scene"]
        assert scene["type"].endswith("RenderWindow")
        assert scene["extra"]["vtkRefId"] == scene["id"]
        assert len(scene["extra"]["centerOfRotation"]) == 3
        types = _types(scene)
        assert "vtkPolyData" in types
        assert "vtkLookupTable" in types
        assert "vtkScalarBarActor" in types
        assert payload["hashes"]
        for entry in payload["hashes"].values():
            assert {"hash", "type", "vtk", "content"} <= set(entry)
            assert isinstance(entry["content"], str) and entry["content"]
        # Every array the scene references is carried along.
        referenced = set()

        def walk(node):
            for value in node.get("properties", {}).values():
                items = value if isinstance(value, list) else [value]
                for item in items:
                    if isinstance(item, dict) and "hash" in item:
                        referenced.add(item["hash"])
            for child in node.get("dependencies", []):
                walk(child)

        walk(scene)
        assert referenced <= set(payload["hashes"])

    def test_title_replaces_the_viewer_stock_title_escaped(self, plotter, tmp_path):
        out = export_html(
            plotter.render_window, tmp_path / "scene.html", title="A <b> & B"
        )
        text = out.read_text()
        assert "<title>A &lt;b&gt; &amp; B</title>" in text
        assert "OfflineLocalView</title>" not in text

    def test_stock_title_kept_without_one(self, plotter, tmp_path):
        out = export_html(plotter.render_window, tmp_path / "scene.html")
        assert "OfflineLocalView</title>" in out.read_text()

    def test_html_suffix_appended_unless_present(self, plotter, tmp_path):
        assert export_html(plotter.render_window, tmp_path / "scene") == (
            tmp_path / "scene.html"
        )
        assert export_html(plotter.render_window, tmp_path / "scene.htm") == (
            tmp_path / "scene.htm"
        )
        assert export_html(plotter.render_window, tmp_path / "scene.png") == (
            tmp_path / "scene.png.html"
        )
        assert HTML_SUFFIXES == (".html", ".htm")

    def test_missing_parent_raises_and_leaves_nothing(self, plotter, tmp_path):
        target = tmp_path / "missing" / "scene.html"
        with pytest.raises(OSError):
            export_html(plotter.render_window, target)
        assert not target.parent.exists()

    def test_no_partial_file_survives_a_failed_write(
        self, plotter, tmp_path, monkeypatch
    ):
        from _pva.base import html_export as mod

        def boom(_payload):
            raise RuntimeError("boom")

        monkeypatch.setattr(mod, "_vtksz", boom)
        with pytest.raises(RuntimeError, match="boom"):
            export_html(plotter.render_window, tmp_path / "scene.html")
        assert list(tmp_path.iterdir()) == []


class TestScenePayload:
    def test_render_window_without_a_renderer_raises(self):
        from vtkmodules.vtkRenderingCore import vtkRenderWindow

        with pytest.raises(HtmlExportError, match="no renderer"):
            scene_payload(vtkRenderWindow())

    def test_two_exports_are_independent(self, plotter):
        first = scene_payload(plotter.render_window)
        second = scene_payload(plotter.render_window)
        # A fresh context per call: every actor written in full both times.
        assert _types(first["scene"]) == _types(second["scene"])
        assert set(first["hashes"]) == set(second["hashes"])
