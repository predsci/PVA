"""End-to-end: a saved session that embeds a custom colormap renders it
through ``python -m _pva.run --headless`` in a process whose library is
empty (a fresh ``PVA_HOME``)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from _pva.base.custom_colormaps import CustomColormap, CustomColormaps, set_library
from _pva.base.graph import Graph
from _pva.base.nodes.constructors import StackScalarNode
from _pva.base.nodes.leaves import PlotNode
from _pva.base.nodes.plotter import XYZPlotterNode
from _pva.base.nodes.primitives import ManualArrayNode
from _pva.base.session import save_session
from _pva.tests.test_headless import _run_cli


def _valued_plot_graph(cmap: str) -> Graph:
    """Four manual arrays -> Stack Scalar -> Plot (as points) -> XYZ
    Plotter: a valued dataset with no file dependency."""
    graph = Graph()
    n = 24
    columns = {
        "r": np.linspace(1.5, 2.5, n),
        "t": np.linspace(1.2, 1.9, n),
        "p": np.linspace(0.0, 1.0, n),
        "values": np.linspace(0.0, 1.0, n),
    }
    stack_id = graph.add_node(StackScalarNode())
    for port, array in columns.items():
        node = ManualArrayNode()
        node.params.set("values", " ".join(f"{v:.4f}" for v in array))
        node.params.set("unit", {"r": "R_sun", "t": "rad", "p": "rad"}.get(port, ""))
        graph.connect(graph.add_node(node), stack_id, port)
    plot = PlotNode()
    plot.params.set("form", "points")
    plot.params.set("point_size", 25.0)
    plot.params.set("cmap", cmap)
    plot_id = graph.add_node(plot)
    plotter_id = graph.add_node(XYZPlotterNode())
    graph.connect(stack_id, plot_id, "in")
    graph.connect(plot_id, plotter_id, "scene")
    graph.main_plotter_id = plotter_id
    return graph


def _shot(tmp_path: Path, name: str, graph: Graph) -> bytes:
    session = tmp_path / f"{name}.pyv"
    save_session(graph, session)
    out = tmp_path / f"{name}.png"
    result = _run_cli(
        ["--headless", str(session), "--screenshot", str(out), "--size", "160x120"],
        tmp_path,
    )
    assert result.returncode == 0, result.stderr
    with Image.open(out) as img:
        return img.convert("RGB").tobytes()


def test_embedded_colormap_renders_in_a_fresh_library(tmp_path: Path) -> None:
    bands = CustomColormap(
        "bands",
        ((0.0, "#ff0000"), (0.5, "#00ff00"), (1.0, "#0000ff")),
        "step",
    )
    set_library(CustomColormaps([bands], autosave=False))
    custom = _shot(tmp_path, "custom", _valued_plot_graph("@bands"))
    # The subprocess has an empty PVA_HOME: the render can only succeed
    # through the colormap embedded in the .pyv.
    stock = _shot(tmp_path, "stock", _valued_plot_graph("viridis"))
    assert custom != stock
