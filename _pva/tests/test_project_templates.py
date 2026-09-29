"""Tests for base/project_templates.py -- File > New from Template's
project-template discovery (SCHEMA, "GUI surfaces")."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml

import _pva
from _pva.base import Graph
from _pva.base.datafiles import DATASET_LABELS
from _pva.base.nodes.accumulator import AccumulatorNode
from _pva.base.nodes.functions.resample import UpsampleNode
from _pva.base.nodes.functions.unary_functions import Log10Node
from _pva.base.nodes.functions.volume import VolumePatchNode
from _pva.base.nodes.holders import PickMeshHolder, PickPointHolder
from _pva.base.nodes.leaves import CameraNode, PlotNode
from _pva.base.nodes.plotter import PlotterNode, XYZPlotterNode
from _pva.base.nodes.readers import MASFileNode, _FileSourceMixin
from _pva.base.nodes.snapshot import SnapshotNode
from _pva.base.project_templates import (
    scan_project_tree,
    stock_project_templates,
    user_project_templates,
)
from _pva.base.session import EXTENSION, load_session
from _pva.base.templates import (
    TemplateTree,
    instantiate_template,
    load_template,
    stock_groups,
)


def _touch(path: Path, text: str = "x") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


class TestScanProjectTree:
    def test_scan_finds_nested_pyv_sorted_with_stem_labels(self, tmp_path: Path):
        _touch(tmp_path / "zeta.pyv")
        _touch(tmp_path / "alpha.pyv")
        _touch(tmp_path / "Examples" / "mid.pyv")
        tree = scan_project_tree(tmp_path)
        assert [name for name, _ in tree.entries] == ["alpha", "zeta"]
        assert [name for name, _ in tree.folders] == ["Examples"]
        nested = tree.folders[0][1]
        assert [name for name, _ in nested.entries] == ["mid"]

    def test_scan_ignores_other_files_hidden_and_pycache(self, tmp_path: Path):
        _touch(tmp_path / "notes.txt")
        _touch(tmp_path / ".hidden.pyv")
        _touch(tmp_path / "__pycache__" / "cached.pyv")
        assert scan_project_tree(tmp_path) == TemplateTree()

    def test_scan_missing_root_is_empty(self, tmp_path: Path):
        assert scan_project_tree(tmp_path / "nope") == TemplateTree()

    def test_scan_never_opens_files(self, tmp_path: Path):
        _touch(tmp_path / "broken.pyv", "not: [valid yaml")
        tree = scan_project_tree(tmp_path)
        assert [name for name, _ in tree.entries] == ["broken"]


#: The 36 stock project templates' folder -> entry-label lists (alphabetical
#: within each folder, matching :func:`scan_project_tree`'s own sort).
_STOCK_PROJECT_TEMPLATES: dict[str, list[str]] = {
    "Complex Analysis": [
        "Clip by Scalar",
        "Current Sheet Sampled",
        "Ephemeris Log Radius",
        "Intersecting Isosurfaces",
        "J over B",
        "Mesh Filters",
        "Multiple Isosurfaces",
    ],
    "Data Products": [
        "Coronal Hole Map",
        "Current Sheet",
        "Fieldline File",
        "First Axis Slice",
        "Geometry Sampling",
        "RTP Slices (Index)",
        "RTP Slices (Value)",
        "Thomson Sphere",
    ],
    "Fieldline Tracing": [
        "Inter-Domain Trace",
        "Trace (Array Launch Points)",
        "Trace (Default Launch Points)",
        "Trace (Geometry Launch Points)",
        "Trace (Launch Point File)",
    ],
    "Interactivity": [
        "Camera Follows Pick",
        "Click Cloud Trace",
        "Click to Trace",
        "Click to Volume",
        "Spline Builder",
        "Two Plotters (Camera)",
        "Two Plotters (Trace)",
    ],
    "Spacecraft Data": [
        "Ballistic Map",
        "Ephemeris Camera",
        "Ephemeris Plot",
        "In Situ vs Model",
        "Spacecraft Launch Points",
        "Table Time Series",
    ],
    "Time-Dependent": [
        "Ephemeris Sync",
        "Shared Controllers",
        "Vector Field (B)",
    ],
}

#: Project templates whose reader is deliberately left pointed at a blank
#: ``path`` for the user to fill in (SCHEMA, "bring your own file") --
#: exempted from the psi-data-utils/directory rule below, on the strength
#: of their own README documenting the expected columns.
_BYO_PROJECT_TEMPLATES: tuple[str, ...] = (
    "Fieldline Tracing / Trace (Launch Point File)",
    "Spacecraft Data / Ballistic Map",
    "Spacecraft Data / Table Time Series",
)


def _all_labels(tree: TemplateTree) -> set[str]:
    """Every entry's own inner name, anywhere in ``tree`` (unprefixed --
    unlike :meth:`TemplateTree.flat`, which joins ancestor folder names)."""
    labels = {name for name, _ in tree.entries}
    for _folder, subtree in tree.folders:
        labels |= _all_labels(subtree)
    return labels


#: Every stock group's own inner name (Groups ▸ Stock, any folder) -- the
#: "referenced in notes" requirement checks a project template's group
#: names against this set.
_STOCK_GROUP_LABELS: set[str] = _all_labels(stock_groups())


class TestStockProjectTemplates:
    def test_stock_project_templates_discovered(self):
        tree = stock_project_templates()
        assert [name for name, _ in tree.folders] == sorted(_STOCK_PROJECT_TEMPLATES)
        for name, subtree in tree.folders:
            assert [entry for entry, _ in subtree.entries] == _STOCK_PROJECT_TEMPLATES[
                name
            ]
        for path in tree.flat().values():
            assert path.suffix == EXTENSION

    def test_every_stock_project_template_loads_and_is_current_version(self):
        tree = stock_project_templates()
        paths = tree.flat().values()
        assert paths  # sanity: at least one stock project template exists
        for path in paths:
            load_session(path)
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert doc["version"] == _pva.__version__

    @pytest.mark.parametrize(
        "label", list(stock_project_templates().flat()), ids=lambda s: s
    )
    def test_every_stock_project_template_is_well_formed(self, label: str) -> None:
        """Structural checks binding every stock project template (absent
        params already round-trip through the loader -- this asserts
        every template's own graph-level shape)."""
        path = stock_project_templates().flat()[label]
        graph = load_session(path)

        assert graph.main_plotter_id is not None
        plotter = graph.node(graph.main_plotter_id)
        # Every stock project template's main Plotter loads as the
        # renamed "XYZ Plotter" type (the rename fallout rewrote every
        # `type: Plotter` -> `type: XYZ Plotter` in these files).
        assert isinstance(plotter, XYZPlotterNode)

        plotter_ids = {n.id for n in graph.nodes() if isinstance(n, PlotterNode)}
        scene_srcs = {
            edge.src
            for edge in graph.data_edges()
            if edge.dst in plotter_ids and edge.port == "scene"
        }
        for node in graph.nodes():
            if isinstance(node, (PlotNode, CameraNode)):
                assert node.id in scene_srcs, (
                    f"{label}: {type(node).__name__} {node.id} never reaches "
                    "the Plotter's scene port"
                )
            if node.id != graph.main_plotter_id:
                assert node.id in scene_srcs or any(
                    node.id in (e.src, e.dst) for e in graph.data_edges()
                ), f"{label}: node {node.id} is wired to nothing"

        if graph.active_camera_id is not None:
            camera = graph.node(graph.active_camera_id)
            assert isinstance(camera, CameraNode)
            assert bool(camera.params["active"].value) is True

        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        for entry in doc["nodes"]:
            assert "state" not in entry, f"{label}: node {entry['id']} carries state"
            assert "cache_policy" not in entry, (
                f"{label}: node {entry['id']} carries cache_policy"
            )

        free_notes = [n for n in graph.notes() if n.host is None]
        assert free_notes, f"{label}: no free README note"
        assert any(n.body.strip() for n in free_notes), (
            f"{label}: free note body is empty"
        )

        hosted_group_ids = {
            n.host[1] for n in graph.notes() if n.host and n.host[0] == "group"
        }
        for group in graph.groups():
            assert group.id in hosted_group_ids, (
                f"{label}: group {group.id} ({group.name!r}) has no hosted note"
            )

        note_text = "\n".join(n.body for n in free_notes)
        for group in graph.groups():
            if group.name in _STOCK_GROUP_LABELS:
                assert group.name in note_text, (
                    f"{label}: group {group.name!r} matches a stock group "
                    "label but is not named in the free note"
                )

        for node in graph.nodes():
            if isinstance(node, _FileSourceMixin):
                source = node.params["source"].value
                if source == "path":
                    # A bring-your-own-file reader (SCHEMA): allowed only
                    # with a blank path, on a template whose own README
                    # documents the expected columns ("no absolute user
                    # paths in shipped templates").
                    assert label in _BYO_PROJECT_TEMPLATES, (
                        f"{label}: reader {node.id} is in path mode but "
                        f"{label!r} is not a bring-your-own-file template"
                    )
                    assert node.params["path"].value == "", (
                        f"{label}: bring-your-own-file reader {node.id} "
                        "must ship with a blank path"
                    )
                    assert "path" in note_text, (
                        f"{label}: bring-your-own-file reader {node.id} "
                        "needs the word 'path' in the free note"
                    )
                    continue
                assert source in ("psi-data-utils", "directory"), (
                    f"{label}: reader {node.id} is in neither psi-data-utils, "
                    "directory, nor bring-your-own-file (path) mode"
                )
                if source == "directory":
                    # The Time-Dependent folder's policy (SCHEMA): a
                    # directory-mode reader pins an absolute path on a
                    # local volume instead of a psi-data-utils sample --
                    # non-blank directory/pattern and a non-empty
                    # quantities list stand in for the dataset/file
                    # check below.
                    directory = node.params["directory"].value
                    pattern = node.params["pattern"].value
                    quantities = node.params["quantities"].value
                    assert directory, f"{label}: reader {node.id} has a blank directory"
                    assert pattern, f"{label}: reader {node.id} has a blank pattern"
                    assert quantities, (
                        f"{label}: reader {node.id} has an empty quantities list"
                    )
                    assert all(isinstance(entry, dict) for entry in quantities), (
                        f"{label}: reader {node.id} quantities entries must be "
                        "mappings"
                    )
                    continue
                dataset = node.params["dataset"].value
                file_ = node.params["file"].value
                assert dataset, f"{label}: reader {node.id} has a blank dataset"
                assert file_, f"{label}: reader {node.id} has a blank file"
                assert dataset in DATASET_LABELS.values()

    @pytest.mark.parametrize("label", _BYO_PROJECT_TEMPLATES)
    def test_byo_template_loads_and_read_fails_on_blank_path(self, label: str) -> None:
        """Every bring-your-own-file project template loads cleanly with
        its reader's ``path`` left blank, and evaluating it fails with
        the "path is blank" message (SCHEMA, "bring your own file")
        rather than crashing -- the same failure a downstream Read node
        would surface once demanded."""
        path = stock_project_templates().flat()[label]
        graph = load_session(path)
        byo_readers = [
            node
            for node in graph.nodes()
            if isinstance(node, _FileSourceMixin)
            and node.params["source"].value == "path"
        ]
        assert byo_readers, f"{label}: no bring-your-own-file reader found"
        for reader in byo_readers:
            assert reader.params["path"].value == ""
            result = graph.evaluate([reader.id])
            assert reader.id in result.failed, (
                f"{label}: reader {reader.id} did not fail on a blank path"
            )
            assert "path is blank" in str(result.failed[reader.id]), (
                f"{label}: reader {reader.id} failed with an unexpected "
                f"message: {result.failed[reader.id]!r}"
            )

    def test_click_to_volume_wiring(self) -> None:
        """Click to Volume's pick-to-cube chain (SCHEMA § Plotter):
        the Pick Point holder fires off the Plotter's pick_point event,
        its payload feeds Volume Patch's pos port directly, Volume
        Patch's own grid input is the t002 temperature chain, and the
        resulting volume renders through to the Plotter's scene port."""
        path = stock_project_templates().flat()["Interactivity / Click to Volume"]
        graph = load_session(path)

        pick_points = [n for n in graph.nodes() if isinstance(n, PickPointHolder)]
        assert len(pick_points) == 1
        pick_point = pick_points[0]

        volume_patches = [n for n in graph.nodes() if isinstance(n, VolumePatchNode)]
        assert len(volume_patches) == 1
        volume_patch = volume_patches[0]

        event_edges = [
            edge for edge in graph.data_edges() if edge.dst == pick_point.id
        ]
        assert len(event_edges) == 1
        assert event_edges[0].src_port == "pick_point"
        assert isinstance(graph.node(event_edges[0].src), PlotterNode)

        pos_edges = [
            edge
            for edge in graph.data_edges()
            if edge.dst == volume_patch.id and edge.port == "pos"
        ]
        assert len(pos_edges) == 1
        assert pos_edges[0].src == pick_point.id

        x_edges = [
            edge
            for edge in graph.data_edges()
            if edge.dst == volume_patch.id and edge.port == "x"
        ]
        assert len(x_edges) == 1
        assert isinstance(graph.node(x_edges[0].src), Log10Node)
        reader_chain_root = x_edges[0].src
        while True:
            producers = [
                edge for edge in graph.data_edges() if edge.dst == reader_chain_root
            ]
            if not producers:
                break
            reader_chain_root = producers[0].src
        mas_file = graph.node(reader_chain_root)
        assert isinstance(mas_file, MASFileNode)
        assert mas_file.params["file"].value == "t002"

        plotter_ids = {n.id for n in graph.nodes() if isinstance(n, PlotterNode)}
        scene_srcs = {
            edge.src
            for edge in graph.data_edges()
            if edge.dst in plotter_ids and edge.port == "scene"
        }
        volume_plot_ids = [
            edge.dst
            for edge in graph.data_edges()
            if edge.src == volume_patch.id and edge.port == "in"
        ]
        assert len(volume_plot_ids) == 1
        assert volume_plot_ids[0] in scene_srcs


#: Node types that carry a stack payload's own value arrays straight
#: through to their output (Accumulator concatenates, Snapshot passes
#: through, Upsample interpolates) -- a Plot walk continues through
#: any of these but stops at anything else (a point generator such as
#: Spherical Grid builds a fresh, value-less lattice; a Tracer/Trace
#: node replaces the values with its own trace semantics, e.g.
#: polarity, colored separately and left untouched).
_STACK_PRESERVING_TYPES: tuple[type, ...] = (AccumulatorNode, SnapshotNode, UpsampleNode)


def _pick_fed_plots(graph) -> set[int]:
    """Every Plot node id reachable from a Pick Point/Pick Mesh holder
    by following only :data:`_STACK_PRESERVING_TYPES` nodes -- these
    are exactly the Plots whose input would color by the pick's own
    ``hit`` value array under the default ``color_by: values``."""
    plots: set[int] = set()
    seen: set[int] = set()
    stack = [
        node.id
        for node in graph.nodes()
        if isinstance(node, (PickPointHolder, PickMeshHolder))
    ]
    while stack:
        node_id = stack.pop()
        if node_id in seen:
            continue
        seen.add(node_id)
        for edge in graph.consumers(node_id):
            if edge.src_port is not None:
                continue  # the event edge back into the holder itself
            dst_node = graph.node(edge.dst)
            if isinstance(dst_node, PlotNode):
                plots.add(edge.dst)
            elif isinstance(dst_node, _STACK_PRESERVING_TYPES):
                stack.append(edge.dst)
    return plots


def _graph_from_group(path) -> Graph:
    tmpl = load_template(path)
    nodes, edges, _groups = instantiate_template(tmpl)
    graph = Graph()
    for node in nodes:
        graph.add_node(node)
    for src, dst, port, component, src_port in edges:
        graph.connect(nodes[src].id, nodes[dst].id, port, component, src_port=src_port)
    return graph


class TestPickFedPlotsAreSolid:
    """Every pick firing carries a ``hit`` value array (SCHEMA §
    Plotter) -- a Plot fed from a Pick Point/Pick Mesh holder through
    stack-preserving nodes must opt into ``color_by: solid`` or it
    would color by ``hit`` under the default ``color_by: values``."""

    _INTERACTIVITY_TEMPLATES: tuple[str, ...] = tuple(
        f"Interactivity / {name}" for name in _STOCK_PROJECT_TEMPLATES["Interactivity"]
    )
    _INTERACTIVITY_GROUPS: tuple[str, ...] = (
        "Interactivity / Pick to Trace",
        "Interactivity / Spline Builder",
    )

    @pytest.mark.parametrize("label", _INTERACTIVITY_TEMPLATES)
    def test_pick_fed_plots_are_solid_in_project_templates(self, label: str) -> None:
        path = stock_project_templates().flat()[label]
        graph = load_session(path)
        for plot_id in _pick_fed_plots(graph):
            plot = graph.node(plot_id)
            assert plot.params["color_by"].value == "solid", (
                f"{label}: pick-fed Plot {plot_id} is not color_by: solid"
            )

    @pytest.mark.parametrize("label", _INTERACTIVITY_GROUPS)
    def test_pick_fed_plots_are_solid_in_stock_groups(self, label: str) -> None:
        path = stock_groups().flat()[label]
        graph = _graph_from_group(path)
        for plot_id in _pick_fed_plots(graph):
            plot = graph.node(plot_id)
            assert plot.params["color_by"].value == "solid", (
                f"{label}: pick-fed Plot {plot_id} is not color_by: solid"
            )


class TestUserProjectTemplates:
    def test_user_project_templates_default_dir(self, pva_home: Path):
        from _pva.base.paths import templates_dir

        directory = templates_dir()
        _touch(directory / "mine.pyv")
        tree = user_project_templates()
        assert [name for name, _ in tree.entries] == ["mine"]

    def test_missing_dir_is_empty(self, tmp_path: Path):
        assert user_project_templates(tmp_path / "nope") == TemplateTree()


# ---------------------------------------------------------------------------
# Tracing / camera conventions shared by every stock file (both trees)
# ---------------------------------------------------------------------------

_CORONAL_TRACES = ("Trace Forward", "Trace Backward", "Trace Forward & Backward")
_R_SUN = lambda value: {"value": value, "unit": "R_sun"}  # noqa: E731


def _stock_docs() -> list[tuple[str, dict]]:
    docs = []
    for label, path in stock_project_templates().flat().items():
        docs.append(
            (f"template {label}", yaml.safe_load(path.read_text(encoding="utf-8")))
        )
    for label, path in stock_groups().flat().items():
        docs.append(
            (f"group {label}", yaml.safe_load(path.read_text(encoding="utf-8")))
        )
    return docs


@pytest.mark.parametrize(
    "label, doc", _stock_docs(), ids=lambda x: x if isinstance(x, str) else ""
)
def test_stock_file_tracing_conventions(label: str, doc: dict) -> None:
    """User conventions: a fieldline Plot always draws on
    ``axis`` 1; a coronal polarity trace pins r0 = 1 / r1 = 30 R_sun;
    an inter-domain trace pins r0 = 1 / r1 = 236 / atol = 1 R_sun."""
    for node in doc["nodes"]:
        params = node.get("params") or {}
        if node["type"] == "Plot" and params.get("fieldlines") is True:
            assert params.get("axis") == 1, (label, node["title"])
        if node["type"] in _CORONAL_TRACES and params.get("values") == "polarity":
            assert params.get("r0") == _R_SUN(1.0), (label, node["title"])
            assert params.get("r1") == _R_SUN(30.0), (label, node["title"])
        if node["type"] == "Trace Multi Domain":
            assert params.get("r0") == _R_SUN(1.0), (label, node["title"])
            assert params.get("r1") == _R_SUN(236.0), (label, node["title"])
            assert params.get("atol") == _R_SUN(1.0), (label, node["title"])


def test_in_situ_vs_model_lps_producer_is_spacecraft_read_with_br_component() -> None:
    """The Model Sample chain's ``lps`` port
    is fed straight from the (renamed) Spacecraft Read node, whose own
    ``sc`` edge carries ``component: br`` (the single in-situ quantity
    this template selects) -- the former ``Fetch In Situ Data`` type no
    longer exists."""
    path = stock_project_templates().flat()["Spacecraft Data / In Situ vs Model"]
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    by_id = {node["id"]: node for node in doc["nodes"]}
    lps_edge = next(e for e in doc["edges"] if e["port"] == "lps")
    read_node = by_id[lps_edge["src"]]
    assert read_node["type"] == "Spacecraft Read"
    sc_edge = next(e for e in doc["edges"] if e["dst"] == read_node["id"] and e["port"] == "sc")
    assert sc_edge["component"] == "br"
    assert by_id[sc_edge["src"]]["type"] == "Spacecraft"


def test_in_situ_vs_model_converts_model_to_gauss() -> None:
    """The measured Br is in Gauss (cohoweb PHYS_UNITS); the MAS sample
    is in code units (MAS_b), so a Convert node to G sits between the
    points-mode Read node and its Plot (Interpolate folded
    into Read, method=points)."""
    path = stock_project_templates().flat()["Spacecraft Data / In Situ vs Model"]
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    by_id = {node["id"]: node for node in doc["nodes"]}
    convert = next(n for n in doc["nodes"] if n["type"] == "Convert")
    assert convert["params"] == {"unit": "G"}
    producers = {e["dst"]: e for e in doc["edges"] if e["port"] in ("x", "in")}
    source = by_id[producers[convert["id"]]["src"]]
    assert source["type"] == "Read"
    assert source["params"] == {"method": "points"}
    consumer = next(e for e in doc["edges"] if e["src"] == convert["id"])
    assert by_id[consumer["dst"]]["type"] == "Plot"


# ---------------------------------------------------------------------------
# Time-Dependent (real-volume, directory-mode readers)
# ---------------------------------------------------------------------------

#: The Time-Dependent folder's local-volume run (plan decision 6): every
#: directory-mode reader in it points here. Absent (an unmounted data volume), the
#: real-volume checks below are skipped -- everything else in this module
#: (structure, well-formedness, tracing conventions) still runs against the
#: checked-in .pyv text regardless.
ECLIPSE_DIR = os.environ.get("PVA_ECLIPSE_DIR", "/path/to/eclipse_2024_subset1_psp")

#: Both axis modes (table, linear) describe the same 25 hourly steps
#: (sequences 2127-2151) over the same span -- decision 6's binding check.
_ECLIPSE_FIRST_ISO = "2024-03-29T14:00:00"
_ECLIPSE_LAST_ISO = "2024-03-30T14:00:00"
_ECLIPSE_N_SEQUENCES = 25


@pytest.mark.skipif(
    not os.path.isdir(ECLIPSE_DIR), reason="eclipse data volume is not mounted"
)
class TestTimeDependentTemplates:
    """Real-volume checks for the Time-Dependent folder's directory-mode
    templates: load each one through the session loader and evaluate only
    its directory reader node(s) -- no downstream materializer, so no
    network and no volume reads beyond the on-disk directory scan -- and
    assert the on-disk sequence count and time-axis bounds both axis modes
    (table, linear) agree on (plan decision 6)."""

    @pytest.mark.parametrize(
        "label",
        [
            "Time-Dependent / Ephemeris Sync",
            "Time-Dependent / Shared Controllers",
            "Time-Dependent / Vector Field (B)",
        ],
    )
    def test_directory_reader_sequences_and_bounds(self, label: str) -> None:
        from _pva.base.primitives import iso_from_mjd

        path = stock_project_templates().flat()[label]
        graph = load_session(path)
        readers = [
            node
            for node in graph.nodes()
            if isinstance(node, MASFileNode)
            and node.params["source"].value == "directory"
        ]
        assert readers, f"{label}: no directory-mode reader found"
        for reader in readers:
            result = graph.evaluate([reader.id])
            assert reader.id not in result.failed, (
                f"{label}: reader {reader.id} failed: "
                f"{result.failed.get(reader.id)}"
            )
            engine = result.root_payloads[reader.id]
            assert len(engine.sequences) == _ECLIPSE_N_SEQUENCES
            assert iso_from_mjd(engine.time_axis.mjd[0]) == _ECLIPSE_FIRST_ISO
            assert iso_from_mjd(engine.time_axis.mjd[-1]) == _ECLIPSE_LAST_ISO
