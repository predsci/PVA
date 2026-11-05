"""Tests for base/project_templates.py -- File > New from Template's
project-template discovery (SCHEMA, "GUI surfaces")."""

from __future__ import annotations

import importlib.resources
from pathlib import Path

import pytest
import yaml

import _pva
from _pva.base import Graph
from _pva.base.fileversion import compatible
from _pva.base.datafiles import DATASET_LABELS, catalog
from _pva.base.nodes.accumulator import AccumulatorNode
from _pva.base.nodes.functions.resample import UpsampleNode
from _pva.base.nodes.holders import PickMeshHolder, PickPointHolder
from _pva.base.nodes.leaves import CameraNode, PlotNode
from _pva.base.nodes.plotter import PlotterNode, XYZPlotterNode
from _pva.base.nodes.readers import _FileSourceMixin
from _pva.base.nodes.snapshot import SnapshotNode
from _pva.base.project_templates import (
    scan_project_tree,
    stock_project_templates,
    user_project_templates,
)
from _pva.base.registries import hidden_types
from _pva.base.session import EXTENSION, load_session
from _pva.base.templates import (
    TemplateTree,
    instantiate_template,
    load_template,
    stock_groups,
    template_node_types,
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


#: The stock project templates' entry labels (flat, no folders;
#: alphabetical, matching :func:`scan_project_tree`'s own sort).
_STOCK_PROJECT_TEMPLATES: tuple[str, ...] = (
    "Click to Trace",
    "Coronal Hole Map",
    "Current Sheet",
    "Current Sheet Sampled",
    "Ephemeris Plot",
    "First Axis Slice",
    "In Situ vs Model",
    "Inter-Domain Trace",
    "Longitude-Latitude Grid",
    "RTP Slices (Index)",
    "RTP Slices (Value)",
    "Trace (Default Launch Points)",
    "Trace (Geometry Launch Points)",
)

#: Project templates whose reader is deliberately left pointed at a blank
#: ``path`` for the user to fill in (SCHEMA, "bring your own file") --
#: exempted from the psi-data-utils/directory rule below, on the strength
#: of their own README documenting the expected columns.  The shipped
#: set has none.
_BYO_PROJECT_TEMPLATES: tuple[str, ...] = ()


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


def _write_pyv(path: Path, *types: str) -> Path:
    path.write_text(
        yaml.safe_dump({"nodes": [{"type": name} for name in types]}),
        encoding="utf-8",
    )
    return path


class TestOfferedOnly:
    def test_hides_gated_project_by_default(self, tmp_path: Path):
        _write_pyv(tmp_path / "plain.pyv", "Read")
        _write_pyv(tmp_path / "listen.pyv", "Read", "Speaker")
        tree = scan_project_tree(tmp_path, offered_only=True)
        assert [name for name, _ in tree.entries] == ["plain"]

    def test_shows_gated_project_when_feature_on(self, tmp_path: Path, sonification):
        _write_pyv(tmp_path / "plain.pyv", "Read")
        _write_pyv(tmp_path / "listen.pyv", "Speaker")
        tree = scan_project_tree(tmp_path, offered_only=True)
        assert [name for name, _ in tree.entries] == ["listen", "plain"]

    def test_default_scan_lists_gated_project_without_opening_it(self, tmp_path: Path):
        path = _touch(tmp_path / "listen.pyv", "not: [valid yaml")
        tree = scan_project_tree(tmp_path)
        assert tree.entries == (("listen", path),)

    def test_nested_folder_filtered(self, tmp_path: Path):
        (tmp_path / "Sound").mkdir()
        _write_pyv(tmp_path / "Sound" / "listen.pyv", "Speaker")
        assert scan_project_tree(tmp_path, offered_only=True).is_empty

    def test_stock_projects_have_no_hidden_files_by_default(self):
        root = Path(str(importlib.resources.files("_pva.base") / "stock_templates"))
        listed = {path for _, path in stock_project_templates().iter_paths()}
        for path in root.rglob("*" + EXTENSION):
            flagged = bool(hidden_types(template_node_types(path)))
            assert (path in listed) is not flagged

    def test_stock_projects_list_every_file_when_feature_on(self, sonification):
        root = Path(str(importlib.resources.files("_pva.base") / "stock_templates"))
        listed = {path for _, path in stock_project_templates().iter_paths()}
        assert listed == set(root.rglob("*" + EXTENSION))


class TestStockProjectTemplates:
    def test_stock_project_templates_discovered(self):
        tree = stock_project_templates()
        assert tree.folders == ()
        assert [entry for entry, _ in tree.entries] == list(_STOCK_PROJECT_TEMPLATES)
        for path in tree.flat().values():
            assert path.suffix == EXTENSION

    def test_every_stock_project_template_loads_and_is_current_version(self):
        tree = stock_project_templates()
        paths = tree.flat().values()
        assert paths  # sanity: at least one stock project template exists
        for path in paths:
            load_session(path)
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert compatible(doc["version"])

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
                # Accepted reader sources: psi-data-utils (dataset/file
                # picker), psi-data-utils-run (a whole run's dataset +
                # quantities), and directory.
                assert source in (
                    "psi-data-utils",
                    "psi-data-utils-run",
                    "directory",
                ), (
                    f"{label}: reader {node.id} is in neither psi-data-utils, "
                    "psi-data-utils-run, directory, nor bring-your-own-file "
                    "(path) mode"
                )
                if source == "psi-data-utils-run":
                    dataset = node.params["dataset"].value
                    assert dataset in catalog().run_datasets(
                        node.params["pattern"].value
                    ), f"{label}: reader {node.id} dataset {dataset!r} is not a run"
                    assert node.params["quantities"].value, (
                        f"{label}: reader {node.id} has an empty quantities list"
                    )
                    assert node.params["path"].value == ""
                    continue
                if source == "directory":
                    # A directory-mode reader pins a directory and
                    # pattern instead of a psi-data-utils sample --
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


#: Node types that carry a stack payload's own value arrays straight
#: through to their output (Accumulator concatenates, Snapshot passes
#: through, Upsample interpolates) -- a Plot walk continues through
#: any of these but stops at anything else (a point generator such as
#: Spherical Wedge builds a fresh, value-less lattice; a Tracer/Trace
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

    _INTERACTIVITY_TEMPLATES: tuple[str, ...] = ("Click to Trace",)
    _INTERACTIVITY_GROUPS: tuple[str, ...] = (
        "Interactivity / Pick Line",
        "Interactivity / Pick to Trace",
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

_CORONAL_TRACES = ("Trace Domain",)
_PSI_RSUN = lambda value: {"value": value, "unit": "PSI_rsun"}  # noqa: E731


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


_RETIRED_TRACE_TYPES = ("Trace Forward", "Trace Backward", "Trace Forward & Backward")


@pytest.mark.parametrize(
    "label, doc", _stock_docs(), ids=lambda x: x if isinstance(x, str) else ""
)
def test_stock_file_uses_trace_domain_with_direction(label: str, doc: dict) -> None:
    """No stock node carries a retired trace type name; every Trace
    Domain entry stores its ``direction`` explicitly."""
    for node in doc["nodes"]:
        assert node["type"] not in _RETIRED_TRACE_TYPES, (label, node["title"])
        if node["type"] == "Trace Domain":
            params = node.get("params") or {}
            assert params.get("direction") in (
                "forward",
                "backward",
                "both",
            ), (label, node["title"])


@pytest.mark.parametrize(
    "label, doc", _stock_docs(), ids=lambda x: x if isinstance(x, str) else ""
)
def test_stock_file_tracing_conventions(label: str, doc: dict) -> None:
    """User conventions: a fieldline Plot always draws on
    ``axis`` 1; no trace node pins the polarity boundaries ``r0`` /
    ``r1`` (they derive from the wired Tracer's main mesh, in
    PSI_rsun); an inter-domain trace pins atol = 1 PSI_rsun."""
    for node in doc["nodes"]:
        params = node.get("params") or {}
        if node["type"] == "Plot" and params.get("fieldlines") is True:
            assert params.get("axis") == 1, (label, node["title"])
        if node["type"] in _CORONAL_TRACES or node["type"] == "Trace Multi Domain":
            assert "r0" not in params, (label, node["title"])
            assert "r1" not in params, (label, node["title"])
            unit = (params.get("atol") or {}).get("unit")
            assert unit in (None, "PSI_rsun"), (label, node["title"])
        if node["type"] == "Trace Multi Domain":
            assert params.get("atol") == _PSI_RSUN(1.0), (label, node["title"])


def test_in_situ_vs_model_lps_producer_is_spacecraft_read_with_br_component() -> None:
    """The Model Sample chain's ``lps`` port
    is fed straight from the (renamed) Spacecraft Read node, whose own
    ``sc`` edge carries ``component: br`` (the single in-situ quantity
    this template selects) -- the former ``Fetch In Situ Data`` type no
    longer exists."""
    path = stock_project_templates().flat()["In Situ vs Model"]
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
    path = stock_project_templates().flat()["In Situ vs Model"]
    doc = yaml.safe_load(path.read_text(encoding="utf-8"))
    by_id = {node["id"]: node for node in doc["nodes"]}
    convert = next(n for n in doc["nodes"] if n["type"] == "Convert")
    assert convert["params"] == {"unit": "G", "target": ["sampled"]}
    producers = {e["dst"]: e for e in doc["edges"] if e["port"] in ("x", "in")}
    source = by_id[producers[convert["id"]]["src"]]
    assert source["type"] == "Read"
    assert source["params"] == {"method": "points"}
    consumer = next(e for e in doc["edges"] if e["src"] == convert["id"])
    assert by_id[consumer["dst"]]["type"] == "Plot"


# ---------------------------------------------------------------------------
# Stock project templates gated behind the sonification feature
# ---------------------------------------------------------------------------

_GATED_STOCK_PROJECT_TEMPLATES: tuple[str, ...] = (
    "(Sonification) In Situ vs Model",
    "(Sonification) Null Point Notes",
    "(Sonification) Slice Chords",
    "(Sonification) Velocity Profile",
)


#: The stock listing as seen at collection time (module import).
_COLLECTED: set[str] = set(stock_project_templates().flat())


def _stock_project_root() -> Path:
    return Path(str(importlib.resources.files("_pva.base") / "stock_templates"))


class TestGatedStockProjectTemplates:
    def test_collection_time_listing_ignores_the_callers_environment(self):
        assert not _COLLECTED & set(_GATED_STOCK_PROJECT_TEMPLATES)

    def test_gated_titles_are_exactly_the_four(self):
        gated = {
            path.stem
            for path in _stock_project_root().rglob("*" + EXTENSION)
            if hidden_types(template_node_types(path))
        }
        assert gated == set(_GATED_STOCK_PROJECT_TEMPLATES)

    def test_absent_from_the_default_tree(self):
        listed = {name for name, _ in stock_project_templates().iter_paths()}
        assert not listed & set(_GATED_STOCK_PROJECT_TEMPLATES)

    @pytest.mark.parametrize("label", _GATED_STOCK_PROJECT_TEMPLATES)
    def test_gated_template_is_well_formed(self, label: str, sonification) -> None:
        from _pva.base.nodes.sonification import SpeakerNode

        path = stock_project_templates().flat()[label]
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert compatible(doc["version"])
        graph = load_session(path)

        assert isinstance(graph.node(graph.main_plotter_id), XYZPlotterNode)
        plotter_ids = {n.id for n in graph.nodes() if isinstance(n, PlotterNode)}
        scene_srcs = {
            edge.src
            for edge in graph.data_edges()
            if edge.dst in plotter_ids and edge.port == "scene"
        }
        for node in graph.nodes():
            if isinstance(node, PlotNode):
                assert node.id in scene_srcs, f"{label}: Plot {node.id} not in scene"
            if node.id != graph.main_plotter_id:
                assert node.id in scene_srcs or any(
                    node.id in (e.src, e.dst) for e in graph.data_edges()
                ), f"{label}: node {node.id} is wired to nothing"

        speakers = [n for n in graph.nodes() if isinstance(n, SpeakerNode)]
        assert speakers, f"{label}: no Speaker"
        for speaker in speakers:
            assert any(e.dst == speaker.id for e in graph.data_edges()), (
                f"{label}: Speaker {speaker.id} has no connected input"
            )

        for entry in doc["nodes"]:
            assert "state" not in entry and "cache_policy" not in entry
        free_notes = [n for n in graph.notes() if n.host is None]
        assert any(n.body.strip() for n in free_notes)
        hosted = {n.host[1] for n in graph.notes() if n.host and n.host[0] == "group"}
        for group in graph.groups():
            assert group.id in hosted, f"{label}: group {group.name!r} has no note"
