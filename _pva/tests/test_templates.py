"""Tests for base/templates.py -- named, reusable subgraph snapshots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from _pva.base import Array, Graph, SessionError, ValidationError
from _pva.base.datafiles import DATASET_LABELS, catalog
from _pva.base.fileversion import compatible
from _pva.base.nodes.generators import TracerNode
from _pva.base.nodes.readers import (
    MASFileNode,
    POT3DFileNode,
)
from _pva.base.nodes.snapshot import SnapshotNode
from _pva.base.registries import hidden_types
from _pva.tests.helpers import PathSource, mas_reader_node, point_stack
from _pva.base.templates import (
    TEMPLATE_EXTENSION,
    TEMPLATE_VERSION,
    Template,
    TemplateEdge,
    TemplateGroup,
    TemplateNode,
    TemplateTree,
    delete_template,
    instantiate_template,
    load_template,
    rename_template,
    save_template,
    scan_template_tree,
    slugify,
    stock_groups,
    stock_groups_dir,
    template_from_doc,
    template_from_graph,
    template_node_types,
    template_offered,
    template_to_doc,
    user_groups,
)


# ---------------------------------------------------------------------------
# scan_template_tree / TemplateTree
# ---------------------------------------------------------------------------


def _make_tmpl(directory: Path, name: str) -> Path:
    return save_template(
        Template(
            name=name,
            nodes=(TemplateNode(type="File", title="File", position=(0.0, 0.0)),),
            edges=(),
        ),
        directory,
    )


class TestScanTemplateTree:
    def test_missing_root_is_empty(self, tmp_path: Path):
        tree = scan_template_tree(tmp_path / "nope")
        assert tree == TemplateTree()
        assert tree.is_empty

    def test_nested_folders_and_sorted_entries(self, tmp_path: Path):
        readers = tmp_path / "Readers"
        readers.mkdir()
        _make_tmpl(tmp_path, "Zeta")
        _make_tmpl(tmp_path, "Alpha")
        _make_tmpl(readers, "MAS Reader")
        _make_tmpl(readers, "Custom Reader")
        (tmp_path / "notes.txt").write_text("hi")
        tree = scan_template_tree(tmp_path)
        assert [name for name, _ in tree.folders] == ["Readers"]
        assert [name for name, _ in tree.entries] == ["Alpha", "Zeta"]
        readers_tree = tree.folders[0][1]
        assert [name for name, _ in readers_tree.entries] == [
            "Custom Reader",
            "MAS Reader",
        ]

    def test_hidden_and_pycache_dirs_skipped(self, tmp_path: Path):
        (tmp_path / ".hidden").mkdir()
        _make_tmpl(tmp_path / ".hidden", "Ghost")
        (tmp_path / "__pycache__").mkdir()
        _make_tmpl(tmp_path / "__pycache__", "Ghost2")
        _make_tmpl(tmp_path, "Visible")
        tree = scan_template_tree(tmp_path)
        assert tree.folders == ()
        assert [name for name, _ in tree.entries] == ["Visible"]

    def test_empty_subfolder_chain_is_empty(self, tmp_path: Path):
        deep = tmp_path / "a" / "b"
        deep.mkdir(parents=True)
        tree = scan_template_tree(tmp_path)
        assert tree.is_empty


def _make_speaker_tmpl(directory: Path, name: str) -> Path:
    return save_template(
        Template(
            name=name,
            nodes=(TemplateNode(type="Speaker", title="Speaker", position=(0.0, 0.0)),),
            edges=(),
        ),
        directory,
    )


class TestOfferedOnly:
    def test_template_node_types_pyvt(self, tmp_path: Path):
        path = _make_speaker_tmpl(tmp_path, "Listen")
        assert template_node_types(path) == ("Speaker",)

    def test_template_node_types_pyv(self, tmp_path: Path):
        path = tmp_path / "proj.pyv"
        path.write_text(
            yaml.safe_dump({"nodes": [{"type": "Read"}, {"type": "Speaker"}]}),
            encoding="utf-8",
        )
        assert template_node_types(path) == ("Read", "Speaker")

    def test_malformed_file_raises(self, tmp_path: Path):
        path = tmp_path / "bad.pyvt"
        path.write_text("just text", encoding="utf-8")
        with pytest.raises(SessionError):
            template_node_types(path)

    def test_offered_only_hides_gated_group_by_default(self, tmp_path: Path):
        _make_tmpl(tmp_path, "Plain")
        _make_speaker_tmpl(tmp_path, "Listen")
        tree = scan_template_tree(tmp_path, offered_only=True)
        assert [name for name, _ in tree.entries] == ["Plain"]

    def test_offered_only_shows_gated_group_when_feature_on(
        self, tmp_path: Path, sonification
    ):
        _make_tmpl(tmp_path, "Plain")
        _make_speaker_tmpl(tmp_path, "Listen")
        tree = scan_template_tree(tmp_path, offered_only=True)
        assert [name for name, _ in tree.entries] == ["Listen", "Plain"]

    def test_not_offered_only_never_hides(self, tmp_path: Path):
        _make_speaker_tmpl(tmp_path, "Listen")
        tree = scan_template_tree(tmp_path)
        assert [name for name, _ in tree.entries] == ["Listen"]
        assert not template_offered(tree.entries[0][1])

    def test_nested_folder_filtered(self, tmp_path: Path):
        (tmp_path / "Sound").mkdir()
        _make_speaker_tmpl(tmp_path / "Sound", "Listen")
        tree = scan_template_tree(tmp_path, offered_only=True)
        assert tree.is_empty
        assert tree.folders == ()

    def test_folder_with_an_offered_entry_is_kept(self, tmp_path: Path):
        (tmp_path / "Sound").mkdir()
        _make_speaker_tmpl(tmp_path / "Sound", "Listen")
        _make_tmpl(tmp_path / "Sound", "Plain")
        tree = scan_template_tree(tmp_path, offered_only=True)
        assert [name for name, _ in tree.folders] == ["Sound"]
        assert [name for name, _ in tree.folders[0][1].entries] == ["Plain"]

    def test_stock_groups_have_no_hidden_files_by_default(self):
        listed = {path for _, path in stock_groups().iter_paths()}
        for path in stock_groups_dir().rglob("*" + TEMPLATE_EXTENSION):
            flagged = bool(hidden_types(template_node_types(path)))
            assert (path in listed) is not flagged

    def test_stock_groups_list_every_file_when_feature_on(self, sonification):
        listed = {path for _, path in stock_groups().iter_paths()}
        assert listed == set(stock_groups_dir().rglob("*" + TEMPLATE_EXTENSION))


class TestTemplateTree:
    def test_flat_labels_are_slash_joined_depth_first(self):
        leaf_a = TemplateTree(entries=(("Alpha", Path("a.pyvt")),))
        tree = TemplateTree(
            folders=(("Readers", leaf_a),),
            entries=(("Tracer", Path("tracer.pyvt")),),
        )
        assert tree.flat() == {
            "Readers / Alpha": Path("a.pyvt"),
            "Tracer": Path("tracer.pyvt"),
        }

    def test_iter_paths_matches_flat(self):
        leaf = TemplateTree(entries=(("Alpha", Path("a.pyvt")),))
        tree = TemplateTree(folders=(("Readers", leaf),))
        assert dict(tree.iter_paths()) == tree.flat()

    def test_is_empty_true_for_default(self):
        assert TemplateTree().is_empty

    def test_is_empty_false_with_an_entry(self):
        tree = TemplateTree(entries=(("X", Path("x.pyvt")),))
        assert not tree.is_empty


# ---------------------------------------------------------------------------
# Stock groups
# ---------------------------------------------------------------------------


class TestStockGroups:
    def test_stock_groups_discovered(self):
        tree = stock_groups()
        assert [name for name, _ in tree.entries] == []
        assert [name for name, _ in tree.folders] == [
            "Fields",
            "Interactivity",
            "Maps",
            "Slices",
            "Spacecraft",
            "Surfaces",
            "Tracing",
        ]
        interactivity = tree.folders[1][1]
        assert [name for name, _ in interactivity.entries] == [
            "Pick Line",
            "Pick to Trace",
        ]
        maps = tree.folders[2][1]
        assert [name for name, _ in maps.entries] == ["Coronal Hole Map"]
        slices = tree.folders[3][1]
        assert [name for name, _ in slices.entries] == [
            "Phi Slice (Scaled)",
            "Radial Slice",
            "Radial Slice (Value)",
            "Theta Slice (Scaled)",
        ]
        spacecraft = tree.folders[4][1]
        assert [name for name, _ in spacecraft.entries] == ["Ephemeris"]
        surfaces = tree.folders[5][1]
        assert [name for name, _ in surfaces.entries] == [
            "Current Sheet",
            "Isosurfaces",
        ]
        tracing = tree.folders[6][1]
        assert [name for name, _ in tracing.entries] == [
            "Inter-Domain Trace",
            "Trace Forward",
            "Trace Forward & Backward",
        ]
        assert len(tree.flat()) == 18
        for path in tree.flat().values():
            assert path.suffix == TEMPLATE_EXTENSION

    def test_every_stock_template_is_current_version(self):
        import yaml

        tree = stock_groups()
        paths = tree.flat().values()
        assert paths  # sanity: at least one stock template exists
        for path in paths:
            # template_from_doc (called by load_template) already
            # enforces that 'groups' parses -- a malformed groups list
            # would raise SessionError before this line.
            load_template(path)
            doc = yaml.safe_load(path.read_text(encoding="utf-8"))
            assert compatible(doc["version"])

    #: Stock groups whose reader is deliberately left pointed at a blank
    #: ``path`` for the user to fill in (SCHEMA, "bring your own file") --
    #: exempted from the psi-data-utils pin below, on the strength of the
    #: group's own name/note text documenting the expected columns.
    _BYO_STOCK_GROUPS: tuple[str, ...] = ()

    def test_every_stock_group_reader_is_psi_pinned(self):
        """Every stock group's Reader node(s) are pinned to a
        psi-data-utils dataset/file pair (the former File primitive's
        source/dataset/file surface is folded directly into each
        Reader) -- ``dataset`` is one of :data:`DATASET_LABELS`'s
        values, and neither ``dataset`` nor ``file`` is blank (a
        ``psi-data-utils-run`` reader instead pins ``dataset`` and a
        non-empty ``quantities`` with no path) -- except
        a bring-your-own-file group (:attr:`_BYO_STOCK_GROUPS`), whose
        reader instead ships ``source: path`` with a blank ``path`` and
        the word "path" in its own name or note text."""
        for label, path in stock_groups().flat().items():
            tmpl = load_template(path)
            for node in tmpl.nodes:
                params = node.params or {}
                if "source" not in params:
                    continue  # not a reader
                if params.get("source") == "path":
                    assert label in self._BYO_STOCK_GROUPS, (
                        f"{path}: reader is in path mode but {label!r} is not "
                        "a bring-your-own-file group"
                    )
                    assert params.get("path", "") == "", (
                        f"{path}: bring-your-own-file reader must ship with "
                        "a blank path"
                    )
                    note_text = "\n".join(note.body for note in tmpl.notes)
                    assert "path" in tmpl.name or "path" in note_text, (
                        f"{path}: bring-your-own-file group needs the word "
                        "'path' in its name or note text"
                    )
                    continue
                if params.get("source") == "psi-data-utils-run":
                    assert params.get("dataset") in catalog().run_datasets(
                        "{var}{seq:03d}.h5"
                    ), path
                    assert params.get("quantities"), (
                        f"{path}: {node.type} has no quantities"
                    )
                    assert not params.get("path"), path
                    assert not params.get("directory"), path
                    continue
                assert params.get("source") == "psi-data-utils", path
                dataset = params.get("dataset")
                file_ = params.get("file")
                assert dataset, f"{path}: {node.type} has a blank dataset"
                assert file_, f"{path}: {node.type} has a blank file"
                assert dataset in DATASET_LABELS.values(), path

    def test_current_sheet_plot_colors_by_solid(self):
        # color_by defaults to 'values' (SCHEMA § Plot relevance) -- a
        # pre-feature template that relied on a set `color` must opt
        # into solid mode explicitly to keep coloring the same way.
        tmpl = load_template(stock_groups().flat()["Surfaces / Current Sheet"])
        plot = next(n for n in tmpl.nodes if n.type == "Plot")
        assert plot.params is not None
        assert plot.params["color_by"] == "solid"

    @pytest.mark.parametrize("label", sorted(stock_groups().flat()))
    def test_every_stock_template_instantiates_and_connects(self, label):
        """Every stock template's nodes add cleanly to a fresh graph
        and every recorded edge (component + src_port) connects --
        validates every port name and kind rule at test time."""
        tmpl = load_template(stock_groups().flat()[label])
        nodes, edges, groups = instantiate_template(tmpl)
        graph = Graph()
        for node in nodes:
            graph.add_node(node)
        for src, dst, port, component, src_port in edges:
            graph.connect(
                nodes[src].id, nodes[dst].id, port, component, src_port=src_port
            )

    def test_stock_template_loads_with_default_port_sides(self):
        # A stock .pyvt without a "ports" key parses every node with
        # the node class's own constructor defaults.
        tmpl = load_template(stock_groups().flat()["Surfaces / Isosurfaces"])
        assert all(n.input_side == "left" for n in tmpl.nodes)
        assert all(n.output_side == "right" for n in tmpl.nodes)

    def test_trace_loads_and_instantiates(self):
        direction = "Forward"
        # One MAS File on the run source feeds the Tracer through
        # component edges.
        tmpl = load_template(stock_groups().flat()[f"Tracing / Trace {direction}"])
        nodes, edges, groups = instantiate_template(tmpl)
        assert [type(n).__name__ for n in nodes] == [
            "MASFileNode",
            "TracerNode",
            "TraceDomainNode",
            "PlotNode",
        ]
        assert nodes[0].title == "Coronal run"
        # The coronal trace ships polarity line values and the Plot's
        # matching polarity coloring (PlotNode.evaluate requires both).
        # Forward launches at the inner boundary.
        assert nodes[2].params["direction"].value == "forward"
        assert nodes[2].params["r"].value == 1.0
        assert nodes[2].params["values"].value == "polarity"
        # The polarity boundaries are never pinned: they derive from the
        # wired Tracer's main mesh (PSI_rsun) at refresh time.
        assert nodes[2].params["r0"].value is None
        assert nodes[2].params["r1"].value is None
        assert nodes[2].params["r0"].unit == "PSI_rsun"
        assert nodes[3].params["form"].value == "splines"
        assert nodes[3].params["fieldlines"].value is True
        assert nodes[3].params["polarity"].value is True
        assert nodes[3].params["axis"].value == 1
        graph = Graph()
        for node in nodes:
            graph.add_node(node)
        for src, dst, port, component, src_port in edges:
            graph.connect(
                nodes[src].id, nodes[dst].id, port, component, src_port=src_port
            )
        assert {(e.src, e.port) for e in graph.producers(nodes[1].id)} == {
            (nodes[0].id, "br"),
            (nodes[0].id, "bt"),
            (nodes[0].id, "bp"),
        }

    def test_stock_groups_have_no_readers_folder_and_a_fields_folder(self):
        tree = stock_groups()
        folders = dict(tree.folders)
        assert "Fields" in folders
        assert "Readers" not in folders
        assert [name for name, _ in folders["Fields"].entries] == [
            "B Vector Field",
            "J Vector Field",
            "J over B",
            "Null Points",
            "V Vector Field",
        ]

    def test_stock_groups_use_the_run_source_for_fields(self):
        checked = 0
        for label, path in stock_groups().flat().items():
            tmpl = load_template(path)
            types = {n.type for n in tmpl.nodes}
            if not types & {"Tracer", "Vector Field"}:
                continue
            checked += 1
            for node in tmpl.nodes:
                if node.type != "MAS File":
                    continue
                assert node.params["source"] == "psi-data-utils-run", label
                assert node.params["quantities"], label
            field_idx = {
                i for i, n in enumerate(tmpl.nodes) if n.type in ("Tracer", "Vector Field")
            }
            field_edges = [e for e in tmpl.edges if e.dst in field_idx]
            assert field_edges, label
            assert all(e.component for e in field_edges), label
        assert checked == 10

    def test_inter_domain_trace_ships_polarity(self):
        tmpl = load_template(stock_groups().flat()["Tracing / Inter-Domain Trace"])
        nodes, _edges, groups = instantiate_template(tmpl)
        trace = next(n for n in nodes if n.type_name == "Trace Multi Domain")
        plot = next(n for n in nodes if n.type_name == "Plot")
        assert trace.params["r"].value == 1.0
        assert trace.params["values"].value == "polarity"
        # r0/r1 are never pinned (derived from the coronal inner / the
        # heliospheric outer main-mesh radius, PSI_rsun); atol 1 PSI_rsun
        # at those shells.
        assert trace.params["r0"].value is None
        assert trace.params["r1"].value is None
        assert trace.params["atol"].value == 1.0
        assert trace.params["atol"].unit == "PSI_rsun"
        assert trace.params["r_interface"].value == 30.0
        assert plot.params["form"].value == "splines"
        assert plot.params["fieldlines"].value is True
        assert plot.params["polarity"].value is True
        assert plot.params["axis"].value == 1
        assert len(groups) == 2


# ---------------------------------------------------------------------------
# Round trip from a live graph
# ---------------------------------------------------------------------------


class TestTemplateFromGraph:
    def _wired_pair(self) -> tuple[Graph, MASFileNode, POT3DFileNode]:
        """Two independent reader nodes: readers hold their own
        path directly (``_FileSourceMixin``), so there is no File ->
        Reader wiring left to demonstrate -- this exercises multi-node
        template capture (relative positions, params/lock/cache_policy,
        port sides) with two distinct reader types instead."""
        graph = Graph()
        a = mas_reader_node("/data/br.h5")
        a.position = (50.0, 100.0)
        b = POT3DFileNode()
        b.position = (300.0, 130.0)
        graph.add_node(a)
        graph.add_node(b)
        return graph, a, b

    def test_pinned_quiet_port_survives_a_template_round_trip(self):
        from _pva.base.nodes.leaves import PlotNode

        graph = Graph()
        plot = PlotNode()
        graph.add_node(plot)
        graph.expose_port(plot.id, "colors")
        tmpl = template_from_graph(graph, [plot.id], "Pinned")
        assert tmpl.nodes[0].exposed == ("colors",)
        nodes, _edges, _groups = instantiate_template(tmpl)
        (clone,) = nodes
        assert clone.is_exposed("colors")

    def test_per_port_sides_survive_a_template_round_trip(self, tmp_path: Path):
        from _pva.base.nodes.functions.conditionals import ApplyNode

        graph = Graph()
        node = ApplyNode()
        node.set_port_side("operand", "top")
        graph.add_node(node)
        tmpl = template_from_graph(graph, [node.id], "Sides")
        assert tmpl.nodes[0].port_sides == {"operand": "top"}

        doc = template_to_doc(tmpl)
        assert doc["nodes"][0]["port_sides"] == {"operand": "top"}
        assert doc["nodes"][0]["ports"] == {"inputs": "left", "outputs": "right"}

        path = save_template(tmpl, tmp_path)
        loaded = load_template(path)
        assert loaded.nodes[0].port_sides == {"operand": "top"}
        (clone,), _edges, _groups = instantiate_template(loaded)
        assert clone.effective_input_side("operand") == "top"
        assert clone.effective_input_side("x") == "left"

    def test_template_without_overrides_has_no_port_sides_key(self):
        graph = Graph()
        from _pva.base.nodes.functions.conditionals import ApplyNode

        node = ApplyNode()
        graph.add_node(node)
        tmpl = template_from_graph(graph, [node.id], "Plain")
        assert tmpl.nodes[0].port_sides is None
        assert "port_sides" not in template_to_doc(tmpl)["nodes"][0]

    def test_relative_positions(self):
        graph, a, b = self._wired_pair()
        tmpl = template_from_graph(graph, [a.id, b.id], "Pair")
        by_type = {n.type: n for n in tmpl.nodes}
        assert by_type["MAS File"].position == (0.0, 0.0)
        assert by_type["POT3D File"].position == (250.0, 30.0)

    def test_params_locks_cache_policy_captured(self):
        graph, a, b = self._wired_pair()
        a.cache_policy = "always"
        tmpl = template_from_graph(graph, [a.id, b.id], "Pair")
        by_type = {n.type: n for n in tmpl.nodes}
        assert by_type["MAS File"].params["path"] == "/data/br.h5"
        assert by_type["MAS File"].cache_policy == "always"

    def test_internal_edges_only(self):
        # Tracer has three independent reader ports (br/bt/bp): selecting
        # only two of the three wired sources leaves one edge crossing
        # the selection boundary, which must be excluded.
        graph = Graph()
        br, bt, bp, tracer = MASFileNode(), MASFileNode(), MASFileNode(), TracerNode()
        for node in (br, bt, bp, tracer):
            graph.add_node(node)
        graph.connect(br.id, tracer.id, "br")
        graph.connect(bt.id, tracer.id, "bt")
        graph.connect(bp.id, tracer.id, "bp")  # bp stays outside the selection
        tmpl = template_from_graph(graph, [br.id, bt.id, tracer.id], "Partial")
        assert len(tmpl.edges) == 2
        ports = {edge.port for edge in tmpl.edges}
        assert ports == {"br", "bt"}

    def test_src_port_kept(self):
        from _pva.base.nodes.accumulator import AccumulatorNode
        from _pva.base.nodes.plotter import XYZPlotterNode

        graph = Graph()
        plotter, accumulator = XYZPlotterNode(), AccumulatorNode()
        graph.add_node(plotter)
        graph.add_node(accumulator)
        graph.connect(plotter.id, accumulator.id, "x", src_port="pick_point")
        tmpl = template_from_graph(graph, [plotter.id, accumulator.id], "Evt")
        (edge,) = tmpl.edges
        assert edge.src_port == "pick_point"

    def test_component_kept(self):
        from _pva.base.nodes.functions.augmenters import ConcatenateNode
        from _pva.base.nodes.primitives import ManualArrayNode

        graph = Graph()
        src, cat = ManualArrayNode(), ConcatenateNode()
        src.params.set("values", "1 2 3")
        graph.add_node(src)
        graph.add_node(cat)
        graph.connect(src.id, cat.id, "a", component="scale")
        tmpl = template_from_graph(graph, [src.id, cat.id], "Comp")
        (edge,) = tmpl.edges
        assert edge.component == "scale"

    def test_snapshot_member_refused(self):
        graph = Graph()
        snap = SnapshotNode(Array(np.arange(3.0)))
        graph.add_node(snap)
        with pytest.raises(ValidationError, match="captured state"):
            template_from_graph(graph, [snap.id], "Bad")

    def test_empty_members_refused(self):
        graph = Graph()
        with pytest.raises(ValidationError, match="at least one member"):
            template_from_graph(graph, [], "Bad")

    def test_unknown_member_refused(self):
        graph = Graph()
        with pytest.raises(ValidationError, match="unknown member"):
            template_from_graph(graph, [999_999], "Bad")

    def test_port_sides_captured(self):
        graph, a, b = self._wired_pair()
        a.set_port_sides("top", "bottom")
        tmpl = template_from_graph(graph, [a.id, b.id], "Pair")
        by_type = {n.type: n for n in tmpl.nodes}
        assert by_type["MAS File"].input_side == "top"
        assert by_type["MAS File"].output_side == "bottom"
        assert by_type["POT3D File"].input_side == "left"  # unset: node default
        assert by_type["POT3D File"].output_side == "right"


# ---------------------------------------------------------------------------
# template_from_graph: captured state -- discard vs refuse
# ---------------------------------------------------------------------------


class TestTemplateStateDiscard:
    def test_template_from_graph_holder_with_captured_state_discards(self):
        from _pva.base.nodes.holders import PickPointHolder
        from _pva.base.nodes.plotter import XYZPlotterNode

        graph = Graph()
        plotter, holder = XYZPlotterNode(), PickPointHolder()
        graph.add_node(plotter)
        graph.add_node(holder)
        graph.connect(plotter.id, holder.id, "event", src_port="pick_point")
        plotter.emit_event("pick_point", point_stack(1.5))
        graph.evaluate([holder.id])
        assert holder.persistent_state() is not None

        tmpl = template_from_graph(graph, [plotter.id, holder.id], "Picked")
        (edge,) = tmpl.edges
        assert edge.src_port == "pick_point"

        nodes, _edges, _groups = instantiate_template(tmpl)
        fresh_holder = next(n for n in nodes if isinstance(n, PickPointHolder))
        assert fresh_holder.persistent_state() is None

    def test_template_from_graph_accumulator_with_entries_saves_empty(self):
        from _pva.base.nodes.accumulator import AccumulatorNode
        from _pva.base.nodes.primitives import ManualArrayNode

        graph = Graph()
        src, acc = ManualArrayNode(), AccumulatorNode()
        src.params.set("values", "1 2 3")
        graph.add_node(src)
        graph.add_node(acc)
        graph.connect(src.id, acc.id, "x")
        graph.evaluate([acc.id])
        assert acc.persistent_state() is not None

        tmpl = template_from_graph(graph, [src.id, acc.id], "Acc")
        nodes, _edges, _groups = instantiate_template(tmpl)
        fresh_acc = next(n for n in nodes if isinstance(n, AccumulatorNode))
        assert fresh_acc.persistent_state() is None

    def test_template_from_graph_snapshot_still_refuses(self):
        assert SnapshotNode.template_state == "refuse"
        graph = Graph()
        snap = SnapshotNode(Array(np.arange(3.0)))
        graph.add_node(snap)
        with pytest.raises(ValidationError, match="captured state"):
            template_from_graph(graph, [snap.id], "Bad")


# ---------------------------------------------------------------------------
# template_from_graph: nested groups
# ---------------------------------------------------------------------------


class TestTemplateFromGraphGroups:
    def test_nested_whole_groups_recorded(self):
        graph = Graph()
        a, b = PathSource(), PathSource()
        graph.add_node(a)
        graph.add_node(b)
        inner = graph.add_group("Inner", [b.id])
        graph.add_group("Outer", [a.id], children=[inner.id])
        tmpl = template_from_graph(graph, [a.id, b.id], "T")
        assert len(tmpl.groups) == 2
        outer_g, inner_g = tmpl.groups
        # a.id < b.id (construction order) -> template index 0 is a, 1 is b.
        assert outer_g.name == "Outer"
        assert outer_g.members == (0,)
        assert outer_g.parent is None
        assert outer_g.collapsed is False
        assert inner_g.name == "Inner"
        assert inner_g.members == (1,)
        assert inner_g.parent == 0
        assert inner_g.collapsed is False

    def test_collapsed_state_copied(self):
        graph = Graph()
        node = PathSource()
        graph.add_node(node)
        graph.add_group("G", [node.id], collapsed=True)
        tmpl = template_from_graph(graph, [node.id], "T")
        (group,) = tmpl.groups
        assert group.collapsed is True

    def test_partial_coverage_drops_the_partial_group(self):
        # Outer(a, c) contains Inner(b); selecting only {a, b} leaves
        # Outer's own transitive members ({a, b, c}) not fully covered
        # -- Outer is dropped, Inner (fully covered) is kept, promoted
        # to the top level, and a becomes a free node (not re-homed
        # into Inner).
        graph = Graph()
        a, b, c = PathSource(), PathSource(), PathSource()
        for node in (a, b, c):
            graph.add_node(node)
        inner = graph.add_group("Inner", [b.id])
        graph.add_group("Outer", [a.id, c.id], children=[inner.id])
        tmpl = template_from_graph(graph, [a.id, b.id], "T")
        (group,) = tmpl.groups
        assert group.name == "Inner"
        assert group.parent is None
        assert group.members == (1,)  # b only; a (index 0) stays free
        covered = {m for g in tmpl.groups for m in g.members}
        assert 0 not in covered

    def test_ungrouped_selection_has_no_groups(self):
        graph = Graph()
        node = PathSource()
        graph.add_node(node)
        tmpl = template_from_graph(graph, [node.id], "T")
        assert tmpl.groups == ()

    def test_group_doc_round_trip_byte_stable(self):
        import yaml

        graph = Graph()
        a, b = PathSource(), PathSource()
        graph.add_node(a)
        graph.add_node(b)
        inner = graph.add_group("Inner", [b.id])
        graph.add_group("Outer", [a.id], children=[inner.id])
        tmpl = template_from_graph(graph, [a.id, b.id], "T")
        doc = template_to_doc(tmpl)
        text = yaml.safe_dump(
            doc, sort_keys=False, default_flow_style=False, allow_unicode=True
        )
        restored = template_from_doc(yaml.safe_load(text))
        assert restored == tmpl
        doc2 = template_to_doc(restored)
        text2 = yaml.safe_dump(
            doc2, sort_keys=False, default_flow_style=False, allow_unicode=True
        )
        assert text == text2

    def test_template_group_sides_round_trip_ports_after_parent(self):
        graph = Graph()
        node = PathSource()
        graph.add_node(node)
        graph.add_group("G", [node.id], input_side="top", output_side="bottom")
        tmpl = template_from_graph(graph, [node.id], "T")
        (group,) = tmpl.groups
        assert group.input_side == "top"
        assert group.output_side == "bottom"

        doc = template_to_doc(tmpl)
        (entry,) = doc["groups"]
        assert list(entry.keys())[-2:] == ["parent", "ports"]
        assert entry["ports"] == {"inputs": "top", "outputs": "bottom"}

        restored = template_from_doc(doc)
        assert restored == tmpl


# ---------------------------------------------------------------------------
# Absent params/locks/cache_policy keep constructor defaults
# ---------------------------------------------------------------------------


class TestInstantiateDefaults:
    def test_absent_params_keep_defaults(self):
        tmpl = Template(
            name="T",
            nodes=(TemplateNode(type="MAS File", title="MAS File", position=(0.0, 0.0)),),
            edges=(),
        )
        nodes, edges, groups = instantiate_template(tmpl)
        assert edges == []
        assert groups == ()
        assert nodes[0].params["path"].value == ""  # constructor default

    def test_partial_params_keep_other_defaults(self):
        """A ``.pyvt`` node entry's ``params`` map need not cover every
        declared parameter -- absent keys within a present map keep
        their constructor default too (not just an absent whole map,
        :meth:`test_absent_params_keep_defaults`)."""
        tmpl = Template(
            name="T",
            nodes=(
                TemplateNode(
                    type="Sphere",
                    title="Sphere",
                    position=(0.0, 0.0),
                    params={"radius": {"value": 1.5, "unit": "R_sun"}},
                ),
            ),
            edges=(),
        )
        nodes, _, _ = instantiate_template(tmpl)
        node = nodes[0]
        assert node.params["radius"].value == 1.5
        assert node.params["theta_resolution"].value == 30  # constructor default
        assert node.params["phi_resolution"].value == 30  # constructor default

    def test_explicit_params_applied(self):
        tmpl = Template(
            name="T",
            nodes=(
                TemplateNode(
                    type="MAS File",
                    title="MAS File",
                    position=(0.0, 0.0),
                    params={"path": "/x.h5"},
                ),
            ),
            edges=(),
        )
        nodes, _, _ = instantiate_template(tmpl)
        assert nodes[0].params["path"].value == "/x.h5"

    def test_unknown_type_raises(self):
        tmpl = Template(
            name="T",
            nodes=(TemplateNode(type="NoSuchType", title="X", position=(0.0, 0.0)),),
            edges=(),
        )
        with pytest.raises(SessionError, match="unknown node type"):
            instantiate_template(tmpl)

    def test_port_side_overrides_applied(self):
        tmpl = Template(
            name="T",
            nodes=(
                TemplateNode(
                    type="MAS File",
                    title="MAS File",
                    position=(0.0, 0.0),
                    input_side="top",
                    output_side="bottom",
                ),
            ),
            edges=(),
        )
        nodes, _, _ = instantiate_template(tmpl)
        assert nodes[0].input_side == "top"
        assert nodes[0].output_side == "bottom"

    def test_absent_port_sides_keep_node_defaults(self):
        tmpl = Template(
            name="T",
            nodes=(TemplateNode(type="MAS File", title="MAS File", position=(0.0, 0.0)),),
            edges=(),
        )
        nodes, _, _ = instantiate_template(tmpl)
        assert nodes[0].input_side == "left"
        assert nodes[0].output_side == "right"


# ---------------------------------------------------------------------------
# Symmetric ranges (RANGE / INTRANGE) -- mirrors the ``locks`` coverage
# ---------------------------------------------------------------------------


class TestSymmetricTemplates:
    def test_captured_from_graph(self):
        from _pva.base.nodes.functions import SliceNode

        graph = Graph()
        node = SliceNode()
        node.params["r"].set_symmetric(True)
        node.params.set("r", (3, 9))  # mirrored via the low endpoint: (-3, 3)
        graph.add_node(node)
        tmpl = template_from_graph(graph, [node.id], "Sym")
        assert tmpl.nodes[0].symmetric == ("r",)

    def test_doc_round_trip_omits_key_when_none(self):
        tmpl = Template(
            name="T",
            nodes=(TemplateNode(type="File", title="File", position=(0.0, 0.0)),),
            edges=(),
        )
        doc = template_to_doc(tmpl)
        assert "symmetric" not in doc["nodes"][0]

    def test_doc_round_trip_carries_symmetric(self):
        import yaml

        tmpl = Template(
            name="T",
            nodes=(
                TemplateNode(
                    type="Slice",
                    title="Slice",
                    position=(0.0, 0.0),
                    params={"r": [-3, 3]},
                    symmetric=("r",),
                ),
            ),
            edges=(),
        )
        doc = template_to_doc(tmpl)
        assert doc["nodes"][0]["symmetric"] == ["r"]
        text = yaml.safe_dump(
            doc, sort_keys=False, default_flow_style=False, allow_unicode=True
        )
        restored = template_from_doc(yaml.safe_load(text))
        assert restored == tmpl

    def test_instantiate_applies_symmetric(self):
        tmpl = Template(
            name="T",
            nodes=(
                TemplateNode(
                    type="Slice",
                    title="Slice",
                    position=(0.0, 0.0),
                    params={"r": [3, 9]},
                    symmetric=("r",),
                ),
            ),
            edges=(),
        )
        nodes, _, _ = instantiate_template(tmpl)
        assert nodes[0].params["r"].symmetric is True

    def test_absent_symmetric_keeps_node_defaults(self):
        tmpl = Template(
            name="T",
            nodes=(TemplateNode(type="Slice", title="Slice", position=(0.0, 0.0)),),
            edges=(),
        )
        nodes, _, _ = instantiate_template(tmpl)
        assert nodes[0].params["r"].symmetric is False

    def test_unknown_symmetric_name_raises(self):
        tmpl = Template(
            name="T",
            nodes=(
                TemplateNode(
                    type="Number",
                    title="Number",
                    position=(0.0, 0.0),
                    symmetric=("nope",),
                ),
            ),
            edges=(),
        )
        with pytest.raises(SessionError, match="nope"):
            instantiate_template(tmpl)


# ---------------------------------------------------------------------------
# Framed position VECTORs
# ---------------------------------------------------------------------------


class TestFrameTemplates:
    def test_template_round_trips_frames_and_display_units(self):
        import yaml

        from _pva.base.nodes.shapes import SphereNode

        graph = Graph()
        node = SphereNode()
        node.params["center"].set_frame("latlon")
        node.params["center"].set_display_units((None, "rad", None))
        graph.add_node(node)
        tmpl = template_from_graph(graph, [node.id], "Framed")
        assert tmpl.nodes[0].frames == {"center": "latlon"}
        assert tmpl.nodes[0].display_units == {"center": [None, "rad", None]}

        doc = template_to_doc(tmpl)
        assert doc["nodes"][0]["frames"] == {"center": "latlon"}
        text = yaml.safe_dump(
            doc, sort_keys=False, default_flow_style=False, allow_unicode=True
        )
        restored = template_from_doc(yaml.safe_load(text))
        assert restored == tmpl

        nodes, _, _ = instantiate_template(restored)
        center = nodes[0].params["center"]
        assert center.frame == "latlon"
        assert center.display_units == (None, "rad", None)

    def test_template_omits_default_frame_keys(self):
        from _pva.base.nodes.shapes import SphereNode

        graph = Graph()
        node = SphereNode()
        graph.add_node(node)
        tmpl = template_from_graph(graph, [node.id], "Plain")
        doc = template_to_doc(tmpl)
        assert "frames" not in doc["nodes"][0]
        assert "display_units" not in doc["nodes"][0]


# ---------------------------------------------------------------------------
# Document (de)serialization: version / malformed -> SessionError
# ---------------------------------------------------------------------------


class TestTemplateFromDoc:
    def _valid_doc(self) -> dict:
        return {
            "version": TEMPLATE_VERSION,
            "name": "T",
            "nodes": [
                {"type": "File", "title": "File", "position": [0.0, 0.0]},
            ],
            "edges": [],
            "groups": [],
            "notes": [],
        }

    def test_round_trip_through_doc(self):
        graph = Graph()
        node = PathSource()
        graph.add_node(node)
        tmpl = template_from_graph(graph, [node.id], "T")
        doc = template_to_doc(tmpl)
        restored = template_from_doc(doc)
        assert restored == tmpl

    def test_not_a_mapping(self):
        with pytest.raises(SessionError, match="top level must be a mapping"):
            template_from_doc([1, 2, 3])

    def test_newer_minor_version_refused(self):
        doc = self._valid_doc()
        doc["version"] = "1.99.0"
        with pytest.raises(SessionError) as excinfo:
            template_from_doc(doc)
        message = str(excinfo.value)
        assert "1.99.0" in message
        assert TEMPLATE_VERSION in message

    def test_template_without_route_keys_loads(self):
        doc = self._valid_doc()
        assert all("route" not in edge for edge in doc["edges"])
        assert template_from_doc(doc).name == "T"

    def test_older_minor_version_loads(self):
        doc = self._valid_doc()
        major, minor, _ = TEMPLATE_VERSION.split(".")
        doc["version"] = f"{major}.{int(minor) - 1}.0"
        assert template_from_doc(doc).name == "T"

    def test_integer_version_refused(self):
        doc = self._valid_doc()
        doc["version"] = 1
        with pytest.raises(SessionError, match="older format"):
            template_from_doc(doc)

    def test_missing_name(self):
        doc = self._valid_doc()
        del doc["name"]
        with pytest.raises(SessionError, match="'name'"):
            template_from_doc(doc)

    def test_empty_nodes_refused(self):
        doc = self._valid_doc()
        doc["nodes"] = []
        with pytest.raises(SessionError, match="'nodes'"):
            template_from_doc(doc)

    def test_node_missing_key(self):
        doc = self._valid_doc()
        del doc["nodes"][0]["position"]
        with pytest.raises(SessionError, match="missing key 'position'"):
            template_from_doc(doc)

    def test_edge_index_out_of_range(self):
        doc = self._valid_doc()
        doc["edges"] = [{"src": 0, "dst": 5, "port": "file"}]
        with pytest.raises(SessionError, match="out of range"):
            template_from_doc(doc)

    def test_ports_key_optional_defaults_to_left_right(self):
        doc = self._valid_doc()
        assert "ports" not in doc["nodes"][0]
        tmpl = template_from_doc(doc)
        assert tmpl.nodes[0].input_side == "left"
        assert tmpl.nodes[0].output_side == "right"

    def test_ports_key_read_when_present(self):
        doc = self._valid_doc()
        doc["nodes"][0]["ports"] = {"inputs": "top", "outputs": "bottom"}
        tmpl = template_from_doc(doc)
        assert tmpl.nodes[0].input_side == "top"
        assert tmpl.nodes[0].output_side == "bottom"

    def test_invalid_port_side_raises(self):
        doc = self._valid_doc()
        doc["nodes"][0]["ports"] = {"inputs": "diagonal", "outputs": "right"}
        with pytest.raises(SessionError, match="'ports'"):
            template_from_doc(doc)

    def test_pyvt_non_string_src_port_rejected(self):
        doc = self._valid_doc()
        doc["edges"] = [{"src": 0, "dst": 0, "port": "event", "src_port": 5}]
        with pytest.raises(
            SessionError, match=r"edge\[0\] 'src_port' must be a string"
        ):
            template_from_doc(doc)

    def test_pyvt_non_string_component_rejected(self):
        doc = self._valid_doc()
        doc["edges"] = [{"src": 0, "dst": 0, "port": "x", "component": 5}]
        with pytest.raises(
            SessionError, match=r"edge\[0\] 'component' must be a string"
        ):
            template_from_doc(doc)


# ---------------------------------------------------------------------------
# Template groups: parsing/validation of the 'groups' doc key
# ---------------------------------------------------------------------------


class TestTemplateGroupsFromDoc:
    def _valid_doc(self) -> dict:
        return {
            "version": TEMPLATE_VERSION,
            "name": "T",
            "nodes": [
                {"type": "File", "title": "File", "position": [0.0, 0.0]},
                {"type": "File", "title": "File 2", "position": [10.0, 0.0]},
            ],
            "edges": [],
            "groups": [
                {
                    "name": "G",
                    "members": [0, 1],
                    "collapsed": False,
                    "parent": None,
                },
            ],
            "notes": [],
        }

    def test_valid_groups_parsed(self):
        tmpl = template_from_doc(self._valid_doc())
        (group,) = tmpl.groups
        assert group.name == "G"
        assert group.members == (0, 1)
        assert group.collapsed is False
        assert group.parent is None

    def test_missing_groups_refused(self):
        doc = self._valid_doc()
        del doc["groups"]
        with pytest.raises(SessionError, match="'groups'"):
            template_from_doc(doc)

    def test_groups_not_a_list_refused(self):
        doc = self._valid_doc()
        doc["groups"] = {}
        with pytest.raises(SessionError, match="'groups'"):
            template_from_doc(doc)

    def test_parent_not_less_than_index_refused(self):
        doc = self._valid_doc()
        doc["groups"] = [
            {"name": "A", "members": [0], "collapsed": False, "parent": 0},
        ]
        with pytest.raises(SessionError, match="parent"):
            template_from_doc(doc)

    def test_parent_forward_reference_refused(self):
        doc = self._valid_doc()
        doc["groups"] = [
            {"name": "A", "members": [0], "collapsed": False, "parent": 1},
            {"name": "B", "members": [1], "collapsed": False, "parent": None},
        ]
        with pytest.raises(SessionError, match="parent"):
            template_from_doc(doc)

    def test_overlapping_members_refused(self):
        doc = self._valid_doc()
        doc["groups"] = [
            {"name": "A", "members": [0], "collapsed": False, "parent": None},
            {"name": "B", "members": [0], "collapsed": False, "parent": None},
        ]
        with pytest.raises(SessionError, match="already belong"):
            template_from_doc(doc)

    def test_member_index_out_of_range_refused(self):
        doc = self._valid_doc()
        doc["groups"] = [
            {"name": "A", "members": [5], "collapsed": False, "parent": None},
        ]
        with pytest.raises(SessionError, match="out of range"):
            template_from_doc(doc)

    def test_no_members_no_children_refused(self):
        doc = self._valid_doc()
        doc["groups"] = [
            {"name": "A", "members": [], "collapsed": False, "parent": None},
        ]
        with pytest.raises(SessionError, match="no members and no children"):
            template_from_doc(doc)

    def test_group_with_only_a_child_is_legal(self):
        doc = self._valid_doc()
        doc["groups"] = [
            {"name": "A", "members": [], "collapsed": False, "parent": None},
            {"name": "B", "members": [0, 1], "collapsed": False, "parent": 0},
        ]
        tmpl = template_from_doc(doc)
        assert len(tmpl.groups) == 2
        assert tmpl.groups[0].members == ()
        assert tmpl.groups[1].parent == 0

    def test_missing_key_refused(self):
        doc = self._valid_doc()
        del doc["groups"][0]["collapsed"]
        with pytest.raises(SessionError, match="exactly the keys"):
            template_from_doc(doc)

    def test_extra_key_refused(self):
        doc = self._valid_doc()
        doc["groups"][0]["bogus"] = 1
        with pytest.raises(SessionError, match="exactly the keys"):
            template_from_doc(doc)

    def test_template_group_without_ports_defaults(self):
        doc = self._valid_doc()
        assert "ports" not in doc["groups"][0]
        tmpl = template_from_doc(doc)
        (group,) = tmpl.groups
        assert group.input_side == "left"
        assert group.output_side == "right"

    def test_template_group_ports_read_when_present(self):
        doc = self._valid_doc()
        doc["groups"][0]["ports"] = {"inputs": "top", "outputs": "bottom"}
        tmpl = template_from_doc(doc)
        (group,) = tmpl.groups
        assert group.input_side == "top"
        assert group.output_side == "bottom"

    @pytest.mark.parametrize(
        "ports",
        [
            {"inputs": "diagonal", "outputs": "right"},
            {"inputs": "left"},
            "not-a-mapping",
        ],
        ids=["illegal-side", "missing-key", "non-mapping"],
    )
    def test_template_group_malformed_ports_refused(self, ports):
        doc = self._valid_doc()
        doc["groups"][0]["ports"] = ports
        with pytest.raises(SessionError, match="'ports'"):
            template_from_doc(doc)

    def test_template_group_extra_key_still_refused(self):
        """Adding the new optional 'ports' key does not open the door
        to arbitrary extra keys -- an unrelated 'bogus' key alongside a
        legal 'ports' one is still refused."""
        doc = self._valid_doc()
        doc["groups"][0]["ports"] = {"inputs": "top", "outputs": "bottom"}
        doc["groups"][0]["bogus"] = 1
        with pytest.raises(SessionError, match="exactly the keys"):
            template_from_doc(doc)


# ---------------------------------------------------------------------------
# Template notes (SCHEMA, "Notes")
# ---------------------------------------------------------------------------


class TestLegacyTraceTemplate:
    def test_trace_forward_instantiates_trace_domain(self):
        from _pva.base.nodes.materializers import TraceDomainNode

        doc = {
            "version": TEMPLATE_VERSION,
            "name": "T",
            "nodes": [
                {"type": "Trace Forward", "title": "Trace Forward", "position": [0, 0]}
            ],
            "edges": [],
            "groups": [],
            "notes": [],
        }
        template = template_from_doc(doc)
        assert template.nodes[0].type == "Trace Domain"
        (node,), _edges, _groups = instantiate_template(template)
        assert isinstance(node, TraceDomainNode)
        assert node.params["direction"].value == "forward"


class TestTemplateNotes:
    def _valid_doc(self) -> dict:
        return {
            "version": TEMPLATE_VERSION,
            "name": "T",
            "nodes": [
                {"type": "File", "title": "File", "position": [0.0, 0.0]},
                {"type": "File", "title": "File 2", "position": [10.0, 0.0]},
            ],
            "edges": [],
            "groups": [],
            "notes": [
                {
                    "title": "N",
                    "body": "hi",
                    "node": 0,
                    "collapsed": False,
                },
            ],
        }

    def test_node_hosted_notes_recorded_with_node_index(self):
        graph = Graph()
        selected = PathSource()
        unselected = PathSource()
        graph.add_node(selected)
        graph.add_node(unselected)
        graph.add_note("Free", "free body")  # never recorded
        graph.add_note("On selected", "x", host=("node", selected.id))
        graph.add_note("On unselected", "y", host=("node", unselected.id))
        tmpl = template_from_graph(graph, [selected.id], "T")
        (note,) = tmpl.notes
        assert note.title == "On selected"
        assert note.host == ("node", 0)  # index into tmpl.nodes, not a graph id

    def test_group_hosted_notes_recorded_with_group_index(self):
        graph = Graph()
        a, b, c = PathSource(), PathSource(), PathSource()
        graph.add_node(a)
        graph.add_node(b)
        graph.add_node(c)
        whole = graph.add_group("Whole", [a.id])
        partial = graph.add_group("Partial", [b.id, c.id])
        graph.add_note("On whole group", "x", host=("group", whole.id))
        # Only b is selected -> "Partial" is not a *whole* group in the
        # snapshot, so its own note is dropped entirely (not recorded
        # onto any surviving node either).
        graph.add_note("On partial group", "y", host=("group", partial.id))
        tmpl = template_from_graph(graph, [a.id, b.id], "T")
        (note,) = tmpl.notes
        assert note.title == "On whole group"
        assert note.host == ("group", 0)  # index into tmpl.groups

    def test_to_doc_from_doc_round_trip_with_notes(self):
        graph = Graph()
        node = PathSource()
        other = PathSource()
        graph.add_node(node)
        graph.add_node(other)
        group = graph.add_group("G", [other.id])
        graph.add_note("N", "hi", host=("node", node.id), collapsed=True)
        graph.add_note("G note", "hey", host=("group", group.id))
        tmpl = template_from_graph(graph, [node.id, other.id], "T")
        doc = template_to_doc(tmpl)
        restored = template_from_doc(doc)
        assert restored == tmpl
        by_host_kind = {note.host[0]: note for note in restored.notes}
        assert by_host_kind["node"].collapsed is True
        assert by_host_kind["group"].title == "G note"

    def test_missing_notes_refused(self):
        doc = self._valid_doc()
        del doc["notes"]
        with pytest.raises(SessionError, match="'notes'"):
            template_from_doc(doc)

    def test_notes_not_a_list_refused(self):
        doc = self._valid_doc()
        doc["notes"] = {}
        with pytest.raises(SessionError, match="'notes'"):
            template_from_doc(doc)

    def test_note_extra_key_refused(self):
        doc = self._valid_doc()
        doc["notes"][0]["bogus"] = 1
        with pytest.raises(SessionError, match="exactly the keys"):
            template_from_doc(doc)

    def test_note_without_host_key_refused(self):
        doc = self._valid_doc()
        del doc["notes"][0]["node"]
        with pytest.raises(SessionError, match="exactly the keys"):
            template_from_doc(doc)

    def test_note_with_both_host_keys_refused(self):
        doc = self._valid_doc()
        doc["notes"][0]["group"] = 0
        with pytest.raises(SessionError, match="exactly the keys"):
            template_from_doc(doc)

    def test_note_node_index_out_of_range_refused(self):
        doc = self._valid_doc()
        doc["notes"][0]["node"] = 99
        with pytest.raises(SessionError, match="out of range"):
            template_from_doc(doc)

    def test_note_group_index_out_of_range_refused(self):
        doc = self._valid_doc()
        doc["groups"] = [
            {"name": "G", "members": [0, 1], "collapsed": False, "parent": None},
        ]
        del doc["notes"][0]["node"]
        doc["notes"][0]["group"] = 99
        with pytest.raises(SessionError, match="out of range"):
            template_from_doc(doc)

    def test_legacy_attached_to_offset_doc_refused(self):
        doc = self._valid_doc()
        del doc["notes"][0]["node"]
        doc["notes"][0]["attached_to"] = 0
        doc["notes"][0]["offset"] = [12.0, 0.0]
        with pytest.raises(SessionError, match="exactly the keys"):
            template_from_doc(doc)

    def test_rename_template_keeps_notes(self, tmp_path: Path):
        graph = Graph()
        node = PathSource()
        graph.add_node(node)
        graph.add_note("N", "hi", host=("node", node.id))
        tmpl = template_from_graph(graph, [node.id], "Old Name")
        path = save_template(tmpl, tmp_path)
        new_path = rename_template(path, "New Name", directory=tmp_path)
        renamed = load_template(new_path)
        assert renamed.notes == tmpl.notes


# ---------------------------------------------------------------------------
# File I/O
# ---------------------------------------------------------------------------


class TestSaveLoad:
    def test_save_appends_extension_and_is_plain_yaml(self, tmp_path: Path):
        import yaml

        tmpl = Template(
            name="My Template",
            nodes=(TemplateNode(type="File", title="File", position=(0.0, 0.0)),),
            edges=(),
        )
        path = save_template(tmpl, tmp_path)
        assert path.name == "my-template.pyvt"
        text = path.read_text(encoding="utf-8")
        assert "!!python" not in text
        doc = yaml.safe_load(text)
        assert doc["name"] == "My Template"

    def test_save_load_round_trip(self, tmp_path: Path):
        tmpl = Template(
            name="RT",
            nodes=(TemplateNode(type="File", title="File", position=(0.0, 0.0)),),
            edges=(),
        )
        path = save_template(tmpl, tmp_path)
        loaded = load_template(path)
        assert loaded == tmpl

    def test_integer_vector_round_trip(self, tmp_path: Path):
        import yaml
        from _pva.base.nodes.primitives import IntegerVectorNode

        graph = Graph()
        node = IntegerVectorNode()
        graph.add_node(node)
        tmpl = template_from_graph(graph, [node.id], name="IV")
        assert tmpl.nodes[0].type == "Integer Vector"
        path = save_template(tmpl, tmp_path)
        entry = yaml.safe_load(path.read_text(encoding="utf-8"))["nodes"][0]
        assert (entry["type"], entry["dtype"]) == ("Vector", "integer")
        assert load_template(path) == tmpl

    def test_load_missing_file(self, tmp_path: Path):
        with pytest.raises(SessionError, match="cannot read"):
            load_template(tmp_path / "absent.pyvt")

    def test_load_invalid_yaml(self, tmp_path: Path):
        bad = tmp_path / "bad.pyvt"
        bad.write_text("nodes: [unclosed", encoding="utf-8")
        with pytest.raises(SessionError, match="not valid YAML"):
            load_template(bad)

    def test_non_default_port_sides_round_trip(self, tmp_path: Path):
        tmpl = Template(
            name="RT",
            nodes=(
                TemplateNode(
                    type="File",
                    title="File",
                    position=(0.0, 0.0),
                    input_side="top",
                    output_side="bottom",
                ),
            ),
            edges=(),
        )
        path = save_template(tmpl, tmp_path)
        loaded = load_template(path)
        assert loaded == tmpl
        assert loaded.nodes[0].input_side == "top"
        assert loaded.nodes[0].output_side == "bottom"

    def test_pyvt_round_trip_src_port_edge(self, tmp_path: Path):
        tmpl = Template(
            name="Evt",
            nodes=(
                TemplateNode(type="XYZ Plotter", title="Plotter", position=(0.0, 0.0)),
                TemplateNode(
                    type="Pick Point", title="Pick Point", position=(100.0, 0.0)
                ),
            ),
            edges=(TemplateEdge(src=0, dst=1, port="event", src_port="pick_point"),),
        )
        path = save_template(tmpl, tmp_path)
        loaded = load_template(path)
        assert loaded == tmpl
        assert loaded.edges[0].src_port == "pick_point"


# ---------------------------------------------------------------------------
# User groups directory
# ---------------------------------------------------------------------------


class TestUserGroups:
    def test_missing_dir_empty(self, tmp_path: Path):
        assert user_groups(tmp_path / "nope") == TemplateTree()

    def test_sorted_by_name(self, tmp_path: Path):
        for name in ("Zeta", "Alpha", "Mid"):
            save_template(
                Template(
                    name=name,
                    nodes=(
                        TemplateNode(type="File", title="File", position=(0.0, 0.0)),
                    ),
                    edges=(),
                ),
                tmp_path,
            )
        result = user_groups(tmp_path)
        assert [name for name, _ in result.entries] == ["Alpha", "Mid", "Zeta"]

    def test_non_template_files_ignored(self, tmp_path: Path):
        (tmp_path / "notes.txt").write_text("hi")
        assert user_groups(tmp_path) == TemplateTree()

    def test_nested_directory_returns_nested_tree(self, tmp_path: Path):
        sub = tmp_path / "Cool Group"
        sub.mkdir()
        _make_tmpl(sub, "Nested")
        _make_tmpl(tmp_path, "Root")
        tree = user_groups(tmp_path)
        assert [name for name, _ in tree.entries] == ["Root"]
        assert [name for name, _ in tree.folders] == ["Cool Group"]
        nested = tree.folders[0][1]
        assert [name for name, _ in nested.entries] == ["Nested"]


# ---------------------------------------------------------------------------
# slugify
# ---------------------------------------------------------------------------


class TestSlugify:
    def test_basic(self):
        assert slugify("MAS Reader") == "mas-reader"

    def test_punctuation_collapsed(self):
        assert slugify("A / B  --  C!") == "a-b-c"

    def test_empty_falls_back(self):
        assert slugify("!!!") == "template"


# ---------------------------------------------------------------------------
# Editing: rename_template / delete_template (Settings window Groups tab)
# ---------------------------------------------------------------------------


def _saved(directory, name: str = "Original") -> Path:
    tmpl = Template(
        name=name,
        nodes=(TemplateNode(type="File", title="File", position=(0.0, 0.0)),),
        edges=(),
    )
    return save_template(tmpl, directory)


class TestRenameTemplate:
    def test_rewrites_name_and_moves_file(self, tmp_path: Path):
        path = _saved(tmp_path)
        new_path = rename_template(path, "Renamed", tmp_path)
        assert new_path == tmp_path / "renamed.pyvt"
        assert not path.exists()
        assert load_template(new_path).name == "Renamed"

    def test_nested_groups_survive_rename(self, tmp_path: Path):
        # Regression: rename_template used to rebuild the Template
        # without its `groups` field, silently flattening a saved
        # group's nested tree on every rename.
        tmpl = Template(
            name="Original",
            nodes=(
                TemplateNode(type="File", title="A", position=(0.0, 0.0)),
                TemplateNode(type="File", title="B", position=(10.0, 0.0)),
            ),
            edges=(),
            groups=(
                TemplateGroup(name="Outer", members=(0,), collapsed=False, parent=None),
                TemplateGroup(name="Inner", members=(1,), collapsed=False, parent=0),
            ),
        )
        path = save_template(tmpl, tmp_path)
        new_path = rename_template(path, "Renamed", tmp_path)
        renamed = load_template(new_path)
        assert renamed.name == "Renamed"
        assert renamed.groups == tmpl.groups

    def test_same_slug_rewrites_in_place(self, tmp_path: Path):
        path = _saved(tmp_path, "Original")
        new_path = rename_template(path, "  Original  ", tmp_path)
        assert new_path == path
        assert path.exists()
        assert load_template(path).name == "Original"

    def test_blank_name_refused(self, tmp_path: Path):
        path = _saved(tmp_path)
        with pytest.raises(ValidationError, match="blank"):
            rename_template(path, "   ", tmp_path)
        assert path.exists()
        assert load_template(path).name == "Original"

    def test_collision_refused_with_both_files_intact(self, tmp_path: Path):
        a = _saved(tmp_path, "Alpha")
        b = _saved(tmp_path, "Beta")
        with pytest.raises(ValidationError, match="already exists"):
            rename_template(b, "Alpha", tmp_path)
        assert a.exists() and b.exists()
        assert load_template(a).name == "Alpha"
        assert load_template(b).name == "Beta"

    def test_outside_directory_refused(self, tmp_path: Path):
        outside = tmp_path / "outside"
        outside.mkdir()
        path = _saved(outside)
        real_dir = tmp_path / "templates"
        real_dir.mkdir()
        with pytest.raises(ValidationError, match="outside"):
            rename_template(path, "New Name", real_dir)
        assert path.exists()

    def test_stock_template_refused(self, tmp_path: Path):
        stock_path = stock_groups().flat()["Slices / Radial Slice"]
        with pytest.raises(ValidationError, match="outside"):
            rename_template(stock_path, "Hacked", tmp_path)

    def test_default_directory_is_groups_dir(self, pva_home: Path):
        from _pva.base.paths import groups_dir

        directory = groups_dir()
        directory.mkdir(parents=True, exist_ok=True)
        path = _saved(directory)
        new_path = rename_template(path, "Renamed")
        assert new_path == directory / "renamed.pyvt"

    def test_nested_file_stays_in_its_folder(self, tmp_path: Path):
        sub = tmp_path / "Readers"
        sub.mkdir()
        path = _saved(sub, "Original")
        new_path = rename_template(path, "Renamed", tmp_path)
        assert new_path == sub / "renamed.pyvt"
        assert not path.exists()
        assert load_template(new_path).name == "Renamed"

    def test_collision_is_per_folder(self, tmp_path: Path):
        # A same-named file in a *different* folder is not a collision
        # -- only a clash inside the renamed file's own folder refuses.
        sub = tmp_path / "Readers"
        sub.mkdir()
        _saved(tmp_path, "Alpha")
        nested = _saved(sub, "Beta")
        new_path = rename_template(nested, "Alpha", tmp_path)
        assert new_path == sub / "alpha.pyvt"
        assert load_template(new_path).name == "Alpha"


class TestDeleteTemplate:
    def test_unlinks(self, tmp_path: Path):
        path = _saved(tmp_path)
        delete_template(path, tmp_path)
        assert not path.exists()

    def test_missing_raises_session_error(self, tmp_path: Path):
        with pytest.raises(SessionError):
            delete_template(tmp_path / "gone.pyvt", tmp_path)

    def test_outside_directory_refused(self, tmp_path: Path):
        outside = tmp_path / "outside"
        outside.mkdir()
        path = _saved(outside)
        real_dir = tmp_path / "templates"
        real_dir.mkdir()
        with pytest.raises(ValidationError, match="outside"):
            delete_template(path, real_dir)
        assert path.exists()

    def test_stock_template_refused(self, tmp_path: Path):
        stock_path = stock_groups().flat()["Tracing / Trace Forward"]
        with pytest.raises(ValidationError, match="outside"):
            delete_template(stock_path, tmp_path)

    def test_default_directory_is_groups_dir(self, pva_home: Path):
        from _pva.base.paths import groups_dir

        directory = groups_dir()
        directory.mkdir(parents=True, exist_ok=True)
        path = _saved(directory)
        delete_template(path)
        assert not path.exists()


class TestOpacityFunctionTemplates:
    @staticmethod
    def _ramp(name: str = "ramp"):
        from _pva.base.opacity_functions import OpacityFunction

        return OpacityFunction(name, ((0.0, 0.0), (1.0, 1.0)), "step")

    @staticmethod
    def _graph():
        from _pva.base.nodes.leaves import PlotNode

        graph = Graph()
        plot = PlotNode()
        plot.params.set("opacity", "@ramp")
        graph.add_node(plot)
        return graph, plot

    def test_snapshot_embeds_the_referenced_function(self):
        from _pva.base.opacity_functions import OpacityFunctions, set_library

        set_library(OpacityFunctions([self._ramp()], autosave=False))
        graph, plot = self._graph()
        tmpl = template_from_graph(graph, [plot.id], "T")
        assert tmpl.opacity_functions == (self._ramp(),)
        doc = template_to_doc(tmpl)
        assert [e["name"] for e in doc["opacity_functions"]] == ["ramp"]
        assert template_from_doc(doc) == tmpl

    def test_missing_key_is_tolerated_and_empty(self):
        doc = TestTemplateFromDoc()._valid_doc()
        assert template_from_doc(doc).opacity_functions == ()

    def test_bad_entry_is_refused(self):
        doc = TestTemplateFromDoc()._valid_doc()
        doc["opacity_functions"] = [{"name": "x"}]
        with pytest.raises(SessionError, match=r"opacity_functions\[0\]"):
            template_from_doc(doc)

    def test_instantiation_registers_the_overlay_only(self, pva_home: Path):
        from _pva.base.opacity_functions import (
            OpacityFunctions,
            clear_overlay,
            opacity_functions_path,
            resolve,
            set_library,
        )

        set_library(OpacityFunctions([self._ramp()], autosave=False))
        graph, plot = self._graph()
        tmpl = template_from_graph(graph, [plot.id], "T")
        set_library(OpacityFunctions([], autosave=False))
        clear_overlay()
        instantiate_template(tmpl)
        assert resolve("ramp") == self._ramp()
        assert not opacity_functions_path().exists()


class TestColormapTemplates:
    @staticmethod
    def _ember(name: str = "ember"):
        from _pva.base.custom_colormaps import CustomColormap

        return CustomColormap(name, ((0.0, "#000000"), (1.0, "#ffcc00")), "step")

    @staticmethod
    def _graph():
        from _pva.base.nodes.leaves import PlotNode

        graph = Graph()
        plot = PlotNode()
        plot.params.set("cmap", "@ember")
        graph.add_node(plot)
        return graph, plot

    def test_snapshot_embeds_the_referenced_map(self):
        from _pva.base.custom_colormaps import CustomColormaps, set_library

        set_library(CustomColormaps([self._ember(), self._ember("x")], autosave=False))
        graph, plot = self._graph()
        tmpl = template_from_graph(graph, [plot.id], "T")
        assert tmpl.colormaps == (self._ember(),)
        doc = template_to_doc(tmpl)
        assert [e["name"] for e in doc["colormaps"]] == ["ember"]
        assert template_from_doc(doc) == tmpl

    def test_missing_key_is_tolerated_and_empty(self):
        doc = TestTemplateFromDoc()._valid_doc()
        assert template_from_doc(doc).colormaps == ()

    def test_bad_entry_is_refused(self):
        doc = TestTemplateFromDoc()._valid_doc()
        doc["colormaps"] = [{"name": "x"}]
        with pytest.raises(SessionError, match=r"colormaps\[0\]"):
            template_from_doc(doc)

    def test_instantiation_registers_the_overlay_only(self, pva_home: Path):
        from _pva.base.custom_colormaps import (
            CustomColormaps,
            clear_overlay,
            custom_colormaps_path,
            resolve,
            set_library,
        )

        set_library(CustomColormaps([self._ember()], autosave=False))
        graph, plot = self._graph()
        tmpl = template_from_graph(graph, [plot.id], "T")
        set_library(CustomColormaps([], autosave=False))
        clear_overlay()
        instantiate_template(tmpl)
        assert resolve("ember") == self._ember()
        assert not custom_colormaps_path().exists()


# ---------------------------------------------------------------------------
# Stock groups gated behind the sonification feature
# ---------------------------------------------------------------------------

_GATED_STOCK_GROUPS: tuple[str, ...] = (
    "Sonification / Audify",
    "Sonification / Note Sequence",
    "Sonification / Pitch Voice",
    "Sonification / Slice Chord",
    "Sonification / Stereo Voices",
)


_COLLECTED_GROUP_LABELS: set[str] = set(stock_groups().flat())


class TestGatedStockGroups:
    def test_collection_time_listing_ignores_the_callers_environment(self):
        assert not [k for k in _COLLECTED_GROUP_LABELS if k.startswith("Sonification")]

    def test_gated_set_is_exactly_the_sonification_folder(self):
        everything = scan_template_tree(stock_groups_dir()).flat()
        gated = {
            label
            for label, path in everything.items()
            if hidden_types(template_node_types(path))
        }
        assert gated == set(_GATED_STOCK_GROUPS)

    def test_default_tree_has_no_sonification_labels(self):
        assert not [k for k in stock_groups().flat() if k.startswith("Sonification")]

    @pytest.mark.parametrize("label", _GATED_STOCK_GROUPS)
    def test_gated_group_instantiates_and_connects(self, label, sonification):
        path = stock_groups().flat()[label]
        doc = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert compatible(doc["version"])
        nodes, edges, _groups = instantiate_template(load_template(path))
        graph = Graph()
        for node in nodes:
            graph.add_node(node)
        for src, dst, port, component, src_port in edges:
            graph.connect(
                nodes[src].id, nodes[dst].id, port, component, src_port=src_port
            )
        assert type(nodes[-1]).__name__ == "SpeakerNode"
