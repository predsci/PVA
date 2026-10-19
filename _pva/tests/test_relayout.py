"""Tests for ``base/relayout.py``: the Qt-free block-layout tool (card
and frame geometry, edge kinds, the layout, the checker, the position
rewriter and the command line)."""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import pytest

from _pva.base import relayout as R
from _pva.base.relayout import (
    LayoutDoc,
    LEdge,
    LGroup,
    LNode,
    RelayoutError,
    card_size,
    check_document,
    edge_kind,
    expanded_frame,
    group_card_size,
    layout_document,
    load_document,
    pair_positions,
    rewrite_positions,
)
from _pva.views import style

_BASE = Path(__file__).resolve().parent.parent / "base"
_FIRST_AXIS = _BASE / "stock_templates" / "First Axis Slice.pyv"
_STOCK_FILES = sorted(_BASE.glob("stock_templates/*.pyv")) + sorted(
    _BASE.glob("stock_groups/**/*.pyvt")
)


class TestMetrics:
    def test_constants_match_style(self):
        m = style.METRICS
        assert R.NODE_WIDTH == m["node_width"]
        assert R.TITLE_H == m["title_h"]
        assert R.PORT_SLOT == m["port_slot"]
        assert R.BODY_MIN_H == m["body_min_h"]
        assert R.TOGGLE_H == m["toggle_h"]
        assert R.GROUP_CARD_WIDTH == m["group_card_width"]
        assert R.GROUP_PAD == m["group_pad"]
        assert R.PLOTTER_DIAMETER == m["plotter_diameter"]
        assert R.SHADOW_HALO == style.shadow_margin()


class TestGeometry:
    def test_bare_card(self):
        assert card_size(0) == (192, 70)
        assert card_size(1) == (192, 70)

    def test_four_row_card(self):
        assert card_size(4) == (192, 122)

    def test_plotter_is_a_circle(self):
        assert card_size(7, plotter=True) == (96, 96)

    def test_group_card(self):
        assert group_card_size(0) == (220, 54)
        assert group_card_size(1) == (220, 54)
        assert group_card_size(3) == (220, 86)

    def test_expanded_frame(self):
        assert expanded_frame((100, 200, 280, 270)) == (68, 142, 312, 302)


class _Side:
    def __init__(self, input_side="left", output_side="right"):
        self.input_side = input_side
        self.output_side = output_side


class TestEdgeKind:
    @pytest.mark.parametrize(
        ("out", "inp", "kind"),
        [
            ("bottom", "top", "vertical"),
            ("top", "bottom", "vertical"),
            ("right", "left", "horizontal"),
            ("bottom", "left", "horizontal"),
            ("right", "top", "horizontal"),
            ("bottom", "bottom", "horizontal"),
        ],
    )
    def test_side_combinations(self, out, inp, kind):
        assert edge_kind(_Side(output_side=out), _Side(input_side=inp)) == kind

    def test_plotter_sides_are_horizontal(self):
        assert edge_kind(_Side(), _Side()) == "horizontal"

    def test_uses_the_effective_side_of_the_destination_port(self):
        class _PerPort(_Side):
            def effective_input_side(self, name):
                return {"a": "top"}.get(name, self.input_side)

        src, dst = _Side(output_side="bottom"), _PerPort()
        assert edge_kind(src, dst, port="a") == "vertical"
        assert edge_kind(src, dst, port="b") == "horizontal"
        assert edge_kind(src, dst) == "horizontal"  # role default only

    def test_lnode_effective_side_and_card_counts(self):
        node = R.LNode(1, "n", 300, 120, port_sides={"a": "top"})
        assert node.effective_input_side("a") == "top"
        assert node.effective_input_side("b") == "left"
        assert edge_kind(_Side(output_side="bottom"), node, port="a") == "vertical"

    def test_event_is_always_horizontal(self):
        src, dst = _Side(output_side="bottom"), _Side(input_side="top")
        assert edge_kind(src, dst, event=True) == "horizontal"


def _node(nid, input_side="left", output_side="right", plotter=False, pos=(0, 0)):
    w, h = card_size(1, plotter)
    return LNode(nid, f"n{nid}", w, h, input_side, output_side, pos)


def _synthetic() -> LayoutDoc:
    nodes = {
        1: _node(1, output_side="bottom"),  # reader, feeds 2 downward
        2: _node(2, input_side="top"),
        3: _node(3, output_side="top"),  # feeds Plot 4 upward
        4: _node(4, input_side="bottom"),
        5: _node(5, plotter=True),
        6: _node(6),  # group member
        7: _node(7),  # group member
        8: _node(8),  # plain sibling of the group
    }
    edges = [
        LEdge(1, 2),
        LEdge(2, 3),
        LEdge(3, 4),
        LEdge(4, 5),
        LEdge(3, 6),
        LEdge(6, 7),
        LEdge(3, 8),
        LEdge(7, 5),
    ]
    groups = {0: LGroup(0, "G", (6, 7), None, True)}
    return LayoutDoc(nodes, edges, groups, [(0.0, -320.0)], list(nodes))


class TestLayout:
    def test_columns_and_rows(self):
        pos = layout_document(_synthetic())
        # Vertical feeder chain: same column, destination directly below.
        assert pos[1][0] == pos[2][0] == 0
        assert pos[2][1] == pos[1][1] + 120
        # Plot above its feeder.
        assert pos[3][0] == pos[4][0] == 300
        assert pos[4][1] == pos[3][1] - 120
        # One column per horizontal hop.
        assert pos[8][0] == 600
        assert pos[6][0] == 600 + R.MEMBER_OFFSET[0]
        assert pos[5][0] > pos[7][0]
        assert min(x for x, _ in pos.values()) == 0
        assert min(y for _, y in pos.values()) == 0

    def test_group_is_last_in_its_column(self):
        doc = _synthetic()
        pos = layout_document(doc)
        assert pos[6][1] > pos[8][1]

    def test_collapsed_card_sits_inside_the_frame(self):
        doc = _synthetic()
        pos = layout_document(doc)
        frame = R._frame_rect(doc, 0, pos)
        card = R._card_rect(doc, 0, pos)
        assert card[0] == frame[0] + R.FRAME_SIDE
        assert card[1] == frame[1] + R.FRAME_TOP

    def test_no_violations_expanded_or_collapsed(self):
        doc = _synthetic()
        assert check_document(doc, layout_document(doc)) == []

    def test_deterministic(self):
        assert layout_document(_synthetic()) == layout_document(_synthetic())

    def test_cycle_through_event_edge_does_not_loop(self):
        doc = _synthetic()
        doc.edges.append(LEdge(5, 1, event=True))
        assert check_document(doc, layout_document(doc)) == []

    def test_group_never_overlaps_a_neighbor_when_expanded(self):
        doc = _synthetic()
        doc.nodes[9] = _node(9)
        doc.edges.append(LEdge(3, 9))
        pos = layout_document(doc)
        assert check_document(doc, pos) == []


class TestChecker:
    def test_flags_overlap_and_grid_and_origin(self):
        doc = LayoutDoc({1: _node(1, pos=(15, 10)), 2: _node(2, pos=(100, 10))}, [], {}, [], [1, 2])
        problems = check_document(doc)
        assert any("overlaps" in p for p in problems)
        assert any("off-grid" in p for p in problems)

    def test_flags_negative_unit_corner(self):
        doc = LayoutDoc({1: _node(1, pos=(0, -10))}, [], {}, [], [1])
        problems = check_document(doc)
        assert any("negative" in p for p in problems)
        assert any("y < 0" in p for p in problems)

    def test_flags_collapsed_card_over_a_sibling(self):
        doc = _synthetic()
        pos = layout_document(doc)
        # Park a sibling inside the group's collapsed card.
        card = R._card_rect(doc, 0, pos)
        pos[8] = (card[0], card[1])
        assert any("collapsed" in p or "overlaps" in p for p in check_document(doc, pos))

    def test_flags_node_under_free_note(self):
        doc = LayoutDoc({1: _node(1, pos=(0, 0))}, [], {}, [(0.0, -100.0)], [1])
        assert any("free note" in p for p in check_document(doc))


class TestRewrite:
    def test_round_trip_changes_only_position_lines(self, tmp_path):
        copy = tmp_path / "t.pyv"
        shutil.copy(_FIRST_AXIS, copy)
        doc = load_document(copy)
        new = {nid: (10 * i, 20 * i) for i, nid in enumerate(doc.order)}
        rewrite_positions(copy, new, doc.order)
        before = _FIRST_AXIS.read_text().splitlines()
        after = copy.read_text().splitlines()
        assert len(before) == len(after)
        changed = [i for i, (a, b) in enumerate(zip(before, after)) if a != b]
        assert changed
        for i in changed:
            assert before[i].startswith("  position: [")
            assert after[i].startswith("  position: [")
        # The free note's position line is untouched.
        assert "  position: [0, -320]" in after
        again = load_document(copy)
        assert again.positions() == {k: (float(x), float(y)) for k, (x, y) in new.items()}

    def test_refuses_a_malformed_position_line(self, tmp_path):
        copy = tmp_path / "t.pyv"
        text = _FIRST_AXIS.read_text()
        copy.write_text(re.sub(r"  position: \[900, 0\]", "  position: 900", text, count=1))
        with pytest.raises(RelayoutError):
            rewrite_positions(copy, {0: (0, 0), 1: (0, 0), 2: (0, 0), 3: (0, 0)}, [0, 1, 2, 3])
        assert "  position: 900" in copy.read_text()


class TestPairing:
    def test_starter_copies_solved_positions_by_id(self, tmp_path):
        solved = tmp_path / "x-solved.pyv"
        starter = tmp_path / "x.pyv"
        shutil.copy(_FIRST_AXIS, solved)
        shutil.copy(_FIRST_AXIS, starter)
        sdoc = load_document(starter)
        rewrite_positions(starter, {n: (7 * 10, 7 * 10) for n in sdoc.order}, sdoc.order)
        assert R.main(["--write", "--pair-starter", str(starter), str(solved)]) == 0
        a, b = load_document(solved), load_document(starter)
        assert a.positions() == b.positions()

    def test_starter_with_unknown_id_is_refused(self):
        starter = LayoutDoc({9: _node(9)}, [], {}, [], [9])
        with pytest.raises(RelayoutError):
            pair_positions({1: (0, 0)}, starter)

    def test_starter_subset_gets_the_solved_positions(self):
        starter = LayoutDoc({2: _node(2)}, [], {}, [], [2])
        assert pair_positions({1: (0, 0), 2: (300, 120)}, starter) == {2: (300, 120)}


class TestSvg:
    def test_render_mentions_every_node_and_group(self):
        doc = _synthetic()
        svg = R.render_svg(doc, layout_document(doc))
        assert svg.startswith("<svg")
        assert "[collapsed] G" in svg
        assert svg.count("<line") == len(doc.edges)


@pytest.mark.parametrize("path", _STOCK_FILES, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_stock_files_satisfy_the_layout_invariants(path):
    assert check_document(load_document(path)) == []


def test_top_row_group_frame_starts_at_y_zero():
    doc = LayoutDoc(
        {6: _node(6), 7: _node(7)},
        [LEdge(6, 7)],
        {0: LGroup(0, "G", (6, 7), None, True)},
        [],
        [6, 7],
    )
    pos = layout_document(doc)
    assert pos[6] == (40, 60)
    frame = R._frame_rect(doc, 0, pos)
    assert 0 <= frame[0] < R.GRID and 0 <= frame[1] < R.GRID
    assert frame[1] >= 0
    assert check_document(doc, pos) == []
