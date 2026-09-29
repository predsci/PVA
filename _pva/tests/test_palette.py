"""Tests for _pva/views/palette.py: the Quick Add fuzzy-search palette."""

from __future__ import annotations


from _pva.base.nodes import (  # noqa: F401 -- populate NODE_REGISTRY
    constructors,
    functions,
    generators,
    materializers,
    primitives,
    snapshot,
)
from _pva.base import NODE_REGISTRY
from _pva.views import palette
from _pva.views import menu_tree
from _pva.tests.helpers import all_actions


def _rank(query: str, limit=None) -> list[str]:
    entries = palette.palette_entries(NODE_REGISTRY)
    return [e.type_name for e in palette.rank_entries(query, entries, limit)]


class TestPaletteEntries:
    def test_entries_match_the_add_menu(self):
        # One definition of addable: the palette offers exactly what
        # the menu does, the Snapshot type excluded.
        entries = palette.palette_entries(NODE_REGISTRY)
        assert {e.type_name for e in entries} == set(
            all_actions(menu_tree(NODE_REGISTRY))
        )
        assert "Snapshot" not in {e.type_name for e in entries}

    def test_entries_keep_registry_order(self):
        entries = palette.palette_entries(NODE_REGISTRY)
        names = [e.type_name for e in entries]
        assert names == [n for n in NODE_REGISTRY if n in set(names)]

    def test_entry_context_is_the_menu_path(self):
        entry = next(
            e
            for e in palette.palette_entries(NODE_REGISTRY)
            if e.type_name == "GridVector"
        )
        assert entry.context == "Datasets / Grid / Vector"
        assert entry.label.startswith("GridVector")
        assert entry.context in entry.label


class TestFuzzyScore:
    def test_subsequence_matches_and_non_subsequence_does_not(self):
        assert palette.fuzzy_score("gv", "GridVector") is not None
        assert palette.fuzzy_score("vg", "GridVector") is None
        assert palette.fuzzy_score("xyz", "GridVector") is None

    def test_case_insensitive(self):
        assert palette.fuzzy_score("SLI", "Slice") == palette.fuzzy_score(
            "sli", "Slice"
        )

    def test_empty_query_is_a_neutral_match(self):
        assert palette.fuzzy_score("", "Slice") == 0

    def test_prefix_beats_interior(self):
        # 'ex' at the front of Extract outranks the same letters buried
        # in ComplexArray.
        assert palette.fuzzy_score("ex", "Extract") > palette.fuzzy_score(
            "ex", "ComplexArray"
        )

    def test_camel_hump_beats_arbitrary_position(self):
        # 'v' as GridVector's hump outranks 'v' mid-word.
        assert palette.fuzzy_score("gv", "GridVector") > palette.fuzzy_score(
            "gv", "Gulliver"
        )

    def test_consecutive_beats_scattered(self):
        assert palette.fuzzy_score("sli", "Slice") > palette.fuzzy_score(
            "sli", "StackLineIndex"
        )


class TestRankEntries:
    def test_empty_query_returns_everything_in_order(self):
        entries = palette.palette_entries(NODE_REGISTRY)
        assert palette.rank_entries("  ", entries) == entries

    def test_query_ranks_the_obvious_type_first(self):
        assert _rank("slice")[0] == "Slice"
        assert _rank("trac")[0] == "Tracer"
        assert _rank("gridvec")[0] == "GridVector"

    def test_initials_find_the_camel_type(self):
        assert "GridVector" in _rank("gv")[:3]

    def test_menu_path_matches_rank_below_name_matches(self):
        # 'filter' is a name match for Filter (and Filter Points) --
        # ranked first; 'conditional' matches only the shared
        # Conditionals menu path, surfacing the rest of the family.
        name_ranked = _rank("filter")
        assert name_ranked[0] == "Filter"
        assert "Filter Points" in name_ranked

        path_ranked = _rank("conditional")
        assert {
            "Filter",
            "Filter Points",
            "Replace",
            "Replace Where",
            "Apply",
        } <= set(path_ranked)

    def test_non_matching_query_is_empty(self):
        assert _rank("zzzz") == []

    def test_limit_truncates(self):
        assert len(_rank("a", limit=3)) == 3
        assert _rank("a", limit=3) == _rank("a")[:3]

    def test_ties_keep_registry_order(self):
        entries = [
            palette.PaletteEntry("Alpha", ("X",)),
            palette.PaletteEntry("Alpha", ("Y",)),
        ]
        ranked = palette.rank_entries("alpha", entries)
        assert [e.menu_path for e in ranked] == [("X",), ("Y",)]
