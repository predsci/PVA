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
from _pva.base.paths import groups_dir
from _pva.base.templates import (
    Template,
    TemplateNode,
    save_template,
    stock_groups,
    user_groups,
)
from _pva.views import palette
from _pva.views import menu_tree
from _pva.tests.helpers import all_actions


def _rank(query: str, limit=None) -> list[str]:
    entries = palette.palette_entries(NODE_REGISTRY)
    return [e.name for e in palette.rank_entries(query, entries, limit)]


class TestPaletteEntries:
    def test_entries_match_the_add_menu(self):
        # One definition of addable: the palette offers exactly what
        # the menu does, the Snapshot type excluded.
        entries = palette.palette_entries(NODE_REGISTRY)
        assert {e.name for e in entries} == set(all_actions(menu_tree(NODE_REGISTRY)))
        assert {e.kind for e in entries} == {"node"}
        assert all(e.key == e.name for e in entries)
        assert "Snapshot" not in {e.name for e in entries}

    def test_entries_keep_registry_order(self):
        entries = palette.palette_entries(NODE_REGISTRY)
        names = [e.name for e in entries]
        assert names == [n for n in NODE_REGISTRY if n in set(names)]

    def test_entry_context_is_the_menu_path(self):
        entry = next(
            e
            for e in palette.palette_entries(NODE_REGISTRY)
            if e.name == "GridVector"
        )
        assert entry.context == "Datasets / Grid / Vector"
        assert entry.label.startswith("GridVector")
        assert entry.context in entry.label


class TestRefreshNodeEntries:
    def test_follows_the_feature_switch(self, offscreen_qapp, sonification):
        import os

        from _pva.base.features import set_sonification

        pal = palette.QuickAddPalette(NODE_REGISTRY)
        names = lambda: {e.name for e in pal._node_entries}  # noqa: E731
        assert "Speaker" in names()
        os.environ.pop("PVA_SONIFICATION")
        set_sonification(False)
        pal.refresh_node_entries()
        assert "Speaker" not in names()
        set_sonification(True)
        pal.refresh_node_entries()
        assert "Speaker" in names()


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
            palette.PaletteEntry("node", "Alpha", "Alpha", ("X",)),
            palette.PaletteEntry("node", "Alpha2", "Alpha", ("Y",)),
        ]
        ranked = palette.rank_entries("alpha", entries)
        assert [e.menu_path for e in ranked] == [("X",), ("Y",)]


def _entry(kind: str, key: str, name: str, path=("X",)) -> palette.PaletteEntry:
    return palette.PaletteEntry(kind, key, name, tuple(path))


class TestGroupEntries:
    def test_stock_tree_yields_group_entries(self):
        entries = palette.palette_group_entries(stock_groups(), user_groups())
        mas = next(e for e in entries if e.key == "stock:Slices/radial-slice")
        assert mas.kind == "group"
        assert mas.name == "Radial Slice"
        assert mas.menu_path == ("Stock", "Slices")
        assert mas.favorite_key == ("group", "stock:Slices/radial-slice")

    def test_saved_template_under_saved(self):
        directory = groups_dir()
        directory.mkdir(parents=True, exist_ok=True)
        save_template(
            Template(
                name="My Thing",
                nodes=(TemplateNode(type="File", title="File", position=(0.0, 0.0)),),
                edges=(),
            ),
            directory,
        )
        entries = palette.palette_group_entries(stock_groups(), user_groups())
        mine = next(e for e in entries if e.name == "My Thing")
        assert mine.menu_path == ("Saved",)
        assert mine.key.startswith("user:")

    def test_group_entries_rank_by_name_before_path(self):
        entries = [
            _entry("group", "stock:a", "Zebra", ("Stock", "Readers")),
            _entry("group", "stock:b", "Readers Helper", ("Stock", "Misc")),
        ]
        ranked = palette.rank_entries("readers", entries)
        assert [e.name for e in ranked] == ["Readers Helper", "Zebra"]


class TestSectioned:
    def _entries(self):
        return [
            _entry("node", "Slice", "Slice"),
            _entry("node", "Sphere", "Sphere"),
            _entry("node", "Surface", "Surface"),
            _entry("node", "Tracer", "Tracer"),
            _entry("group", "stock:g1", "Slice Group"),
            _entry("group", "stock:g2", "Other"),
        ]

    def test_section_order_and_empty_sections_omitted(self):
        sections = palette.sectioned_results("", self._entries(), [])
        assert [t for t, _ in sections] == ["Nodes", "Groups"]
        only_nodes = palette.sectioned_results("", self._entries()[:4], [])
        assert [t for t, _ in only_nodes] == ["Nodes"]

    def test_favorites_first_and_also_in_home_section(self):
        favorites = [("node", "Tracer")]
        sections = dict(palette.sectioned_results("", self._entries(), favorites))
        assert [e.name for e in sections["Favorites"]] == ["Tracer"]
        assert "Tracer" in [e.name for e in sections["Nodes"]]
        titles = [t for t, _ in palette.sectioned_results("", self._entries(), favorites)]
        assert titles == ["Favorites", "Nodes", "Groups"]

    def test_empty_query_keeps_store_order(self):
        favorites = [("node", "Tracer"), ("group", "stock:g2"), ("node", "Slice")]
        sections = dict(palette.sectioned_results("", self._entries(), favorites))
        assert [e.name for e in sections["Favorites"]] == ["Tracer", "Other", "Slice"]

    def test_favorites_uncapped_home_sections_capped_per_section(self):
        entries = [_entry("node", f"N{i}", f"N{i}") for i in range(8)]
        entries += [_entry("group", f"stock:g{i}", f"G{i}") for i in range(8)]
        favorites = [("node", f"N{i}") for i in range(5)]
        sections = dict(palette.sectioned_results("", entries, favorites, limit=3))
        assert len(sections["Favorites"]) == 5
        assert len(sections["Nodes"]) == 3
        assert len(sections["Groups"]) == 3

    def test_query_filters_every_section(self):
        favorites = [("node", "Tracer"), ("node", "Slice")]
        sections = dict(palette.sectioned_results("slice", self._entries(), favorites))
        assert [e.name for e in sections["Favorites"]] == ["Slice"]
        assert [e.name for e in sections["Nodes"]] == ["Slice"]
        assert [e.name for e in sections["Groups"]] == ["Slice Group"]

    def test_no_match_no_sections(self):
        assert palette.sectioned_results("zzzz", self._entries(), [("node", "Slice")]) == []
