"""Tests for base/notes.py + the ``Graph`` notes API (SCHEMA, "Notes")."""

from __future__ import annotations

import pytest

from _pva.base import Graph, ValidationError
from _pva.base.nodes.abc import FunctionNode, Kind


class Src(FunctionNode):
    """A minimal, portless addable node -- notes never touch ports."""

    __slots__ = ()

    def output_kind(self) -> Kind:
        return Kind("primitive", "number")

    def evaluate(self, inputs):
        return 1.0


class TestGraphNotes:
    def test_add_free_note_assigns_ids_and_stores_fields(self):
        graph = Graph()
        n1 = graph.add_note("First", "body one", (1.0, 2.0))
        n2 = graph.add_note("Second")
        assert n1.id == 0
        assert n2.id == 1
        assert n1.title == "First"
        assert n1.body == "body one"
        assert n1.position == (1.0, 2.0)
        assert n1.host is None
        assert n1.collapsed is False
        # Defaults: body="", position=(0,0), collapsed=False.
        assert n2.body == ""
        assert n2.position == (0.0, 0.0)

    def test_node_hosted_note_requires_existing_node(self):
        graph = Graph()
        node = Src()
        graph.add_node(node)
        note = graph.add_note("Attached", host=("node", node.id))
        assert note.host == ("node", node.id)
        with pytest.raises(ValidationError):
            graph.add_note("Bad", host=("node", 999_999))

    def test_group_hosted_note_requires_existing_group(self):
        graph = Graph()
        node = Src()
        graph.add_node(node)
        group = graph.add_group("G", [node.id])
        note = graph.add_note("On group", host=("group", group.id))
        assert note.host == ("group", group.id)
        with pytest.raises(ValidationError):
            graph.add_note("Bad", host=("group", 999_999))

    def test_unknown_host_kind_refused(self):
        graph = Graph()
        with pytest.raises(ValidationError):
            graph.add_note("Bad", host=("node_typo", 0))

    def test_one_note_per_host(self):
        graph = Graph()
        node = Src()
        graph.add_node(node)
        graph.add_note("First", host=("node", node.id))
        with pytest.raises(ValidationError):
            graph.add_note("Second", host=("node", node.id))

    def test_note_of_returns_hosted_note_or_none(self):
        graph = Graph()
        node = Src()
        graph.add_node(node)
        assert graph.note_of(("node", node.id)) is None
        note = graph.add_note("N", host=("node", node.id))
        assert graph.note_of(("node", node.id)) is note

    def test_note_id_restore_advances_counter(self):
        graph = Graph()
        graph.add_note("A", note_id=5)
        note = graph.add_note("B")
        assert note.id == 6
        with pytest.raises(ValidationError):
            graph.add_note("C", note_id=5)  # id already in use

    def test_remove_note_unknown_raises(self):
        graph = Graph()
        with pytest.raises(ValidationError):
            graph.remove_note(999_999)

    def test_remove_node_cascades_its_own_note_only(self):
        graph = Graph()
        node = Src()
        graph.add_node(node)
        hosted = graph.add_note("Hosted", host=("node", node.id))
        free = graph.add_note("Free")
        graph.remove_node(node.id)
        assert not graph.has_note(hosted.id)
        assert graph.has_note(free.id)  # free note survives

    def test_remove_group_drops_its_note_but_not_member_notes(self):
        graph = Graph()
        node = Src()
        graph.add_node(node)
        group = graph.add_group("G", [node.id])
        group_note = graph.add_note("On group", host=("group", group.id))
        node_note = graph.add_note("On node", host=("node", node.id))
        graph.remove_group(group.id)
        assert not graph.has_note(group_note.id)
        assert graph.has_note(node_note.id)

    def test_remove_node_cascading_empty_group_drops_group_note(self):
        graph = Graph()
        node = Src()
        graph.add_node(node)
        group = graph.add_group("G", [node.id])
        group_note = graph.add_note("On group", host=("group", group.id))
        graph.remove_node(node.id)  # empties the group -> cascades away
        assert not graph.has_group(group.id)
        assert not graph.has_note(group_note.id)
