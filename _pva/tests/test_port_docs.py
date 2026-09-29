"""Every registered node's ports and events carry a non-blank ``doc``
(port tooltips): painted port labels are gone (SCHEMA, "Node
representation"), so the hover tooltip (``views/canvas/node_item.py``
``port_tooltip``) is the only place an identifier and its description
are shown -- a blank doc would silently degrade to "identifier alone".
"""

from __future__ import annotations

import pytest
from astropy import units as u

import _pva.base  # noqa: F401 -- populates NODE_REGISTRY
from _pva.base import NODE_REGISTRY, Number


def _instantiate(type_name: str):
    cls = NODE_REGISTRY.get(type_name).cls
    if type_name == "Snapshot":
        # A Snapshot's constructor requires a captured payload -- it
        # declares no ports/events either way, so any valid payload
        # does (SCHEMA, Copying).
        return cls(Number(1.0 * u.G))
    return cls()


@pytest.mark.parametrize("type_name", sorted(NODE_REGISTRY))
def test_every_port_has_a_doc(type_name: str) -> None:
    node = _instantiate(type_name)
    for port in node.inputs.values():
        assert port.doc, f"{type_name}: port {port.name!r} has a blank doc"


@pytest.mark.parametrize("type_name", sorted(NODE_REGISTRY))
def test_every_event_has_a_doc(type_name: str) -> None:
    node = _instantiate(type_name)
    for event in node.events.values():
        assert event.doc, f"{type_name}: event {event.name!r} has a blank doc"
