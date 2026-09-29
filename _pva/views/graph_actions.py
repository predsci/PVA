"""``optimize_layout``: the "Optimize Layout" action's window-level arm
(SCHEMA, "GUI surfaces" -- Canvas tab).

Moved out of ``app.py`` (the app.py line-budget test,
``test_app_line_count_stays_under_budget``): ``PvaMainWindow.
_on_graph_action``'s ``"optimize_layout"`` branch is one call into
:func:`optimize_layout` here, which resolves the current selection into
the ``ids``/``sizes``/``group_sizes``/``origin_provider`` shape
:meth:`~_pva.controllers.editing.GraphEditingController.optimize_layout`
needs (empty selection -> the whole canvas; the controller itself
detects a whole-group selection and lays out its direct members
instead, :meth:`~_pva.controllers.editing.GraphEditingController.
_matching_group`) and, for the whole-canvas case only, follows up with
:meth:`~_pva.views.canvas.scene.GraphView.fit_all` so the freshly
arranged graph is immediately in view.

The size/origin callables read live Qt geometry (``NodeItem``/
``GroupCardItem``/``GroupBoxItem.boundingRect()``, ``GraphScene.
group_frame_origin``) the controller itself never touches -- this
module is the Qt-aware half of the feature, mirroring ``views/
menubar.py``'s own line-budget move.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING

from .canvas.scene import GraphScene
from .style import METRICS, shadow_margin

if TYPE_CHECKING:
    from ..app import PvaMainWindow

__all__ = ["optimize_layout"]


def _node_size(scene: GraphScene, node_id: int) -> tuple[float, float]:
    """A node's current card size, halo removed (the window's ``sizes``
    callable, injected into :meth:`~_pva.controllers.editing.
    GraphEditingController.optimize_layout`).

    ``NodeItem.boundingRect()`` inflates by ``max(METRICS["bound_halo"],
    shadow_margin())`` (``node_item.py``), not ``bound_halo`` alone --
    the same halo must be subtracted back off here, or every card
    reads wider/taller than it actually is (a 180x70 card was
    silently coming back as 206x96 with the shipped stylesheet, +26
    padding stacking into every gap)."""
    item = scene.node_item(node_id)
    if item is None:
        return (0.0, 0.0)
    halo = max(float(METRICS["bound_halo"]), shadow_margin())
    rect = item.boundingRect()
    return (max(0.0, rect.width() - 2 * halo), max(0.0, rect.height() - 2 * halo))


def _group_size(scene: GraphScene, group_id: int) -> tuple[float, float]:
    """A group's current box size -- its collapsed card or expanded
    frame, whichever currently draws (halo removed, same formula as
    :func:`_node_size` -- ``GroupCardItem.boundingRect()`` uses the
    identical ``max(bound_halo, shadow_margin())``, and
    ``GroupBoxItem.boundingRect()``'s ``shadow_margin()`` alone is
    never larger than that max, so one formula covers both);
    ``(0.0, 0.0)`` while it draws no item at all (hidden inside a
    collapsed ancestor)."""
    halo = max(float(METRICS["bound_halo"]), shadow_margin())
    card = scene.group_card(group_id)
    if card is not None:
        rect = card.boundingRect()
        return (max(0.0, rect.width() - 2 * halo), max(0.0, rect.height() - 2 * halo))
    box = scene.group_box(group_id)
    if box is not None:
        rect = box.boundingRect()
        return (max(0.0, rect.width() - 2 * halo), max(0.0, rect.height() - 2 * halo))
    return (0.0, 0.0)


def optimize_layout(window: PvaMainWindow) -> None:
    """``PvaMainWindow._on_graph_action``'s ``"optimize_layout"`` arm.

    An empty selection lays out the whole canvas (``ids=None``) and
    finishes with :meth:`~_pva.views.canvas.scene.GraphView.fit_all`;
    otherwise the current selection is passed through as-is -- the
    controller's own :meth:`~_pva.controllers.editing.
    GraphEditingController._matching_group` detects a selection that
    exactly matches one whole group and lays out its direct members
    instead, so no group-vs-selection branch is needed here.
    """
    core = window.core
    selection = core.graph_model.selection
    scene = window.scene
    ids = list(selection) if selection else None
    core.editing.optimize_layout(
        ids,
        sizes=partial(_node_size, scene),
        group_sizes=partial(_group_size, scene),
        origin_provider=scene.group_frame_origin,
    )
    if not selection:
        window.graph_view.fit_all()
