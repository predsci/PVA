"""Pure, Qt-free geometry for a sticky note's title/body layout (SCHEMA,
"Notes").

Kept separate from :mod:`.note_item` / :mod:`.host_note_item` (which do
the Qt painting/interaction) so the layout math they paint from is
headless-testable, mirroring the ``card_layout.py`` / ``node_item.py``
split for node cards.

A free note (:func:`note_layout`, :class:`NoteLayout`) stacks, top to
bottom: the title band (always drawn -- the only region surviving
collapse, so a collapsed note's height is just ``title_h``) and,
expanded only, the padded body text area (floored at
``sticky_body_min_h``).  The collapse/expand chevron sits at the right
end of the title band.

A hosted note (:func:`host_note_layout`, :class:`HostNoteLayout`) is a
small corner icon, centerc at local ``(0, 0)`` (its host-relative
anchor, SCHEMA "Notes"); expanded, a fixed post-it pops up above and to
the right of it, its bottom-left corner one ``sticky_popup_gap`` away
from the icon on each axis.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

__all__ = [
    "NoteLayout",
    "note_layout",
    "body_wrap_width",
    "HostNoteLayout",
    "host_note_layout",
]


@dataclass(frozen=True)
class NoteLayout:
    """One note's geometry, in card-local coordinates (title band at
    the top).

    Parameters
    ----------
    width : float
        The note's fixed width.
    title_h : float
        The title band's height.
    body_x, body_y, body_w, body_h : float
        The body text area's rect (``body_h`` is ``0`` while collapsed).
    height : float
        The note's total height (``title_h`` alone while collapsed).
    chevron_x, chevron_y, chevron_size : float
        The collapse/expand chevron's square, at the title band's right
        end.
    """

    width: float
    title_h: float
    body_x: float
    body_y: float
    body_w: float
    body_h: float
    height: float
    chevron_x: float
    chevron_y: float
    chevron_size: float


def note_layout(
    text_h: float, *, collapsed: bool, metrics: Mapping[str, float]
) -> NoteLayout:
    """The full note layout for a wrapped body text height of
    ``text_h`` (ignored while collapsed).

    The body area floors at ``metrics["sticky_body_min_h"]`` -- a
    short or empty body still reserves that much height while
    expanded.  The note's total height is just the title band while
    collapsed, else the title band plus the padded body area
    (``pad + body_h + pad``).
    """
    width = float(metrics["sticky_width"])
    title_h = float(metrics["sticky_title_h"])
    pad = float(metrics["sticky_pad"])
    chevron_size = float(metrics["chevron_size"])
    # Inset by the note's own padding, so the chevron sits as far from
    # the right edge as the body text does from every side.
    chevron_x = width - pad - chevron_size
    chevron_y = (title_h - chevron_size) / 2.0
    body_x = pad
    body_w = width - 2 * pad
    if collapsed:
        return NoteLayout(
            width=width,
            title_h=title_h,
            body_x=body_x,
            body_y=title_h,
            body_w=body_w,
            body_h=0.0,
            height=title_h,
            chevron_x=chevron_x,
            chevron_y=chevron_y,
            chevron_size=chevron_size,
        )
    body_h = max(text_h, float(metrics["sticky_body_min_h"]))
    return NoteLayout(
        width=width,
        title_h=title_h,
        body_x=body_x,
        body_y=title_h + pad,
        body_w=body_w,
        body_h=body_h,
        height=title_h + pad + body_h + pad,
        chevron_x=chevron_x,
        chevron_y=chevron_y,
        chevron_size=chevron_size,
    )


def body_wrap_width(metrics: Mapping[str, float]) -> float:
    """The body text's word-wrap width: the note's fixed width, minus
    padding on both sides."""
    return float(metrics["sticky_width"]) - 2 * float(metrics["sticky_pad"])


@dataclass(frozen=True)
class HostNoteLayout:
    """One hosted note's geometry, local to its icon's centerc -- the
    host-relative anchor point (SCHEMA, "Notes"): local ``(0, 0)`` is
    exactly the point :meth:`~.node_item._CardPaintMixin.
    note_corner_scene` resolves in the scene.

    Parameters
    ----------
    icon_r : float
        The icon's radius.
    popup_x, popup_y, popup_w, popup_h : float
        The post-it's rect, local to the icon centerc (zero-sized while
        collapsed).
    title_h : float
        The post-it's title band height (zero while collapsed).
    body_x, body_y, body_w, body_h : float
        The post-it's body text area, inset by ``sticky_pad`` (zero-
        sized while collapsed).
    """

    icon_r: float
    popup_x: float
    popup_y: float
    popup_w: float
    popup_h: float
    title_h: float
    body_x: float
    body_y: float
    body_w: float
    body_h: float


def host_note_layout(
    text_h: float, *, collapsed: bool, metrics: Mapping[str, float]
) -> HostNoteLayout:
    """The full hosted-note layout for a wrapped body text height of
    ``text_h`` (ignored while collapsed).

    The icon sits centerc at local ``(0, 0)``; expanded, the post-it's
    bottom-left corner lands at ``(sticky_popup_gap, -sticky_popup_gap)``
    -- fixed above and to the right of the icon (SCHEMA, "Notes": not
    draggable).  Its width is the fixed ``sticky_width``; its height is
    the title band plus the padded body area, the body floored at
    ``sticky_body_min_h`` (same rule as a free note's :func:`note_layout`).
    """
    icon_r = float(metrics["sticky_icon_radius"])
    if collapsed:
        return HostNoteLayout(
            icon_r=icon_r,
            popup_x=0.0,
            popup_y=0.0,
            popup_w=0.0,
            popup_h=0.0,
            title_h=0.0,
            body_x=0.0,
            body_y=0.0,
            body_w=0.0,
            body_h=0.0,
        )
    gap = float(metrics["sticky_popup_gap"])
    pad = float(metrics["sticky_pad"])
    title_h = float(metrics["sticky_title_h"])
    width = float(metrics["sticky_width"])
    body_h = max(text_h, float(metrics["sticky_body_min_h"]))
    height = title_h + pad + body_h + pad
    popup_x = gap
    popup_y = -gap - height
    return HostNoteLayout(
        icon_r=icon_r,
        popup_x=popup_x,
        popup_y=popup_y,
        popup_w=width,
        popup_h=height,
        title_h=title_h,
        body_x=popup_x + pad,
        body_y=popup_y + title_h + pad,
        body_w=width - 2 * pad,
        body_h=body_h,
    )
