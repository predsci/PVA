"""The view-layer protocol module.

Shared mappings and constants every view codes against (SCHEMA, "GUI
surfaces" / "Node representation"):

- :data:`CURRENCY_COLORS` -- currency -> base hue.  Currency is shown on
  the **ports**, never the edges; subtype variants (``dataset(grid)`` /
  ``dataset(stack)``, ...) share their currency's base hue, which is why
  :func:`port_color` keys on ``Kind.currency`` alone.
- :data:`FAMILY_COLORS` / :func:`title_color` -- node family -> the
  title-band hue of its cards (the at-a-glance category coloring).
- :data:`EDGE_STYLES` -- data and component edges are neutral gray.
- :data:`BADGE_PALETTE` / :data:`BADGE_GLYPHS` / :func:`state_color` /
  :func:`state_glyph` -- the node badge vocabulary (dirty / evaluating
  / clean / error / pending), drawn as colored text glyphs so state
  badges cannot be confused with the colored port dots.
- :data:`FEEDBACK` -- the evaluation-feedback animation constants
  (evaluation glow, traveling edge dot, completion fade duration, persistent
  error red).
- :func:`type_icon` -- NodeSpec icon keys resolved through qtawesome,
  degrading gracefully to a null :class:`QIcon`.
- :data:`METRICS` / :data:`FONTS` / :data:`CANVAS_COLORS` -- canvas item
  geometry, fonts, and the remaining item colors; :func:`canvas_font`
  builds a role's :class:`QFont`.
- :data:`APP` -- application-level layout (window size, splitter sizes,
  palette geometry, zoom step, cascade offsets).
- :data:`CHROME` / :func:`build_palette` / :func:`chrome_qss` /
  :func:`apply_chrome` -- the Qt chrome (window frame, menus, dialogs,
  docks) painted with a :class:`QPalette` under the ``Fusion`` style
  plus the shipped ``chrome.qss`` token-template asset (rendered via
  :func:`chrome_tokens` / :func:`render_qss`), applied app-wide once at
  startup; :func:`apply_form_spacing` / :func:`apply_pane_margins` are
  the matching layout helpers every form/pane root uses for consistent
  field spacing and margins.
- Z-values shared by the canvas items (draw ordering -- not
  stylesheet-overridable).

The color, metric, font, and app-layout tables can all be overridden by
a **TOML stylesheet** at :func:`stylesheet_path`
(``<PVA home>/style.toml``), loaded via :func:`load_stylesheet` once
at app startup (edit a value, then restart -- there is no live reload):
:func:`write_default_stylesheet` seeds the file with the shipped
defaults, schema-driven, so every overridable key is discoverable and
the template can never drift from the tables.  Only keys that already
exist are accepted (typos warn and are skipped); each key's own default
value sets its validation rule -- bools must stay bools, numbers accept
int or float (never a bool), a color-parsing string default requires
another valid color, any other string default (e.g. ``terminal_family``)
accepts any string.

All Qt objects are created lazily inside factory functions -- importing
this module never needs a ``QApplication`` (colors, pens, fonts, and
null icons are constructible without one; qtawesome icons degrade to
null icons headless).
"""

from __future__ import annotations

import importlib.resources
import logging
import math
import re
import tomllib
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontDatabase,
    QIcon,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
)

from ..base.errors import ValidationError
from ..base.nodes.abc import Kind
from ..base.paths import cache_dir, config_dir, ensure_dir
from ..base.registries import FAMILIES, NODE_REGISTRY
from ..utils.typing import PathLike
from .menu_corners import MenuCorners

if TYPE_CHECKING:
    from PySide6.QtGui import QFontMetrics
    from PySide6.QtWidgets import (
        QApplication,
        QComboBox,
        QFormLayout,
        QHBoxLayout,
        QLayout,
        QListWidget,
    )

#: Hoisted module-level import: a function-local ``import
#: qtawesome`` re-executed the module lookup on every call (compounded
#: by ``type_icon`` running once per paint before the per-item icon
#: cache); ``qta`` is ``None`` when qtawesome is not installed, and
#: :func:`qta_icon` degrades to a null icon either way.
try:
    import qtawesome as qta
except ImportError:  # pragma: no cover -- qtawesome is a pinned dependency
    qta = None  # type: ignore[assignment]

_log = logging.getLogger(__name__)

__all__ = [
    "CURRENCY_COLORS",
    "FAMILY_COLORS",
    "DEFAULT_TITLE_COLOR",
    "FALLBACK_COLOR",
    "EDGE_STYLES",
    "BADGE_PALETTE",
    "BADGE_GLYPHS",
    "BADGE_ORDER",
    "FEEDBACK",
    "SEVERITY_COLORS",
    "SELECTION_COLOR",
    "stylesheet_path",
    "port_color",
    "title_color",
    "edge_pen",
    "state_color",
    "state_glyph",
    "ICON_GLYPHS",
    "icon_glyph",
    "badge_font",
    "aggregate_badge",
    "type_icon",
    "qta_icon",
    "color_swatch_icon",
    "load_stylesheet",
    "write_default_stylesheet",
    "style_default",
    "style_value",
    "validate_style_value",
    "set_style_value",
    "save_stylesheet",
    "reset_style_defaults",
    "style_default_diff",
    "CardPens",
    "CardFonts",
    "resolved_pens",
    "resolved_fonts",
    # item metrics / fonts / colors / app layout
    "METRICS",
    "FONTS",
    "CANVAS_COLORS",
    "APP",
    "canvas_font",
    "ui_font",
    "monospace_font",
    "font_scale",
    "nudge_font_scale",
    "FONT_SCALE_MIN",
    "FONT_SCALE_MAX",
    "FONT_SCALE_STEP",
    "bold_variant",
    "shadow_margin",
    "paint_card_glow",
    "paint_card_shadow",
    "compact_field_width",
    "card_list_min_height",
    "list_min_height",
    "list_fit_height",
    "compact_combo",
    # application chrome (Qt palette / QSS)
    "CHROME",
    "build_palette",
    "write_chrome_assets",
    "chrome_tokens",
    "render_qss",
    "chrome_qss",
    "load_app_fonts",
    "apply_chrome",
    "apply_form_spacing",
    "apply_pane_margins",
    "pack_row",
    # z-values
    "Z_GROUP",
    "Z_EDGE",
    "Z_NODE",
    "Z_NOTE",
    "Z_PORT",
    "Z_GHOST",
]

# ---------------------------------------------------------------------------
# Currency / port colors
# ---------------------------------------------------------------------------

#: Currency -> base hue (hex).  Subtype variants share the base hue
#: (SCHEMA, "GUI surfaces", Edge vocabulary).
CURRENCY_COLORS: dict[str, str] = {
    "primitive": "#76844e",  # olive -- raw building blocks
    "dataset": "#5c8194",  # dusty-blue -- structured data (grid & stack)
    "generator": "#c2975a",  # maple -- lazy engine handles
    "render": "#9b5348",  # russet -- scene-terminal actor/camera specs
}

#: Hue for unknown kinds and no-output anchors.
FALLBACK_COLOR: str = "#6e767e"

#: Selection highlight (borders, hover).
SELECTION_COLOR: str = "#c2975a"


def port_color(kind: Kind | None) -> QColor:
    """The port fill color for a payload kind.

    Parameters
    ----------
    kind : Kind or None
        The port's (first accepted, or output) kind.  Subtypes share
        the currency's base hue; ``None`` (no output / unknown) maps to
        the neutral fallback.

    Returns
    -------
    QColor
        A fresh color object (callers may mutate freely).
    """
    if kind is None:
        return QColor(FALLBACK_COLOR)
    return QColor(CURRENCY_COLORS.get(kind.currency, FALLBACK_COLOR))


# ---------------------------------------------------------------------------
# Family / title-band colors
# ---------------------------------------------------------------------------

#: Node family -> title-band hue (hex).  Mid-tone chart hues: the band
#: sits behind dark ``CANVAS_COLORS["title_text"]``, so every entry
#: must keep that contrast (dark enough that a
#: ``lighter(METRICS["chrome_lighten"])`` selected variant still reads
#: distinctly).  Keys mirror ``registries.FAMILIES`` exactly.
FAMILY_COLORS: dict[str, str] = {
    "primitives": "#8e9b62",  # chart-1 -- raw building blocks
    "datasets": "#6f98aa",  # chart-3 -- dataset constructors
    "generators": "#c2975a",  # chart-4 -- lazy engine handles
    "materializers": "#c0b490",  # chart-7 -- demand-driven data pulls
    "functions": "#8c739e",  # chart-5 -- in-memory transforms
    "leaves": "#65a98f",  # chart-6 -- plot / export / camera sinks
    "plotter": "#b86659",  # chart-2 -- viewport nodes
}

#: Title-band hue for unregistered type names (and the pre-stylesheet
#: neutral the bands used before family coloring).
DEFAULT_TITLE_COLOR: str = "#929aa2"  # gray-300: keeps the dark title text legible

# Sanity: family coloring covers the registry vocabulary exactly --
# catches a drifted FAMILIES tuple at import time.
assert set(FAMILY_COLORS) == set(FAMILIES)


def title_color(type_name: str, selected: bool = False) -> QColor:
    """The title-band color of a node card, keyed by its registered
    family.

    Parameters
    ----------
    type_name : str
        The node's registered type name (``NODE_REGISTRY`` key).  An
        unregistered name falls back to :data:`DEFAULT_TITLE_COLOR`,
        never raising -- the band is decoration, not validation.
    selected : bool, optional
        Selected cards get a slightly lightened band (the selection
        state itself lives on the border pen).

    Returns
    -------
    QColor
        A fresh color object (callers may mutate freely).
    """
    try:
        family = NODE_REGISTRY.get(type_name).family
    except KeyError:
        family = None
    color = QColor(FAMILY_COLORS.get(family, DEFAULT_TITLE_COLOR))
    return color.lighter(int(METRICS["chrome_lighten"])) if selected else color


# ---------------------------------------------------------------------------
# Edge styles
# ---------------------------------------------------------------------------

#: Edge pen specs, flattened (data and component edges are neutral gray
#: -- currency lives on the ports); also the drag-to-connect ghost's
#: pen width/dash and the edge hit-test / tangent geometry.
EDGE_STYLES: dict[str, object] = {
    "data_color": "#98a1aa",
    "data_width": 2.0,
    "component_color": "#98a1aa",
    "component_width": 1.6,
    #: Event edges (SCHEMA, Plotter): dashed -- a source, not a data
    #: flow, drawn to read differently even though currency stays on
    #: the ports.
    "event_color": "#98a1aa",
    "event_width": 2.0,
    "event_dash_on": 6.0,
    "event_dash_off": 4.0,
    "ghost_width": 2.0,
    "ghost_dash_on": 4.0,
    "ghost_dash_off": 4.0,
    #: Width of the grab zone around an edge path (scene units) -- the
    #: pens are 1-2 px, far too thin to right-click reliably.
    "hit_width": 12.0,
    #: The cubic path's minimum horizontal tangent length.
    "min_tangent": 30.0,
    #: The angled (orthogonal) path's first leg out of a port, before
    #: turning toward the other endpoint (``edge_item.py``'s
    #: :func:`~.canvas.edge_item.elbow_path`).
    "elbow_stub": 24.0,
    #: The angled path's corner-rounding radius; ``0`` gives sharp
    #: corners.
    "elbow_radius": 6.0,
    #: Side of the square drawn at each break point of a hovered angled
    #: link.
    "waypoint_size": 6.0,
    #: The Cut Connections line's pen width and dash pattern (drawn in
    #: the error color).
    "cut_width": 1.5,
    "cut_dash_on": 4.0,
    "cut_dash_off": 3.0,
    #: Side of the knife icon drawn at the cut line's midpoint.
    "cut_icon_size": 18.0,
}


def edge_pen(style: str) -> QPen:
    """A pen for one edge style (``'data'`` | ``'component'`` |
    ``'event'``) -- solid, except ``'event'`` which is dashed
    (``EDGE_STYLES["event_dash_on"/"event_dash_off"]``).

    Raises
    ------
    KeyError
        On an unknown style name.
    """
    color = EDGE_STYLES[f"{style}_color"]
    width = EDGE_STYLES[f"{style}_width"]
    pen = QPen(QColor(str(color)), float(width))  # type: ignore[arg-type]
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    dash_on = EDGE_STYLES.get(f"{style}_dash_on")
    dash_off = EDGE_STYLES.get(f"{style}_dash_off")
    if dash_on is not None and dash_off is not None:
        pen.setDashPattern([float(dash_on), float(dash_off)])  # type: ignore[list-item]
    return pen


# ---------------------------------------------------------------------------
# Badge palette
# ---------------------------------------------------------------------------

#: Badge state -> hex color (the NodeModel badge vocabulary).
BADGE_PALETTE: dict[str, str] = {
    "dirty": "#c2975a",  # maple -- payload out of date
    "evaluating": "#d5ad72",  # matches the feedback hue
    "clean": "#65a98f",  # artemisia
    "error": "#b85e5e",  # persists with the error border
    "pending": "#8c739e",  # violet -- awaiting a pass
}

#: Aggregation precedence, highest first (SCHEMA, Groups: "error if
#: any member errored, evaluating if any is evaluating").
BADGE_ORDER: tuple[str, ...] = (
    "error",
    "evaluating",
    "pending",
    "dirty",
    "clean",
)


#: Badge state -> the glyph drawn in the title bar.  Text-presentation
#: characters only (never emoji-rendering ones): a *shape* per state so
#: badges cannot be confused with the colored port dots.  Keys mirror
#: `BADGE_PALETTE` exactly.
BADGE_GLYPHS: dict[str, str] = {
    "dirty": "!",
    "evaluating": "⟳",  # clockwise gapped arrow
    "clean": "✓",  # check mark
    "error": "✗",  # ballot x
    "pending": "…",  # horizontal ellipsis
}

# Sanity: every badge state has both a color and a glyph -- catches a
# drifted vocabulary at import time.
assert set(BADGE_GLYPHS) == set(BADGE_PALETTE)


def state_color(badge: str) -> QColor:
    """The badge glyph color for a badge state string.

    Unknown badges fall back to the neutral gray, never raising -- the
    badge is decoration, not validation.
    """
    return QColor(BADGE_PALETTE.get(badge, FALLBACK_COLOR))


def state_glyph(badge: str) -> str:
    """The badge glyph for a badge state string.

    Unknown badges fall back to ``'?'``, never raising -- the badge is
    decoration, not validation.
    """
    return BADGE_GLYPHS.get(badge, "?")


def badge_font() -> QFont:
    """The bold badge-glyph font, pixel-sized to the badge rect
    (``METRICS['badge_size']``) so glyph and geometry scale together."""
    font = QFont()
    font.setPixelSize(int(METRICS["badge_size"]))
    font.setBold(True)
    return font


#: Small toolbar-glyph vocabulary not tied to a badge state -- text-
#: presentation characters only, same rule as :data:`BADGE_GLYPHS`.
#: The range editor's width-lock toggle and the derived-default
#: "reset to auto" button.
ICON_GLYPHS: dict[str, str] = {
    "lock": "⚿",
    "reset": "↺",
    #: The parameter pane's pickable-row button (SCHEMA, "the pickable-
    #: parameter ⌖ affordance"; ``panes.py``).
    "pick": "⌖",
    #: The range editor's "symmetric about zero" toggle (``editors.py``).
    "symmetric": "±",
    #: A hosted note's corner icon glyph (SCHEMA, "Notes"; painted like
    #: ``_CardPaintMixin._paint_badge``, not qtawesome).
    "note": "✎",
    #: The Macro editor's gesture-capture "Clear" button (SCHEMA,
    #: "Macros"; ``views/macro_ui.py``).
    "clear": "✕",
    #: The STRLIST editor's Add/Remove buttons (``editors.py``'s
    #: ``_make_strlist_editor``).
    "add": "+",
    "remove": "−",
    #: The parameter pane's ⊕/⊖ catalog-port toggle (SCHEMA § parameter
    #: ports; ``panes.py``): adds/removes a linkable
    #: parameter's input port.
    "expose": "⊕",
    "unexpose": "⊖",
}


def icon_glyph(name: str) -> str:
    """One :data:`ICON_GLYPHS` entry.

    Unknown names fall back to ``'?'``, never raising -- the glyph is
    decoration, not validation.
    """
    return ICON_GLYPHS.get(name, "?")


def aggregate_badge(badges: Iterable[str]) -> str:
    """The aggregate badge of a collapsed group's members.

    Highest-precedence member state wins per :data:`BADGE_ORDER`; an
    empty iterable aggregates to ``'clean'``.
    """
    present = set(badges)
    for state in BADGE_ORDER:
        if state in present:
            return state
    return "clean"


# ---------------------------------------------------------------------------
# Evaluation feedback
# ---------------------------------------------------------------------------

#: Evaluation-feedback animation constants (SCHEMA, "GUI surfaces",
#: Evaluation feedback): the pulsing glow around the evaluating card
#: (``glow*``), the traveling dot on its incoming edges (``dot*``; set
#: ``edge_style = "dash"`` for the dashed-offset look in ``hue``), the
#: completion fade (``flash_ms``) and the persistent error red.
FEEDBACK: dict[str, object] = {
    "hue": "#d5ad72",  # dashed-edge hue -- matches the evaluating badge
    "error": "#b85e5e",  # persistent failure border
    "flash_ms": 350,  # completion glow fade-out duration
    "tick_ms": 40,  # animation period
    "dash_step": 1.0,  # dash-offset advance per tick (pen-width units)
    "dash_on": 3.0,  # feedback dash pattern: on (pen-width units)
    "dash_off": 3.0,  # feedback dash pattern: off (pen-width units)
    "width": 2.4,  # feedback pen width
    "glow": "#fff1b8",  # the evaluating card's glow and the edge dot
    "glow_alpha": 0.9,  # glow opacity at full level
    "glow_radius": 16.0,  # glow reach beyond the card (scene units)
    "glow_period_ms": 1100,  # one pulse cycle
    "glow_floor": 0.35,  # pulse minimum as a fraction of full level
    "glow_layers": 6,  # stepped-alpha layers faking the blur
    "edge_style": "dot",  # "dot" (traveling dot) or "dash" (dashed offset)
    "dot_radius": 3.5,  # traveling dot core radius
    "dot_glow_radius": 10.0,  # traveling dot halo radius
    "dot_speed": 0.02,  # dot travel as a path fraction per nominal tick
}

# ---------------------------------------------------------------------------
# Terminal severities
# ---------------------------------------------------------------------------

#: LogRecord severity -> hex color for the terminal pane.
SEVERITY_COLORS: dict[str, str] = {
    "info": "#929aa2",
    "warning": "#d5ad72",
    "error": "#d88787",
}


# ---------------------------------------------------------------------------
# Item metrics, fonts, remaining canvas colors, app layout, and z-values
# ---------------------------------------------------------------------------

#: Canvas item geometry: card/port/component sizes, radii, pen widths,
#: and the pending-actor opacity scale.  Consumers read this dict live
#: (module-level aliases like ``_M = style.METRICS`` still track
#: stylesheet overrides -- it is mutated in place, never reassigned).
METRICS: dict[str, float] = {
    "node_width": 192.0,
    "title_h": 26.0,
    "pad": 8.0,
    "port_r": 5.0,
    "port_slot": 20.0,
    "body_min_h": 28.0,
    "component_h": 20.0,
    "pending_opacity": 0.3,
    "card_radius": 10.0,
    "component_radius": 4.0,
    "control_radius": 3.0,
    "badge_size": 10.0,
    "badge_inset": 42.0,
    "control_size": 16.0,
    "control_inset": 24.0,
    "icon_size": 16.0,
    "icon_pos": 5.0,
    "title_gutter": 26.0,
    "title_reserve": 60.0,
    #: The toggle strip below the port body and its centerc expand
    #: chevron.
    "chevron_size": 9.0,
    "chevron_inset": 2.0,
    "toggle_h": 16.0,
    "payload_gap": 6.0,
    "component_gap": 3.0,
    "port_halo": 3.0,
    "bound_halo": 2.0,
    "component_port_scale": 0.75,
    #: An output/component port dot's diamond circumradius, as a
    #: multiple of its (possibly ``component_port_scale``d) circle
    #: radius (``node_item.py``, ``PortDot.paint``) -- only inputs stay
    #: circles.
    "port_diamond_scale": 1.25,
    "component_text_inset": 6.0,
    "glyph_inset": 4.0,
    "card_border_width": 1.0,
    "selection_border_width": 2.0,
    "feedback_border_width": 2.5,
    "group_border_width": 1.4,
    "ghost_border_width": 1.0,
    "port_outline_width": 1.0,
    "port_highlight_width": 2.5,
    "port_ring_width": 1.6,
    "control_border_width": 1.0,
    "control_glyph_width": 1.6,
    "chevron_width": 1.2,
    "box_border_width": 1.0,
    "editor_nudge": 4.0,
    "payload_header_h": 16.0,
    "payload_inset": 4.0,
    "plotter_diameter": 96.0,
    #: The opacity-curve editor's drawn control-point radius and the
    #: radius within which a click grabs one (``opacity_curve.py``).
    "curve_point_r": 3.5,
    "curve_hit_r": 9.0,
    #: The RTP Plotter card's "RTP" caption's inset from the circle's
    #: bottom edge (``canvas/plotter_item.py``).
    "plotter_caption_gap": 14.0,
    #: The pickable-row ``⌖`` button's fixed width (``panes.py``).
    "pick_button_width": 28.0,
    #: The STRLIST editor's inner-list height cap and the checkable
    #: combo's popup list cap (``editors.py``, ``checkable_combo.py``).
    "multichoice_max_h": 96.0,
    #: The MULTICHOICE editor's list row cap: it grows to fit its
    #: choices (down to ``card_list_min_rows``) but never taller than
    #: this many rows (``editors.py``'s ``_size_multichoice_list``).
    "multichoice_max_rows": 10.0,
    #: FLOAT / RANGE spin editors' decimal places (``panes.py``).
    "float_decimals": 6.0,
    #: The Camera tab's observer-pose spin editors' decimal places
    #: (``camera_tab.py``) -- coarser than ``float_decimals``, since
    #: sub-milli-radian/-degree precision is never meaningful for a
    #: camera pose.
    "observer_decimals": 3.0,
    #: The Animate editor's Encoding tab bitrate spin's decimal places
    #: (``animate_ui.py``) -- a target Mbit/s rate needs no more than
    #: one, unlike ``float_decimals``' general-purpose precision.
    "bitrate_decimals": 1.0,
    #: The optional-port ring's inset from the dot radius (``node_item.py``,
    #: ``PortDot.paint``).
    "port_ring_inset": 1.5,
    #: Generic small-widget padding (chrome.qss token; ``palette.py``'s
    #: ``QuickAddPalette`` layout spacing).
    "chrome_padding": 4.0,
    #: Generic wide small-widget padding (chrome.qss token;
    #: ``palette.py``'s ``QuickAddPalette`` layout margins).
    "chrome_padding_wide": 8.0,
    #: Chrome QSS corner radius (chrome.qss token -- buttons, fields,
    #: the scroll-bar handle).
    "chrome_radius": 6.0,
    #: ``QMenu`` popup corner radius (chrome.qss token), larger than
    #: ``chrome_radius`` so a menu reads as a floating card.  The popup
    #: window is made translucent on polish (``menu_corners.py``) so
    #: the area outside the curve is clear rather than window-colored.
    "menu_radius": 10.0,
    #: Chrome QSS border width, in px (chrome.qss token -- QToolTip,
    #: QTabBar tabs, QMenu, and the focus ring).
    "chrome_border_px": 1.0,
    #: ``QColor.lighter()`` percentage for a selected node card's
    #: title-band (``style.py``, :func:`title_color`).
    "chrome_lighten": 108.0,
    #: Scalar-bar layout fractions (``viewport.py``,
    #: ``QtPlot3d._adjust_scalar_bars``): ``x`` is each bar's horizontal
    #: position, ``y0`` the first bar's vertical position, ``dy`` the
    #: vertical spacing between stacked bars.
    "scalar_bar_x": 0.2,
    "scalar_bar_y0": 0.05,
    "scalar_bar_dy": 0.1,
    #: The Macro Mode corner hint's point size (``viewport.py``,
    #: ``PlotViewport.set_mode_hint`` -- a pyvista ``add_text`` call, a
    #: different size scale than the Qt-widget ``FONTS`` table).
    "mode_hint_font_size": 14.0,
    #: The edge cubic path's tangent length as a fraction of the
    #: endpoints' straight-line distance (``edge_item.py``,
    #: :func:`~.canvas.edge_item.cubic_path`; floored by
    #: ``EDGE_STYLES["min_tangent"]`` -- distance, not just
    #: horizontal span, once tangents can leave any of the four sides).
    "edge_tangent": 0.5,
    #: An expanded group's ``GroupBoxItem`` frame padding around its
    #: members' union bounding rect (its title band reuses ``title_h``,
    #: SCHEMA "Groups").
    "group_pad": 16.0,
    #: A collapsed group's ``GroupCardItem`` width (SCHEMA, "Groups").
    "group_card_width": 220.0,
    #: An expanded group's ``GroupBoxItem`` fill alpha, 0..1 (SCHEMA,
    #: "Groups" -- Stacking order): translucent so an edge
    #: crossing under the box stays visible; the collapsed
    #: ``GroupCardItem`` stays opaque.  A light enough tint that edges
    #: beneath read clearly even in a deeply nested box.
    "group_fill_opacity": 0.4,
    #: Edge length of a parameter ``DialKnob`` (``views/dial.py``), px.
    "dial_size": 40.0,
    #: Stroke width of a ``DialKnob``'s track and value arc, px.
    "dial_track_px": 3.0,
    #: Form field outer minimum height, in px (chrome.qss token
    #: ``field_min_h``; also the ``QComboBox::drop-down`` width and the
    #: derivation of ``field_content_h``).
    "field_min_h": 28.0,
    #: Minimum height of one row in any ``QComboBox`` popup list, in px
    #: (chrome.qss token ``combo_row_h`` on ``QAbstractItemView::item``;
    #: the Macro editor's ``KindBadgeDelegate.sizeHint`` clamps to the
    #: same value so every combo in a form shares one row height).
    "combo_row_h": 26.0,
    #: Form field inner vertical padding, in px (chrome.qss token).
    "field_pad_v": 4.0,
    #: Form field inner horizontal padding, in px (chrome.qss token).
    "field_pad_h": 8.0,
    #: ``QFormLayout`` vertical spacing between rows
    #: (:func:`apply_form_spacing`).
    "form_row_spacing": 6.0,
    #: ``QFormLayout`` horizontal spacing between label and field
    #: (:func:`apply_form_spacing`).
    "form_label_spacing": 10.0,
    #: Pane / dialog root layout margin on every side
    #: (:func:`apply_pane_margins`; replaces the retired
    #: ``form_margin``).
    "pane_margin": 8.0,
    #: A pane's title bar padding around its title text -- the main
    #: window's own ``QTabBar::tab`` (chrome.qss token, docked panes'
    #: tab groups) and ``PaneHeader``'s horizontal layout margins (its
    #: height is pinned to the tab bar's instead).
    "pane_header_pad": 8.0,
    #: ``QPushButton`` / ``QToolButton`` horizontal padding, in px
    #: (chrome.qss token).
    "button_pad_h": 12.0,
    #: ``QMenu`` / ``QMenuBar`` item vertical padding, in px (chrome.qss
    #: token).
    "menu_item_pad_v": 4.0,
    #: ``QMenu`` item horizontal padding, in px (chrome.qss token).
    "menu_item_pad_h": 20.0,
    #: ``QSpinBox`` / ``QDoubleSpinBox`` up/down button width, in px
    #: (chrome.qss token).
    "indicator_size": 16.0,
    #: The token-tinted spin/combo arrow glyph's width/height, in px:
    #: :func:`write_chrome_assets` writes
    #: the SVG at this size, and ``chrome.qss``'s ``::up-arrow``/
    #: ``::down-arrow`` rules render it at the same size.
    "spin_arrow_w": 8.0,
    "spin_arrow_h": 5.0,
    #: ``QScrollBar`` thickness, in px (chrome.qss token).
    "scrollbar_size": 10.0,
    #: A compact spin box's minimum visible digit/character count
    #: (:func:`compact_field_width`; ``spinboxes.py``'s
    #: ``_OptionalSpinMixin``) -- unbounded spins no longer size from
    #: ``textFromValue(±1e12)``.
    "field_chars": 8.0,
    #: ``QComboBox.minimumContentsLength`` for every editor combo
    #: (:func:`compact_combo`) -- the popup still shows full entry
    #: names; only the closed field's minimum shrinks.
    "combo_chars": 10.0,
    #: The cache-override radio's square size (``node_item.py``,
    #: :meth:`~.canvas.node_item.NodeItem._cache_toggle_rect`).
    "cache_toggle_size": 12.0,
    #: The cache-override radio's inset from the card's right edge
    #: (``node_item.py``, :meth:`~.canvas.node_item.NodeItem.
    #: _cache_toggle_rect`).
    "cache_toggle_inset": 8.0,
    #: The radio's inner-fill diameter, as a fraction of the ring, while
    #: forced/pinned on (``node_item.py``,
    #: :meth:`~.canvas.node_item._CardPaintMixin._paint_cache_marks`).
    "cache_toggle_dot_scale": 0.5,
    #: The cached-payload dot's square size (``node_item.py``,
    #: :meth:`~.canvas.node_item.NodeItem._cache_mark_rect`).
    "cache_mark_size": 6.0,
    #: The gap between the cached-payload dot and the cache-override
    #: radio (``node_item.py``, :meth:`~.canvas.node_item.NodeItem.
    #: _cache_mark_rect`).
    "cache_mark_gap": 6.0,
    #: The cache-override radio's ring pen width (``node_item.py``,
    #: :func:`_build_pens`).
    "cache_toggle_ring_width": 1.2,
    #: The COLOR editor's swatch button's fixed square size, in px
    #: (``panes.py``/``editors.py``; widget-side geometry, not a
    #: chrome.qss token).
    "swatch_size": 18.0,
    #: The canvas dot grid's spacing, in scene units (``GraphView.
    #: drawBackground``).
    "grid_spacing": 24.0,
    #: The grid dot's cosmetic pen size, in px.
    "grid_dot_size": 1.5,
    #: The view's horizontal scale (``self.transform().m11()``) below
    #: which the grid stops drawing (zoomed far out -- avoids a
    #: moiré/solid-fill wash of dots).
    "grid_min_scale": 0.45,
    #: Painted card-shadow offset/blur/fade (:func:`paint_card_shadow`),
    #: canvas items only -- node/group/plotter cards, never chrome.
    "shadow_offset_x": 0.0,
    "shadow_offset_y": 3.0,
    "shadow_blur": 12.0,
    "shadow_alpha": 0.45,
    #: The number of stepped-alpha layers :func:`paint_card_shadow`
    #: paints (0 disables painted shadows entirely).
    "shadow_layers": 5,
    #: The splash card's size, in px (:class:`~.splash.PvaSplash`).
    "splash_width": 440.0,
    "splash_height": 380.0,
    #: The splash logo's rendered size, in px.
    "splash_logo_size": 200.0,
    #: The splash card's top/logo padding, in px.
    "splash_pad": 32.0,
    #: A sticky note's fixed width, in scene units (SCHEMA, "Notes") --
    #: height derives from the wrapped body text.
    "sticky_width": 200.0,
    #: A sticky note's title band height -- also its collapsed height
    #: (the title bar is the only region surviving collapse).
    "sticky_title_h": 22.0,
    #: A sticky note's inner padding, on every side of the body text.
    "sticky_pad": 6.0,
    #: A sticky note's card corner radius.
    "sticky_radius": 6.0,
    #: A sticky note's border pen width.
    "sticky_border_width": 1.0,
    #: A sticky note's body area's minimum height (a short/empty body
    #: still reserves this much).
    "sticky_body_min_h": 24.0,
    #: A hosted note's corner icon (SCHEMA, "Notes"): radius, distance
    #: outside the host's corner point, gap between the icon and its
    #: expanded post-it, and border pen width.
    "sticky_icon_radius": 9.0,
    "sticky_icon_offset": 4.0,
    "sticky_popup_gap": 4.0,
    "sticky_icon_border_width": 1.0,
    #: The Settings window's left-hand nav list's fixed width, in px
    #: (SCHEMA § Global settings -- Defaults | Style | Shortcuts).
    "settings_nav_width": 120.0,
    "settings_nav_row_h": 32.0,
    #: The Parameter combo's open-list kind badge (SCHEMA, "Macros";
    #: ``views/macro_ui.py``'s ``KindBadgeDelegate``) and the Terminal
    #: header's unread-count pills (``chrome.qss``'s
    #: ``QLabel[role="badge"]``): corner radius, inner padding, and the
    #: gap before the label text.
    "badge_radius": 4.0,
    "badge_pad_h": 6.0,
    "badge_pad_v": 1.0,
    "badge_gap": 8.0,
    #: The Terminal header's unread-count badges (``PaneHeader.
    #: set_badges``): the circle's diameter.  A one-digit count is a
    #: circle; a wider count grows into a pill of the same height and
    #: end radius (``chrome.qss``'s ``@unread_badge_radius``, derived as
    #: half of this).
    "unread_badge_diameter": 16.0,
    #: A Macro card's one-keycap-per-key body row (SCHEMA, "Macros";
    #: ``views/macro_ui.py``'s ``MacroCard``): corner radius, inner
    #: padding, the gap between caps, and the bottom-border "keycap"
    #: shadow width.
    "keycap_radius": 5.0,
    "keycap_pad_h": 7.0,
    "keycap_pad_v": 2.0,
    "keycap_gap": 4.0,
    "keycap_shadow_px": 2.0,
    #: A Macro card's outer padding and its title/body row gap (SCHEMA,
    #: "Macros"; ``views/macro_ui.py``'s ``MacroCard``).
    "macro_card_pad": 8.0,
    "macro_card_gap": 6.0,
    #: The minimum number of rows a growing "multi-add" list (a card
    #: list -- ``DriverCardList`` / ``MacroCardList`` -- or the STRLIST
    #: editor's plain row list) reserves height for, even when it holds
    #: fewer entries or none at all; scrollable beyond that
    #: (:func:`card_list_min_height` / :func:`list_min_height`).
    "card_list_min_rows": 3.0,
    #: The table icon's square size, above a component row's inner
    #: payload box (SCHEMA § Node representation -- the table icon
    #: pop-out; ``node_item.py``'s ``TableIconItem``).
    "table_icon_size": 11.0,
    #: A parameter-pane card's outer padding and the gap between
    #: adjacent cards (SCHEMA § parameter ports;
    #: ``views/panes.py``'s ``_ParamCard`` -- mirrors ``macro_card_pad``
    #: / ``macro_card_gap``'s role).  The sole inset
    #: (``_ParamCard.body``'s layout margins are
    #: zero) -- raised 8 -> 12 since it no longer stacks on Fusion's
    #: default ~9px layout margin.
    "param_card_pad": 12.0,
    "param_card_gap": 6.0,
    #: ``GraphView.fit_all``/``fit_selection``'s padding around the
    #: fitted rect (Canvas tab "Fit all" / ``Ctrl+Shift+-``;
    #: "Fit selection" / ``Ctrl+Shift+=``).
    "fit_pad": 40.0,
    #: :meth:`~_pva.controllers.editing.GraphEditingController.
    #: optimize_layout`'s column/row gaps, in scene units (Canvas tab
    #: "Optimize Layout" / ``Ctrl+Shift+L``).
    "layout_col_gap": 60.0,
    "layout_row_gap": 32.0,
}

#: Canvas item fonts, plus the app-wide ``family``/``base_size``
#: (:func:`apply_chrome` / :func:`load_app_fonts`).  A ``*_size`` of
#: ``0`` means "leave the platform default point size" (see
#: :func:`canvas_font`); the terminal pane builds its own
#: :class:`QFont` straight from ``terminal_family`` / ``terminal_size``,
#: independent of ``family``/``base_size``.
FONTS: dict[str, object] = {
    "title_size": 0,
    "title_bold": True,
    "port_label_size": 7.5,
    "component_label_size": 8.0,
    "caption_size": 8.0,
    "payload_caption_size": 7.0,
    #: The parameter pane's row and group title point size (``panes.py``);
    #: captions under a row keep ``caption_size``.
    "param_label_size": 10.0,
    "error_label_size": 10.0,
    "terminal_family": "Menlo",
    "terminal_size": 0,
    #: A pane's title bar point size (``PaneHeader`` and the main
    #: window's tab-group labels, via :func:`canvas_font`'s ``'header'``
    #: role); ``0`` leaves the platform default.
    "header_size": 14.0,
    #: A pane's title bar bold flag (same widgets).
    "header_bold": True,
    #: The parameter pane's informational note caption's italic flag
    #: (``panes.py``).
    "note_italic": True,
    #: The splash screen's app-name / version / loading-line point
    #: sizes (:class:`~.splash.PvaSplash`).
    "splash_title_size": 20.0,
    "splash_version_size": 11.0,
    "splash_status_size": 12.0,
    #: The splash screen's app-name line's bold flag.
    "splash_title_bold": True,
    #: The app-wide UI/canvas/splash font family (:func:`apply_chrome`,
    #: :func:`load_app_fonts`) -- blank means "leave the platform
    #: default" (the terminal pane always stays ``terminal_family``).
    "family": "Roboto Condensed",
    #: The app-wide font point size; ``0`` leaves the platform default.
    "base_size": 0,
    #: The UI font scale (SCHEMA § Global settings, Style -- Fonts): a
    #: multiplier on every *widget* font size this module hands out --
    #: the application font (``base_size`` or the platform default,
    #: :func:`apply_chrome`), the pane headers / parameter labels /
    #: captions (:func:`ui_font`), the terminal and value tables
    #: (:func:`monospace_font`) and the chrome's px sizes
    #: (``error_label_size`` / ``keycap_size``, :func:`chrome_tokens`)
    #: -- but never a canvas item's (node cards, notes: zoom the canvas
    #: instead; :func:`canvas_font`).  View ▸ Font Size and Settings ▸
    #: Style ▸ Fonts edit it; read through :func:`font_scale`, which
    #: clamps it to ``FONT_SCALE_MIN``..``FONT_SCALE_MAX``.
    "scale": 1.0,
    #: A sticky note's title band point size / bold flag (SCHEMA,
    #: "Notes"); ``0`` leaves the platform default.
    "sticky_title_size": 0,
    "sticky_title_bold": True,
    #: A sticky note's body point size.
    "sticky_body_size": 11.0,
    #: A hosted note's corner icon glyph point size (SCHEMA, "Notes").
    "sticky_icon_size": 9.0,
    #: The Parameter combo's open-list kind badge's pixel font size
    #: (SCHEMA, "Macros"; ``views/macro_ui.py``'s ``KindBadgeDelegate``).
    "badge_size": 10.0,
    #: A Macro card's keycap label's pixel font size (SCHEMA, "Macros";
    #: ``chrome.qss``'s ``QLabel[role="keycap"]``).
    "keycap_size": 11.0,
}

#: Canvas item colors not already covered by the tables above.  The
#: ghost edge's "rejected" tint is not listed here -- it reuses
#: ``FEEDBACK["error"]`` (see :class:`~.canvas.edge_item.GhostEdge`).
CANVAS_COLORS: dict[str, str] = {
    "background": "#2a3036",
    #: The fine dot grid painted under the cards (``GraphView.
    #: drawBackground``); toggled by ``APP["show_grid"]``.
    "grid_dot": "#48515a",
    "card_fill": "#353c44",
    "card_border": "#4b545e",
    "title_text": "#0b0c0d",
    #: The node header's type-icon tint (dark, so it reads against the
    #: family-colored title band).
    "title_icon": "#0b0c0d",
    "port_outline": "#dde2e6",
    "port_optional_fill": "#353c44",
    "component_fill": "#3e464f",
    "component_border": "#525b65",
    "component_text": "#e6e6e2",
    #: A selected component row's fill/border (SCHEMA § Node
    #: representation -- click a row to select it, then the table
    #: icon shows its values): a step brighter than ``component_fill``,
    #: bordered like the selection accent.
    "component_selected_fill": "#4a535e",
    "component_selected_border": "#c2975a",
    #: The table icon's glyph tint (matches the toggle chevron).
    "table_icon": "#c3cad1",
    "label_text": "#aab2ba",
    "group_border": "#8a939c",
    #: An expanded ``GroupBoxItem``'s frame fill -- a faint tint behind
    #: its members, distinct from an ordinary card's ``card_fill`` (a
    #: recessed well, darker than the canvas).
    "group_fill": "#23282e",
    "control_fill": "#3e464f",
    "control_border": "#69727c",
    "control_glyph": "#e6e6e2",
    "chevron": "#c3cad1",
    "ghost_fill": "#3e464f",
    "ghost_border": "#8a939c",
    "edge_ghost_neutral": "#8a939c",
    "edge_ghost_ok": "#65a98f",
    "payload_fill": "#3e464f",
    "payload_border": "#69727c",
    "caption_text": "#aab2ba",
    #: The opacity-curve editor's control-point fill and the fill of
    #: the selected point (``opacity_curve.py``).
    "curve_point_fill": "#e3b56b",
    "curve_point_selected": "#ffffff",
    "derived_text": "#8fb5c7",
    #: The Plotter's ``events`` output dot fill (SCHEMA § Plotter) --
    #: distinct from the ordinary ``dataset`` port hue so the dot that
    #: connects only to a Pick Point/Pick Mesh/Track Camera holder
    #: reads as visually special at a glance.
    "event_port": "#65a98f",
    #: The cache-override radio's ring, hollow/``auto`` (dim, matches
    #: ``control_border``).
    "cache_ring": "#69727c",
    #: The radio's ring, filled/``always`` (accent, matches
    #: ``SELECTION_COLOR``).
    "cache_ring_active": "#c2975a",
    #: The radio's ring on a pinned node (muted-filled, inert; matches
    #: ``label_text``).
    "cache_ring_pinned": "#aab2ba",
    #: The cached-payload dot fill (matches ``edge_ghost_ok``).
    "cache_mark": "#65a98f",
    #: Painted card-shadow fill (:func:`paint_card_shadow`) -- alpha
    #: carries the fade, this is always opaque black.
    "shadow": "#000000",
    #: A sticky note's card fill / title band fill / border / body text
    #: / title text (SCHEMA, "Notes") -- a muted amber family, distinct
    #: from every node-family hue, suited to the Shibui dark default.
    "sticky_fill": "#3f382a",
    "sticky_title_fill": "#8a7040",
    "sticky_border": "#a68f5c",
    "sticky_text": "#e6ddc8",
    "sticky_title_text": "#1a1710",
    #: A hosted note's corner icon fill / border / glyph (SCHEMA,
    #: "Notes") -- the same amber family as the free note's card.
    "sticky_icon_fill": "#3f382a",
    "sticky_icon_border": "#a68f5c",
    "sticky_icon_glyph": "#e6ddc8",
}

#: Application-level layout: window size, splitter sizes, palette
#: geometry, zoom step per wheel notch (partial notches and
#: Ctrl+trackpad scroll scale proportionally) plus the Canvas tab's
#: zoom-percent bounds, scene extent, the add/copy cascade offset, and
#: the GUI add-node default port sides.  The viewport's own background/
#: text/font-size tokens moved to Settings > Plotter
#: (``base/plotter_theme.py``) -- only the letterbox bars' color
#: (Qt chrome, not the pyvista theme) stays here.  The zoom/position/
#: port-side controls formerly on a separate canvas bar strip now live
#: on the Canvas tab (``views/canvas_tab.py``), one page of the
#: dockable bottom panes' tabbed Metrics/Canvas/Camera group
#: (``views/pane_docks.py``).  Startup-only (loaded before any
#: window/canvas item exists).
APP: dict[str, object] = {
    "window_width": 1600,
    "window_height": 900,
    "canvas_split": 800,
    "viewport_split": 800,
    #: The bottom dock area's initial height, in px -- the central
    #: widget above it, the
    #: canvas/viewport splitter, takes the rest of the window; no
    #: ``upper_split`` counterpart.
    "lower_split": 240,
    #: The bottom dock area's Parameters/Terminal/tab-group docks'
    #: initial widths (:class:`~_pva.views.pane_docks.PaneDocks`) --
    #: sum equals ``window_width``.
    "parameter_split": 534,
    "terminal_split": 533,
    "metrics_split": 533,
    "palette_width": 420,
    "palette_height": 340,
    "palette_max_rows": 12,
    "zoom_step": 1.15,
    #: The Canvas tab's zoom spin bounds, as a percent (``GraphView.
    #: set_zoom_percent`` / ``_zoom_by`` clamp wheel/pinch/Canvas-tab
    #: zooms to this range alike).
    "zoom_min_pct": 10,
    "zoom_max_pct": 800,
    #: ``GraphView.fit_selection``'s own cap on top of ``zoom_max_pct``
    #: -- keeps a single small
    #: selected node from being blown up to the full 800 % ceiling.
    "fit_selection_max_pct": 200,
    #: Whether a trackpad two-finger scroll pans the canvas (True) or
    #: zooms it (False); Ctrl (⌘ on macOS) does the other one.  A
    #: mouse wheel always zooms.
    "scroll_pans": True,
    #: The startup-default edge (link) style -- ``"curved"`` /
    #: ``"angled"`` / ``"straight"`` (``canvas/edge_item.py``'s
    #: ``EDGE_STYLE_CHOICES``).  The Canvas tab's Links combo
    #: (``canvas_tab.py``) changes ``GraphScene.edge_style`` live for
    #: the session; this key is only the value a fresh scene starts
    #: from.
    "edge_style": "curved",
    "scene_extent": 4000,
    "cascade_step": 32.0,
    "cascade_wrap": 12,
    #: The GUI add-node default port sides (``controllers/editing.py``'s
    #: ``add_node`` only -- template drops and session loads never
    #: apply this); must be legal ``Node.set_port_sides`` values.
    "new_node_input_side": "left",
    "new_node_output_side": "right",
    #: The letterbox bars a viewport shows while an LOS/FOV focus is
    #: applied -- a step darker than the plotter theme's own
    #: background (Settings > Plotter, ``base/plotter_theme.py``) so
    #: the frame reads as letterboxing, not a stray margin.
    "viewport_letterbox": "#0f1113",
    #: Whether ``GraphView.drawBackground`` paints the fine dot grid.
    #: Edited from the Canvas pane's Grid card.
    "show_grid": True,
    #: Snap node and collapsed-group drags, add-at-cursor placement and
    #: nudges to the dot grid; only while ``show_grid`` is on.  Edited
    #: from the Canvas pane's Grid card.
    "snap_nodes": False,
    #: Snap angled-link segment shifts and break points to the grid;
    #: only while ``show_grid`` is on.  Edited from the Canvas pane's
    #: Grid card.
    "snap_links": False,
    #: The splash screen's "Loading..." dot-animation tick period, ms.
    "splash_tick_ms": 350,
    #: How long the splash stays up after the window is ready, ms
    #: (fixed dwell; load time is on top of this).
    "splash_hold_ms": 500,
    #: The Settings window's initial size, in px (SCHEMA § Global
    #: settings -- Defaults | Style | Shortcuts).
    "settings_width": 760,
    "settings_height": 520,
    #: The Settings window's minimum size, in px -- each page's content
    #: sits in its own scroll area, so the window can shrink well below
    #: ``settings_width``/``settings_height`` and still reach every row.
    "settings_min_width": 480,
    "settings_min_height": 360,
    #: The Macro editor window's fixed size, in px (SCHEMA, "Macros" --
    #: Macros ▸ Edit Macros…).
    "macro_editor_width": 720,
    "macro_editor_height": 480,
    #: The Animate editor window's default size, in px (File ▸ Export ▸
    #: Animate…).
    "animate_editor_width": 900,
    "animate_editor_height": 720,
    #: The Animate editor window's minimum size, in px -- small enough
    #: that its two left-column boxes and tabbed right column
    #: (``AnimateEditor._build_left``/``_build_right``) stay usable
    #: once the dialog is shrunk below its default size.
    "animate_editor_min_width": 480,
    "animate_editor_min_height": 320,
    #: The dataset value table window's default/minimum size, in px
    #: (SCHEMA § Node representation -- the table icon pop-out).
    "table_window_width": 720,
    "table_window_height": 480,
    "table_window_min_width": 420,
    "table_window_min_height": 240,
    #: The Advanced disclosure group's expand/collapse animation
    #: duration, in ms (``views/panes.py``'s ``ParameterPane``, a
    #: ``superqt.QCollapsible``).
    "collapsible_ms": 120,
    #: A flat CHOICE row's (parameter or Settings key) minimum choice
    #: count before its editor becomes a searchable, type-to-filter
    #: combo (``superqt.QSearchableComboBox``) instead of a plain
    #: ``QComboBox`` (``views/editors.py``, ``views/settings.py``).
    "searchable_choice_min": 8,
}

#: Font role -> (``FONTS`` size key, ``FONTS`` bold key or ``None``).
_FONT_ROLES: dict[str, tuple[str, str | None]] = {
    "title": ("title_size", "title_bold"),
    "port_label": ("port_label_size", None),
    "component_label": ("component_label_size", None),
    "caption": ("caption_size", None),
    "payload_caption": ("payload_caption_size", None),
    #: Not a canvas item: the parameter pane's row and group titles.
    "param_label": ("param_label_size", None),
    #: Not a canvas item: every pane's title bar (``PaneHeader`` and the
    #: main window's tab-group bars) shares this role.
    "header": ("header_size", "header_bold"),
    #: A sticky note's title band / body text (SCHEMA, "Notes").
    "sticky_title": ("sticky_title_size", "sticky_title_bold"),
    "sticky_body": ("sticky_body_size", None),
    #: A hosted note's corner icon glyph (SCHEMA, "Notes").
    "sticky_icon": ("sticky_icon_size", None),
}


#: ``FONTS["scale"]``'s clamp range and the View ▸ Font Size step
#: (:func:`font_scale`, :func:`nudge_font_scale`).
FONT_SCALE_MIN = 0.5
FONT_SCALE_MAX = 3.0
FONT_SCALE_STEP = 0.1

#: The :data:`_FONT_ROLES` that dress Qt widgets rather than canvas
#: items -- the roles :func:`ui_font` serves (and scales).
_UI_FONT_ROLES: frozenset[str] = frozenset({"header", "param_label", "caption"})


def font_scale() -> float:
    """The live UI font scale (``FONTS["scale"]``), clamped to
    ``FONT_SCALE_MIN``..``FONT_SCALE_MAX``; a non-numeric or non-finite
    value (a hand-edited stylesheet) counts as ``1.0``."""
    try:
        scale = float(FONTS["scale"])  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(scale):
        return 1.0
    return min(max(scale, FONT_SCALE_MIN), FONT_SCALE_MAX)


def canvas_font(role: str) -> QFont:
    """A canvas item :class:`QFont` for one role.

    Parameters
    ----------
    role : str
        One of ``'title'`` / ``'port_label'`` / ``'component_label'`` /
        ``'caption'`` / ``'payload_caption'`` / ``'header'`` (a pane's
        title bar -- the one non-canvas role) /
        ``'sticky_title'`` / ``'sticky_body'`` (a sticky note's title
        band and body text, SCHEMA "Notes") / ``'sticky_icon'`` (a
        hosted note's corner icon glyph).

    Raises
    ------
    KeyError
        On an unknown role.

    A size of ``0`` (``title``'s default) leaves the platform default
    point size untouched -- the application font's *unscaled* size:
    :func:`apply_chrome` multiplies the application font by
    ``FONTS["scale"]`` for the widgets, and a canvas item divides it
    back out (the canvas has its own zoom; see :func:`ui_font` for the
    widget roles that do scale).
    """
    size_key, bold_key = _FONT_ROLES[role]
    font = QFont()
    size = float(FONTS[size_key])  # type: ignore[arg-type]
    if size:
        font.setPointSizeF(size)
    else:
        scale = font_scale()
        if scale != 1.0 and font.pointSizeF() > 0:
            font.setPointSizeF(font.pointSizeF() / scale)
    if bold_key is not None:
        font.setBold(bool(FONTS[bold_key]))
    return font


def ui_font(role: str) -> QFont:
    """A widget :class:`QFont` for one role: :func:`canvas_font`'s size
    for ``role`` times :func:`font_scale` -- the pane title bars and
    the main window's tab-group labels (``'header'``), the parameter
    pane's row and group titles (``'param_label'``), and the captions
    under them (``'caption'``, the one role shared with canvas items,
    which keep :func:`canvas_font`'s unscaled size).  A role size of
    ``0`` leaves the (already scaled) application font's point size
    untouched.

    Raises
    ------
    KeyError
        On a role outside the widget roles (``_UI_FONT_ROLES``).
    """
    if role not in _UI_FONT_ROLES:
        raise KeyError(role)
    size_key, bold_key = _FONT_ROLES[role]
    font = QFont()
    size = float(FONTS[size_key])  # type: ignore[arg-type]
    if size:
        font.setPointSizeF(size * font_scale())
    if bold_key is not None:
        font.setBold(bool(FONTS[bold_key]))
    return font


def bold_variant(font: QFont) -> QFont:
    """A bold copy of ``font`` -- the one place a view emphasizes an
    existing font (a table's highlighted column header, e.g.) bolds
    it, rather than hardcoding a fresh ``QFont(); setBold(True)`` of
    its own (every ``setBold(True)`` lives in this module;
    :func:`badge_font` is the sole, always-bold exception)."""
    bold = QFont(font)
    bold.setBold(True)
    return bold


def monospace_font() -> QFont:
    """A monospace :class:`QFont` built from the live
    ``FONTS["terminal_family"]``/``["terminal_size"]`` -- shared by the
    terminal pane (``views/panes.py``'s ``_terminal_font``, now a
    one-line delegate to this) and the dataset value table's cell font
    (``views/table_view.py``).  ``terminal_size`` is multiplied by the
    UI font scale (:func:`font_scale`); ``0`` inherits the application
    font, which :func:`apply_chrome` has already scaled."""
    font = QFont(str(FONTS["terminal_family"]))
    font.setStyleHint(QFont.StyleHint.Monospace)
    size = float(FONTS["terminal_size"])  # type: ignore[arg-type]
    if size:
        font.setPointSizeF(size * font_scale())
    return font


# ---------------------------------------------------------------------------
# Painted card shadows (canvas items only -- never chrome)
# ---------------------------------------------------------------------------


def shadow_margin() -> float:
    """The extra halo a painted card shadow needs beyond the card's own
    rect, in scene units -- ``max(|offset_x|, |offset_y|) + blur``, read
    live from :data:`METRICS` on every call so an overridden stylesheet
    is always reflected in a card's ``boundingRect()``.  Never smaller
    than the evaluation glow's reach (``FEEDBACK["glow_radius"]``)."""
    shadow = max(
        abs(float(METRICS["shadow_offset_x"])),
        abs(float(METRICS["shadow_offset_y"])),
    ) + float(METRICS["shadow_blur"])
    return max(shadow, float(FEEDBACK["glow_radius"]))  # type: ignore[arg-type]


def paint_card_glow(
    painter: QPainter,
    rect: QRectF,
    radius: float,
    level: float,
    *,
    ellipse: bool = False,
) -> None:
    """Paint the evaluation glow around a card: ``FEEDBACK["glow_layers"]``
    stepped-alpha fills in ``FEEDBACK["glow"]``, centered on ``rect``
    (no offset) and grown outward up to ``FEEDBACK["glow_radius"]``,
    their total opacity scaled by ``level`` (0..1).  A no-op at
    ``level <= 0``.  Rounded-rect by default; an ellipse when
    ``ellipse=True``."""
    layers = int(FEEDBACK["glow_layers"])  # type: ignore[arg-type]
    alpha = float(FEEDBACK["glow_alpha"]) * level  # type: ignore[arg-type]
    if level <= 0 or layers <= 0 or alpha <= 0:
        return
    reach = float(FEEDBACK["glow_radius"])  # type: ignore[arg-type]
    base_color = QColor(str(FEEDBACK["glow"]))
    painter.save()
    try:
        painter.setPen(Qt.PenStyle.NoPen)
        # Outermost first so the brighter inner layers stack on top.
        for i in range(layers, 0, -1):
            grow = reach * i / layers
            layer_rect = rect.adjusted(-grow, -grow, grow, grow)
            layer_color = QColor(base_color)
            layer_color.setAlphaF(
                max(0.0, min(1.0, alpha * (1 - (i - 1) / layers) / layers))
            )
            painter.setBrush(QBrush(layer_color))
            if ellipse:
                painter.drawEllipse(layer_rect)
            else:
                painter.drawRoundedRect(layer_rect, radius + grow, radius + grow)
    finally:
        painter.restore()


def paint_card_shadow(
    painter: QPainter, rect: QRectF, radius: float, *, ellipse: bool = False
) -> None:
    """Paint a soft drop shadow behind a card (the first paint step,
    before the card body): ``METRICS["shadow_layers"]`` stepped-alpha
    fills, each grown outward by a fraction of ``shadow_blur`` and
    offset by (``shadow_offset_x``, ``shadow_offset_y``) -- a cheap
    faked blur (no :class:`~PySide6.QtWidgets.QGraphicsDropShadowEffect`,
    which cannot composite several translucent layers the way a
    hand-stacked fill sequence can). Rounded-rect by default; an
    ellipse (the circular Plotter card) when ``ellipse=True``. A no-op
    when ``METRICS["shadow_layers"] <= 0`` or ``METRICS["shadow_alpha"]
    <= 0``. Canvas items only -- chrome never paints a shadow.
    """
    layers = int(METRICS["shadow_layers"])
    alpha = float(METRICS["shadow_alpha"])
    if layers <= 0 or alpha <= 0:
        return
    blur = float(METRICS["shadow_blur"])
    dx = float(METRICS["shadow_offset_x"])
    dy = float(METRICS["shadow_offset_y"])
    base_color = QColor(CANVAS_COLORS["shadow"])
    painter.save()
    try:
        painter.setPen(Qt.PenStyle.NoPen)
        for i in range(layers):
            grow = blur * (i + 1) / layers
            layer_rect = rect.adjusted(-grow, -grow, grow, grow).translated(dx, dy)
            layer_color = QColor(base_color)
            layer_color.setAlphaF(max(0.0, alpha * (1 - i / layers) / layers))
            painter.setBrush(QBrush(layer_color))
            if ellipse:
                painter.drawEllipse(layer_rect)
            else:
                painter.drawRoundedRect(layer_rect, radius, radius)
    finally:
        painter.restore()


# ---------------------------------------------------------------------------
# Resolved card pens / fonts (paint-time allocation cache)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CardPens:
    """The static (non-per-item-state) pens the card items paint with,
    resolved once from :data:`CANVAS_COLORS` / :data:`METRICS` /
    :data:`FEEDBACK` / :data:`SELECTION_COLOR` -- see :func:`resolved_pens`.

    Kind- and badge-colored pens (port fill, state glyph) stay built at
    paint time -- their color is per-item dynamic data, not a stylesheet
    constant -- but are themselves cheap ``QColor``/text draws, not the
    per-frame ``QPen`` allocation this cache targets.
    """

    card_border: QPen
    group_border: QPen
    ghost_border: QPen
    selection_border: QPen
    feedback_error: QPen
    control_border: QPen
    control_glyph: QPen
    chevron: QPen
    box_border: QPen
    #: A selected component row's border (SCHEMA § Node representation).
    component_selected: QPen
    payload_border: QPen
    port_outline: QPen
    port_highlight: QPen
    #: The cache-override radio's ring, hollow/``auto``.
    cache_ring: QPen
    #: The radio's ring, filled/``always``.
    cache_ring_active: QPen
    #: The radio's ring on a pinned node (muted-filled, inert).
    cache_ring_pinned: QPen
    #: A sticky note's border (SCHEMA, "Notes").
    sticky_border: QPen
    #: A hosted note's corner icon border (SCHEMA, "Notes").
    sticky_icon_border: QPen


@dataclass(frozen=True)
class CardFonts:
    """The card items' fonts, resolved once -- see :func:`resolved_fonts`."""

    title: QFont
    port_label: QFont
    component_label: QFont
    caption: QFont
    payload_caption: QFont
    badge: QFont
    #: A sticky note's title band / body text (SCHEMA, "Notes").
    sticky_title: QFont
    sticky_body: QFont
    #: A hosted note's corner icon glyph (SCHEMA, "Notes").
    sticky_icon: QFont


def _build_pens() -> CardPens:
    return CardPens(
        card_border=QPen(
            QColor(CANVAS_COLORS["card_border"]), float(METRICS["card_border_width"])
        ),
        group_border=QPen(
            QColor(CANVAS_COLORS["group_border"]),
            float(METRICS["group_border_width"]),
        ),
        ghost_border=QPen(
            QColor(CANVAS_COLORS["ghost_border"]),
            float(METRICS["ghost_border_width"]),
        ),
        selection_border=QPen(
            QColor(SELECTION_COLOR), float(METRICS["selection_border_width"])
        ),
        feedback_error=QPen(
            QColor(str(FEEDBACK["error"])), float(METRICS["feedback_border_width"])
        ),
        control_border=QPen(
            QColor(CANVAS_COLORS["control_border"]),
            float(METRICS["control_border_width"]),
        ),
        control_glyph=QPen(
            QColor(CANVAS_COLORS["control_glyph"]),
            float(METRICS["control_glyph_width"]),
        ),
        chevron=QPen(QColor(CANVAS_COLORS["chevron"]), float(METRICS["chevron_width"])),
        box_border=QPen(
            QColor(CANVAS_COLORS["component_border"]),
            float(METRICS["box_border_width"]),
        ),
        component_selected=QPen(
            QColor(CANVAS_COLORS["component_selected_border"]),
            float(METRICS["box_border_width"]),
        ),
        payload_border=QPen(
            QColor(CANVAS_COLORS["payload_border"]),
            float(METRICS["box_border_width"]),
        ),
        port_outline=QPen(
            QColor(CANVAS_COLORS["port_outline"]),
            float(METRICS["port_outline_width"]),
        ),
        port_highlight=QPen(
            QColor(SELECTION_COLOR), float(METRICS["port_highlight_width"])
        ),
        cache_ring=QPen(
            QColor(CANVAS_COLORS["cache_ring"]),
            float(METRICS["cache_toggle_ring_width"]),
        ),
        cache_ring_active=QPen(
            QColor(CANVAS_COLORS["cache_ring_active"]),
            float(METRICS["cache_toggle_ring_width"]),
        ),
        cache_ring_pinned=QPen(
            QColor(CANVAS_COLORS["cache_ring_pinned"]),
            float(METRICS["cache_toggle_ring_width"]),
        ),
        sticky_border=QPen(
            QColor(CANVAS_COLORS["sticky_border"]),
            float(METRICS["sticky_border_width"]),
        ),
        sticky_icon_border=QPen(
            QColor(CANVAS_COLORS["sticky_icon_border"]),
            float(METRICS["sticky_icon_border_width"]),
        ),
    )


def _build_fonts() -> CardFonts:
    return CardFonts(
        title=canvas_font("title"),
        port_label=canvas_font("port_label"),
        component_label=canvas_font("component_label"),
        caption=canvas_font("caption"),
        payload_caption=canvas_font("payload_caption"),
        badge=badge_font(),
        sticky_title=canvas_font("sticky_title"),
        sticky_body=canvas_font("sticky_body"),
        sticky_icon=canvas_font("sticky_icon"),
    )


class _ResolvedCache:
    """Mutable holder for the :func:`resolved_pens` / :func:`resolved_fonts`
    caches (a plain module-level ``None`` would need ``global`` to
    invalidate from :func:`load_stylesheet`, which ruff's PLW0603
    flags; mutating this instance's attributes needs no ``global``).
    ``None`` forces a rebuild on next access -- the initial, pre-load
    state, and the state :func:`load_stylesheet` restores."""

    pens: CardPens | None = None
    fonts: CardFonts | None = None


_resolved = _ResolvedCache()


def resolved_pens() -> CardPens:
    """The cached :class:`CardPens`, (re)built on first use or after the
    most recent :func:`load_stylesheet` call.

    Card paint methods used to allocate a fresh ``QPen`` per pen
    per repaint (border, control, chevron, box/payload border, port
    outline/highlight) -- these are now resolved once and reused across
    every paint until the stylesheet changes.
    """
    if _resolved.pens is None:
        _resolved.pens = _build_pens()
    return _resolved.pens


def resolved_fonts() -> CardFonts:
    """The cached :class:`CardFonts`, mirroring :func:`resolved_pens`."""
    if _resolved.fonts is None:
        _resolved.fonts = _build_fonts()
    return _resolved.fonts


#: Z-value construction defaults / band bounds (SCHEMA, "Groups" --
#: Stacking order): once a :class:`~.canvas.scene.GraphScene` exists,
#: every group box/card, node card, and edge's *live* z-value is owned
#: by its own :meth:`~.canvas.scene.GraphScene.apply_stacking`, banded
#: between ``Z_NODE`` and ``Z_NOTE`` -- these constants are only the
#: values a bare item is constructed with (before it joins a scene) and
#: the fixed floor/ceiling of that live band.  Ports are node children,
#: so their own child-relative ``Z_PORT`` never competes with any of
#: this.  Not style -- never stylesheet-overridable.
Z_GROUP: float = -2.0
Z_EDGE: float = -1.0
Z_NODE: float = 0.0
#: A *free* note (SCHEMA, "Notes") always sits here, a readable overlay
#: above ordinary node cards but below the drag-to-connect ghost; a
#: *hosted* note (its corner icon and post-it) instead rides just above
#: its own host entry's live z (:meth:`~.canvas.scene.GraphScene.
#: _apply_note_z`), which may be below or above another, unrelated
#: node/group entirely.
Z_NOTE: float = 1.0
Z_PORT: float = 2.0
Z_GHOST: float = 3.0


# ---------------------------------------------------------------------------
# Application chrome (Qt palette / QSS)
# ---------------------------------------------------------------------------

#: The Qt chrome palette (window frame, menus, dialogs, docks -- every
#: widget outside the canvas/viewport, which draw from ``CANVAS_COLORS``
#: / ``APP`` instead).  Consumed by :func:`build_palette` and
#: :func:`chrome_qss`; also the source of ``qta_icon``'s icon tint.
CHROME: dict[str, str] = {
    "window": "#1e2226",
    "surface": "#24292e",
    "surface_raised": "#2c3238",
    "surface_hover": "#363d44",
    "text": "#f2f0ea",
    "text_secondary": "#bcc2c7",
    "text_muted": "#929aa2",
    "text_disabled": "#6e767e",
    "text_inverse": "#0b0c0d",
    "border": "#4a525a",
    "border_subtle": "#363d44",
    #: A light-on-steel highlight (not the olive selection accent) so
    #: the ``icon`` color's qta icons on selected menu/list rows stay
    #: legible.
    "highlight": "#3d4f5f",
    "highlight_text": "#f2f0ea",
    "focus": "#c2975a",
    #: A toggled-on ``QToggleSwitch`` track color: a
    #: muted Shibui green, distinct from ``highlight`` so an "on" switch
    #: actually reads as on (the programmatic ``QToggleSwitch.onColor``
    #: is overridden by this QSS ``qproperty-`` at polish time, so this
    #: token is the only lever).
    "switch_on": "#5f9b6e",
    "link": "#82a9bb",
    "tooltip": "#2c3238",
    "tooltip_text": "#f2f0ea",
    "icon": "#bcc2c7",
}


def build_palette() -> QPalette:
    """The application :class:`QPalette` built from :data:`CHROME`.

    Active and Inactive groups share the same roles; the Disabled
    group substitutes ``text_disabled`` for WindowText / Text /
    ButtonText so disabled controls read distinctly.  Constructible
    without a ``QApplication`` (``QPalette`` is ``QtGui``).
    """
    palette = QPalette()
    roles = {
        QPalette.ColorRole.Window: CHROME["window"],
        QPalette.ColorRole.WindowText: CHROME["text"],
        QPalette.ColorRole.Base: CHROME["surface"],
        QPalette.ColorRole.AlternateBase: CHROME["surface_raised"],
        QPalette.ColorRole.ToolTipBase: CHROME["tooltip"],
        QPalette.ColorRole.ToolTipText: CHROME["tooltip_text"],
        QPalette.ColorRole.Text: CHROME["text"],
        QPalette.ColorRole.Button: CHROME["surface_raised"],
        QPalette.ColorRole.ButtonText: CHROME["text"],
        QPalette.ColorRole.BrightText: CHROME["text_inverse"],
        QPalette.ColorRole.Link: CHROME["link"],
        QPalette.ColorRole.Highlight: CHROME["highlight"],
        QPalette.ColorRole.HighlightedText: CHROME["highlight_text"],
        QPalette.ColorRole.PlaceholderText: CHROME["text_muted"],
    }
    for role, color in roles.items():
        palette.setColor(QPalette.ColorGroup.Active, role, QColor(color))
        palette.setColor(QPalette.ColorGroup.Inactive, role, QColor(color))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        palette.setColor(
            QPalette.ColorGroup.Disabled, role, QColor(CHROME["text_disabled"])
        )
    return palette


#: The shipped QSS asset's filename, under this package
#: (``importlib.resources.files("_pva.views")``) -- see
#: :func:`_read_chrome_template`.
CHROME_QSS_NAME = "chrome.qss"

#: A ``@token`` reference in a QSS template.  ``[a-z_]+`` is already
#: maximal-greedy, so a name sharing a prefix with another (``text`` /
#: ``text_secondary``) is captured whole -- the trailing ``\b`` is
#: belt-and-suspenders, not load-bearing.  Token *values* carry their
#: own units (``"4px"``, not ``"4"``), which is what keeps this pattern
#: from ever needing to swallow a trailing ``px`` itself.
_TOKEN_RE = re.compile(r"@([a-z_]+)\b")

#: The metric keys :func:`chrome_tokens` renders as ``"{int(v)}px"``
#: tokens.  Deliberately only the subset :data:`_FALLBACK_QSS` and
#: ``chrome.qss`` actually reference -- every other metric stays a
#: canvas-item constant, not a chrome one.
_METRIC_QSS_TOKENS: tuple[str, ...] = (
    "chrome_padding",
    "chrome_padding_wide",
    "chrome_radius",
    "menu_radius",
    "chrome_border_px",
    "field_min_h",
    "combo_row_h",
    "field_pad_v",
    "field_pad_h",
    "button_pad_h",
    "pane_header_pad",
    "menu_item_pad_v",
    "menu_item_pad_h",
    "indicator_size",
    "scrollbar_size",
    "spin_arrow_w",
    "spin_arrow_h",
    "keycap_radius",
    "keycap_pad_h",
    "keycap_pad_v",
    "keycap_shadow_px",
    "badge_radius",
    "badge_pad_h",
    "badge_pad_v",
    "unread_badge_diameter",
    "macro_card_pad",
    "param_card_pad",
)

#: The pre-chrome.qss stylesheet (11 rules), kept as a token template
#: and rendered only when the shipped asset cannot be -- deliberately
#: restricted to :data:`CHROME` keys plus the four original
#: ``chrome_*`` metrics, so :func:`chrome_tokens` (which always carries
#: every one of those) can never fail to render it.
_FALLBACK_QSS = """\
QToolTip {
    background-color: @tooltip;
    color: @tooltip_text;
    border: @chrome_border_px solid @border;
}
QDockWidget::title {
    background-color: @surface_raised;
    color: @text;
    padding: @chrome_padding;
}
[role="pane_header"] {
    background-color: @surface_raised;
    color: @text;
}
QMainWindow > QTabBar::tab {
    padding: @pane_header_pad;
}
QTabBar::tab {
    background-color: @surface;
    color: @text_secondary;
    border: @chrome_border_px solid @border_subtle;
    padding: @chrome_padding @chrome_padding_wide;
}
QTabBar::tab:selected {
    background-color: @surface_raised;
    color: @text;
}
QMenu {
    background-color: @surface_raised;
    color: @text;
    border: @chrome_border_px solid @border;
}
QMenu::item:selected, QMenuBar::item:selected {
    background-color: @highlight;
    color: @highlight_text;
}
QSplitter::handle { background-color: @border; }
QScrollBar { background-color: @surface; }
QScrollBar::handle {
    background-color: @border;
    border-radius: @chrome_radius;
}
QScrollBar::handle:hover { background-color: @surface_hover; }
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus,
QComboBox:focus, QPlainTextEdit:focus {
    border: @chrome_border_px solid @focus;
}
"""


#: The chrome arrow assets' filenames, under ``cache_dir() / "chrome"``
#: (:func:`write_chrome_assets`).
_SPIN_UP_SVG = "spin_up.svg"
_SPIN_DOWN_SVG = "spin_down.svg"


def _arrow_svg(width: int, height: int, *, points: str, color: str) -> str:
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}">'
        f'<polygon points="{points}" fill="{color}"/></svg>'
    )


def write_chrome_assets() -> dict[str, str]:
    """Write the chrome-tinted spin/combo arrow glyphs as SVG files
    under ``cache_dir() / "chrome"`` and return their ``chrome.qss``
    ``url(...)`` tokens.

    Once ``chrome.qss`` styles a sub-control at all (``::up-button``/
    ``::down-button``/``::drop-down``), Qt's stylesheet style stops
    drawing its own base-style arrow glyph there entirely -- only an
    explicit ``::up-arrow``/``::down-arrow`` ``image:`` rule draws
    anything, so these small triangle SVGs are rendered fresh, tinted
    ``CHROME["icon"]`` and sized from ``METRICS["spin_arrow_w"/
    "spin_arrow_h"]``, every time :func:`chrome_tokens` runs -- a live
    Style-page edit re-runs :func:`apply_chrome`, which must retint
    them.  Not shipped static assets: color and size must follow the
    live tables, not a file checked into the package.

    Never raises: an unwritable ``cache_dir()`` (e.g. it resolves to an
    existing plain file) warns (:class:`UserWarning`) and both tokens
    render ``"none"`` -- the arrow rules then paint no image, the same
    degrade philosophy as :func:`chrome_qss`.
    """
    width = int(METRICS["spin_arrow_w"])
    height = int(METRICS["spin_arrow_h"])
    color = CHROME["icon"]
    try:
        chrome_dir = ensure_dir(cache_dir() / "chrome")
        up_path = chrome_dir / _SPIN_UP_SVG
        down_path = chrome_dir / _SPIN_DOWN_SVG
        up_path.write_text(
            _arrow_svg(
                width,
                height,
                points=f"0,{height} {width},{height} {width / 2},0",
                color=color,
            ),
            encoding="utf-8",
        )
        down_path.write_text(
            _arrow_svg(
                width,
                height,
                points=f"0,0 {width},0 {width / 2},{height}",
                color=color,
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        warnings.warn(
            f"chrome arrow assets unwritable ({exc}); arrows render as image: none",
            stacklevel=2,
        )
        return {"arrow_up": "none", "arrow_down": "none"}
    return {
        "arrow_up": f'url("{up_path.as_posix()}")',
        "arrow_down": f'url("{down_path.as_posix()}")',
    }


def chrome_tokens() -> dict[str, str]:
    """The live ``@token`` -> value mapping :func:`chrome_qss` renders
    ``chrome.qss`` (or :data:`_FALLBACK_QSS`) against.

    Every :data:`CHROME` key is a color token verbatim; ``severity_info``
    / ``severity_warning`` / ``severity_error`` come from :data:`SEVERITY_COLORS`,
    ``derived_text`` from :data:`CANVAS_COLORS`, and ``error_label_size``
    / ``keycap_size`` from :data:`FONTS` (as ``px``).  Metric tokens
    (:data:`_METRIC_QSS_TOKENS`) render as ``f"{int(v)}px"`` strings --
    a QSS declaration like ``padding: @chrome_padding;`` needs no unit
    suffix of its own.  ``field_content_h`` is derived, not stored:
    QSS ``min-height`` is the content box, so a field's *outer* height
    (``field_min_h``) must have its padding and border subtracted
    (clamped at 0 -- a user override of ``field_min_h`` below
    ``2*field_pad_v + 2*chrome_border_px`` collapses the content box,
    documented rather than guarded).  ``unread_badge_radius`` is derived
    too: half of ``unread_badge_diameter``, so the Terminal's unread
    badges stay circular whatever diameter the stylesheet picks.  ``menu_button_pad_r`` is derived
    too: a dropdown tool button's right padding, ``button_pad_h +
    spin_arrow_w + chrome_padding``, so its chevron sits past the label
    with the ordinary edge inset.  ``arrow_up``/``arrow_down`` come
    from :func:`write_chrome_assets` -- a side effect (writes two SVG
    files under ``cache_dir()``) this call always triggers.

    Reflects whatever :func:`load_stylesheet` has applied -- called
    fresh by :func:`chrome_qss` every time, never cached (chrome is
    rendered once at startup).
    """
    tokens: dict[str, str] = dict(CHROME)
    tokens["severity_info"] = SEVERITY_COLORS["info"]
    tokens["severity_warning"] = SEVERITY_COLORS["warning"]
    tokens["severity_error"] = SEVERITY_COLORS["error"]
    tokens["derived_text"] = CANVAS_COLORS["derived_text"]
    scale = font_scale()
    tokens["error_label_size"] = (
        f"{int(round(float(FONTS['error_label_size']) * scale))}px"  # type: ignore[arg-type]
    )
    tokens["keycap_size"] = (
        f"{int(round(float(FONTS['keycap_size']) * scale))}px"  # type: ignore[arg-type]
    )
    for key in _METRIC_QSS_TOKENS:
        tokens[key] = f"{int(METRICS[key])}px"
    tokens["unread_badge_radius"] = f"{int(METRICS['unread_badge_diameter']) // 2}px"
    field_content_h = max(
        0,
        int(METRICS["field_min_h"])
        - 2 * int(METRICS["field_pad_v"])
        - 2 * int(METRICS["chrome_border_px"]),
    )
    tokens["field_content_h"] = f"{field_content_h}px"
    menu_button_pad_r = (
        int(METRICS["button_pad_h"])
        + int(METRICS["spin_arrow_w"])
        + int(METRICS["chrome_padding"])
    )
    tokens["menu_button_pad_r"] = f"{menu_button_pad_r}px"
    tokens.update(write_chrome_assets())
    return tokens


def render_qss(template: str, tokens: Mapping[str, str]) -> str:
    """Substitute every ``@token`` in ``template`` from ``tokens``.

    Pure and strict: every ``@token`` reference must resolve, or this
    raises ``ValueError`` naming every unresolved one (not just the
    first) -- callers that need to degrade instead
    (:func:`chrome_qss`) catch it themselves.
    """
    unresolved: list[str] = []

    def _substitute(match: re.Match[str]) -> str:
        name = match.group(1)
        try:
            return tokens[name]
        except KeyError:
            unresolved.append(name)
            return match.group(0)

    rendered = _TOKEN_RE.sub(_substitute, template)
    if unresolved:
        names = ", ".join(sorted(set(unresolved)))
        raise ValueError(f"unresolved chrome.qss token(s): {names}")
    return rendered


def _read_chrome_template() -> str:
    """Read the shipped ``chrome.qss`` asset's text -- a seam
    :func:`chrome_qss` and its tests can bypass/monkeypatch without
    touching package resources."""
    return (importlib.resources.files("_pva.views") / CHROME_QSS_NAME).read_text(
        encoding="utf-8"
    )


def chrome_qss() -> str:
    """The chrome QSS a :class:`QPalette` alone cannot reach: form
    field padding/focus rings, button/menu/tab/scrollbar states, role-
    tagged labels and glyph buttons, and the Quick Add popup's border
    -- the shipped ``chrome.qss`` asset, rendered against
    :func:`chrome_tokens`.

    Never raises: a missing/unreadable asset, or one referencing a
    token :func:`chrome_tokens` does not carry, warns
    (:class:`UserWarning`) and falls back to :data:`_FALLBACK_QSS`
    instead -- today's original 11 rules, restricted to tokens that
    can never go missing, so this path itself cannot fail.
    """
    tokens = chrome_tokens()
    try:
        template = _read_chrome_template()
    except OSError as exc:
        warnings.warn(
            f"chrome.qss asset unreadable ({exc}); using the fallback stylesheet",
            stacklevel=2,
        )
        return render_qss(_FALLBACK_QSS, tokens)
    try:
        return render_qss(template, tokens)
    except ValueError as exc:
        warnings.warn(
            f"chrome.qss asset: {exc}; using the fallback stylesheet",
            stacklevel=2,
        )
        return render_qss(_FALLBACK_QSS, tokens)


class _FontState:
    """Mutable holder for :func:`load_app_fonts`'s idempotent guard --
    ``None`` until the first call, then the families it registered
    (mirrors :class:`_QtaState`; a plain module-level variable would
    need ``global`` to flip, ruff PLW0603)."""

    families: tuple[str, ...] | None = None
    #: The platform default application font, captured by
    #: :func:`apply_chrome` the first time it runs (before it ever sets
    #: one) -- what a blank ``FONTS["family"]`` / ``base_size`` of 0
    #: means, and the base the UI font scale multiplies.
    platform_font: QFont | None = None


_font_state = _FontState()


def load_app_fonts() -> tuple[str, ...]:
    """Register the bundled ``*.ttf`` files under ``_pva/views/fonts``
    with :class:`QFontDatabase`, once.

    Idempotent: a second (or later) call returns the same result
    without re-registering.  Guards against an unlistable fonts
    directory (``OSError``, logged and skipped) and a font Qt refuses
    to register (``addApplicationFont`` returns ``-1`` rather than
    raising; also logged and skipped) -- degrades gracefully like
    :func:`qta_icon`.  Pyvista-free (:class:`QFontDatabase` /
    :class:`QFont` are QtGui).

    Returns
    -------
    tuple of str
        Every family name Qt registered, in file-iteration order
        (today: two ``"Roboto Condensed"`` entries -- the roman and
        italic variable TTFs both name that one family).
    """
    if _font_state.families is not None:
        return _font_state.families
    families: list[str] = []
    try:
        fonts_dir = importlib.resources.files("_pva.views") / "fonts"
        paths = sorted(
            p for p in fonts_dir.iterdir() if p.name.lower().endswith(".ttf")
        )
    except OSError as exc:
        _log.warning("cannot list the bundled fonts directory: %s", exc)
        paths = []
    for path in paths:
        font_id = QFontDatabase.addApplicationFont(str(path))
        if font_id == -1:
            _log.warning("failed to register bundled font %s", path)
            continue
        families.extend(QFontDatabase.applicationFontFamilies(font_id))
    _font_state.families = tuple(families)
    return _font_state.families


def apply_chrome(app: QApplication) -> None:
    """Apply the Shibui dark chrome to ``app``, app-wide.

    Sets the ``Fusion`` style (needed so macOS honors a custom
    palette), the :func:`build_palette` palette, and the
    :func:`chrome_qss` stylesheet, then registers the bundled fonts
    (:func:`load_app_fonts`) and -- when ``FONTS["family"]`` names a
    family Qt actually registered -- sets it (and ``FONTS
    ["base_size"]``, when positive) as the application font, so every
    default-constructed :class:`QFont` (canvas items, panes, splash)
    picks it up; a blank ``family`` leaves the platform default, and an
    unavailable, non-blank ``family`` warns once and leaves the
    platform font untouched.  The application font's point size is
    then multiplied by the UI font scale (``FONTS["scale"]``,
    :func:`font_scale`): the platform default (captured on the first
    call, ``_FontState.platform_font``) or ``base_size`` times the
    scale, re-applied in place on every later call (``views/
    style_refresh.py``), so a View ▸ Font Size step reaches every
    widget without a restart.  The terminal pane always builds its own
    font from ``FONTS["terminal_family"]``, independent of this.  Call
    once at startup, right after :func:`load_stylesheet` and before any
    widget is built, so every widget -- including popups such as the
    Quick Add palette -- picks it up.  Also installs
    :class:`~_pva.views.menu_corners.MenuCorners`, the filter that
    keeps a menu popup clear outside the stylesheet's rounded corners.
    """
    app.setStyle("Fusion")
    app.setPalette(build_palette())
    app.setStyleSheet(chrome_qss())
    MenuCorners.install(app)
    load_app_fonts()
    if _font_state.platform_font is None:
        _font_state.platform_font = QFont(app.font())
    family = str(FONTS["family"]).strip()
    base_size = float(FONTS["base_size"])  # type: ignore[arg-type]
    scale = font_scale()
    if family and family not in QFontDatabase.families():
        warnings.warn(
            f"font family {family!r} (FONTS['family']) is not available; "
            "leaving the platform default font",
            stacklevel=2,
        )
        family = ""
    if not family and base_size <= 0 and scale == 1.0:
        # Nothing to apply -- but a previous scaled apply must not linger.
        if app.font() != _font_state.platform_font:
            app.setFont(_font_state.platform_font)
        return
    font = QFont(family) if family else QFont(_font_state.platform_font)
    unscaled = base_size if base_size > 0 else float(font.pointSizeF())
    if base_size > 0 or (scale != 1.0 and unscaled > 0):
        font.setPointSizeF(unscaled * scale)
    app.setFont(font)


def apply_form_spacing(form: QFormLayout) -> None:
    """Apply the shared row/label spacing (``METRICS["form_row_spacing"]``
    / ``["form_label_spacing"]``) to a :class:`QFormLayout` -- every
    declared/Advanced/metrics/settings form uses this instead of the
    platform default spacing."""
    form.setVerticalSpacing(int(METRICS["form_row_spacing"]))
    form.setHorizontalSpacing(int(METRICS["form_label_spacing"]))


def pack_row(row: QHBoxLayout, *, stretch: bool = True) -> None:
    """Pack a multi-field form sub-row's items to the left.

    Applies the shared label/field spacing (``METRICS
    ["form_label_spacing"]``) between the row's items, then (when
    ``stretch``) appends a trailing stretch -- without it,
    ``QFormLayout`` spreads a field column's spare width *between* a
    sub-row's own items (the gap between the Canvas tab's X field and
    its Y label, e.g.); with it,
    spare width goes to the row's right instead.  Every multi-field
    sub-row in the Canvas and Camera tabs uses this.  Pass
    ``stretch=False`` for rows whose fields share the line equally (the
    Camera tab's Position / Focus / LOS vectors): the spacing is still
    applied, but no spare-width stretch is added.
    """
    row.setSpacing(int(METRICS["form_label_spacing"]))
    if stretch:
        row.addStretch(1)


def apply_pane_margins(layout: QLayout) -> None:
    """Apply ``METRICS["pane_margin"]`` on every side of a pane or
    dialog's root layout -- the retired ``form_margin``'s replacement,
    shared by every pane/dialog root (editor containers keep their own
    ``(0, 0, 0, 0)``)."""
    margin = int(METRICS["pane_margin"])
    layout.setContentsMargins(margin, margin, margin, margin)


def compact_field_width(fm: QFontMetrics) -> int:
    """A compact spin box's minimum width, in px: ``METRICS
    ["field_chars"]`` digits at ``fm``'s ``"0"`` advance, plus the
    up/down indicator and the field's own horizontal padding/border --
    the fixed formula :class:`~.spinboxes._OptionalSpinMixin` overrides
    ``sizeHint()``/``minimumSizeHint()`` with, replacing Qt's default
    (which sizes an unbounded spin box from ``textFromValue`` at its
    min/max, 198px for a 6-decimal ``±1e12`` range).  Rounded up so a
    fractional advance never truncates below the reserved character
    count.
    """
    return math.ceil(
        fm.horizontalAdvance("0") * float(METRICS["field_chars"])
        + float(METRICS["indicator_size"])
        + 2 * float(METRICS["field_pad_h"])
        + 2 * float(METRICS["chrome_border_px"])
    )


def card_list_min_height(fm: QFontMetrics, rows: int | None = None) -> int:
    """A growing card list's (``DriverCardList`` / ``MacroCardList``)
    minimum height, in px: enough for ``rows`` cards (default
    ``METRICS["card_list_min_rows"]``) stacked at their own natural
    size, so at least that many entries are visible before the list
    needs to scroll.

    One card's height is two text lines (``2 * fm.height()``, a title
    row plus a mode-summary row) plus its own outer padding on both
    edges (``2 * METRICS["macro_card_pad"]``) and the gap before the
    next card (``METRICS["macro_card_gap"]``) -- the same metrics a
    :class:`~.macro_ui.MacroCard` / driver card lays itself out with.
    """
    n = float(METRICS["card_list_min_rows"]) if rows is None else float(rows)
    card_height = (
        2 * fm.height()
        + 2 * float(METRICS["macro_card_pad"])
        + float(METRICS["macro_card_gap"])
    )
    return math.ceil(n * card_height)


def list_min_height(fm: QFontMetrics) -> int:
    """A growing plain-row list's (the STRLIST editor's ``QListWidget``)
    minimum height, in px: ``METRICS["card_list_min_rows"]`` rows at
    ``METRICS["combo_row_h"]`` each -- the same minimum-rows rule
    :func:`card_list_min_height` applies to the card lists, sized from
    the combo/list row height instead of a card's two-line layout.
    ``fm`` is accepted for call-site symmetry with
    :func:`card_list_min_height`; the row height itself is a fixed
    chrome metric, not font-derived.
    """
    del fm
    return math.ceil(
        float(METRICS["card_list_min_rows"]) * float(METRICS["combo_row_h"])
    )


def list_fit_height(list_widget: QListWidget, rows: int) -> int:
    """The height, in px, for ``list_widget`` to show exactly ``rows``
    rows without scrolling: ``rows`` times its per-row height plus its
    own frame width on both edges.  The per-row height is the widget's
    own ``sizeHintForRow(0)`` when it has items, falling back to its
    font's line height when empty (``sizeHintForRow`` returns -1 for an
    empty list)."""
    row_h = max(list_widget.sizeHintForRow(0), list_widget.fontMetrics().height())
    return rows * row_h + 2 * list_widget.frameWidth()


def compact_combo(combo: QComboBox) -> None:
    """Cap an editor combo's closed-field width to ``METRICS
    ["combo_chars"]`` characters instead of its longest entry (the
    colormap picker's longest name, e.g.) -- the popup list still
    shows every entry's full name; only the closed field's minimum
    shrinks, then grows with the form (``AllNonFixedFieldsGrow``, the
    ``QComboBox`` default)."""
    combo.setSizeAdjustPolicy(
        combo.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    combo.setMinimumContentsLength(int(METRICS["combo_chars"]))


# ---------------------------------------------------------------------------
# TOML stylesheet
# ---------------------------------------------------------------------------


def stylesheet_path() -> Path:
    """The user stylesheet's default location, beside ``settings.yaml``
    (base/paths.py's ``config_dir()``) -- resolved fresh on every call,
    like every other PVA-home path."""
    return config_dir() / "style.toml"


#: TOML section name -> the module table it overrides.  Values are
#: mutated in place (never reassigned), which is what lets a by-value
#: ``from ..style import METRICS`` (etc.) import still track overrides.
_SCHEMA: dict[str, dict[str, object]] = {
    "family_colors": FAMILY_COLORS,
    "currency_colors": CURRENCY_COLORS,
    "badge_palette": BADGE_PALETTE,
    "badge_glyphs": BADGE_GLYPHS,
    "icon_glyphs": ICON_GLYPHS,
    "severity_colors": SEVERITY_COLORS,
    "metrics": METRICS,
    "fonts": FONTS,
    "canvas_colors": CANVAS_COLORS,
    "edges": EDGE_STYLES,
    "feedback": FEEDBACK,
    "app": APP,
    "chrome": CHROME,
}

#: ``[colors]`` scalar key -> the module-level constant it overrides
#: (the one section that targets globals instead of a table).
_SCALAR_SCHEMA: dict[str, str] = {
    "selection": "SELECTION_COLOR",
    "fallback": "FALLBACK_COLOR",
    "title_default": "DEFAULT_TITLE_COLOR",
}

#: Frozen copies of the shipped defaults.  Validation rules key off
#: these, never the live (possibly already-overridden) values, so a
#: repeated load in one process cannot flip a key's rule (e.g. a
#: ``terminal_family`` set to an SVG color name must not start
#: demanding colors on the next load).
_DEFAULTS: dict[str, dict[str, object]] = {
    section: dict(table) for section, table in _SCHEMA.items()
}
_SCALAR_DEFAULTS: dict[str, object] = {
    key: globals()[name] for key, name in _SCALAR_SCHEMA.items()
}

#: Section -> the comment line written above it in the generated
#: template (see :func:`write_default_stylesheet`).
_SECTION_COMMENTS: dict[str, str] = {
    "family_colors": "# Node title-band color per family.",
    "currency_colors": "# Port-dot color per payload currency.",
    "badge_palette": "# Node state-badge glyph colors.",
    "badge_glyphs": (
        "# Node state-badge glyphs (text-presentation characters; avoid emoji)."
    ),
    "icon_glyphs": (
        "# Toolbar glyphs not tied to a badge state (the range editor's "
        "lock and reset-to-auto button)."
    ),
    "severity_colors": "# Terminal-pane text colors.",
    "metrics": (
        "# Canvas item geometry (sizes, radii, pen widths, opacities) "
        "plus the chrome.qss form-field / menu / scrollbar padding "
        "tokens and the QFormLayout spacing / pane-margin metrics."
    ),
    "fonts": (
        "# Canvas fonts, plus the app-wide family/base_size "
        "(a size of 0 keeps the platform default)."
    ),
    "canvas_colors": (
        "# Canvas item colors not covered by the tables above "
        "(edge_ghost_bad is not listed -- it reuses [feedback].error)."
    ),
    "edges": "# Data / component edge pens and the drag-to-connect ghost.",
    "feedback": "# Evaluation-feedback animation.",
    "app": "# Application window / splitter / palette layout.",
    "chrome": (
        "# Qt chrome palette + chrome.qss token colors (window frame, "
        "menus, dialogs, docks) -- Fusion style applied app-wide via "
        "apply_chrome()."
    ),
}


def _kind_name(default: object) -> str:
    """The human-readable type name used in a validation warning."""
    if isinstance(default, bool):
        return "a bool"
    if isinstance(default, (int, float)):
        return "a number"
    if isinstance(default, str) and QColor(default).isValid():
        return "a color"
    return "a string"


def _valid_value(default: object, value: object) -> bool:
    """Is ``value`` an acceptable override for a key whose shipped
    default is ``default``?

    The rule is derived from ``default``'s own type: a bool default
    requires a bool value (checked first -- ``bool`` is an ``int``
    subclass, so numbers must not accidentally admit it); a number
    default (int or float) accepts either, never a bool; a string
    default that itself parses as a QColor requires another valid
    color string; any other string default (e.g. ``terminal_family``)
    accepts any string.
    """
    if isinstance(default, bool):
        return isinstance(value, bool)
    if isinstance(default, (int, float)):
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if isinstance(default, str):
        if QColor(default).isValid():
            return isinstance(value, str) and QColor(value).isValid()
        return isinstance(value, str)
    return False


def load_stylesheet(path: PathLike | None = None) -> int:
    """Apply the TOML stylesheet's overrides to this module.

    Recognized content (all optional): every table in :data:`_SCHEMA`
    (``[family_colors]``, ``[currency_colors]``, ``[badge_palette]``,
    ``[badge_glyphs]``, ``[icon_glyphs]``, ``[severity_colors]``,
    ``[metrics]``, ``[fonts]``, ``[canvas_colors]``, ``[edges]``,
    ``[feedback]``, ``[app]``, ``[chrome]``) with keys matching the
    shipped tables, plus ``[colors]`` with ``selection`` / ``fallback``
    / ``title_default``.  Unknown tables or keys and wrong-typed values
    (see :func:`_valid_value`) warn and are skipped; a missing or
    unparseable file applies nothing.  Never raises -- a broken
    stylesheet must not take the app down.

    Invalidates the :func:`resolved_pens` / :func:`resolved_fonts`
    caches, so the next paint picks up any pen/font-affecting override.

    Parameters
    ----------
    path : path-like, optional
        The stylesheet to read; default :func:`stylesheet_path`.

    Returns
    -------
    int
        The number of overrides applied.
    """
    _resolved.pens = None
    _resolved.fonts = None
    target = Path(path).expanduser() if path is not None else stylesheet_path()
    if not target.is_file():
        return 0
    try:
        doc = tomllib.loads(target.read_text(encoding="utf-8"))
    except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError) as exc:
        warnings.warn(
            f"stylesheet {target}: not readable as TOML ({exc}); ignored",
            stacklevel=2,
        )
        return 0
    applied = 0
    for section, entries in doc.items():
        if not isinstance(entries, dict):
            warnings.warn(
                f"stylesheet {target}: {section!r} is not a table; skipped",
                stacklevel=2,
            )
            continue
        table = _SCHEMA.get(section)
        if table is None and section != "colors":
            warnings.warn(
                f"stylesheet {target}: unknown table {section!r}; skipped",
                stacklevel=2,
            )
            continue
        for key, value in entries.items():
            known = key in _SCALAR_SCHEMA if table is None else key in table
            if not known:
                warnings.warn(
                    f"stylesheet {target}: unknown key {section}.{key!r}; skipped",
                    stacklevel=2,
                )
                continue
            default = (
                _SCALAR_DEFAULTS[key] if table is None else _DEFAULTS[section][key]
            )
            if not _valid_value(default, value):
                warnings.warn(
                    f"stylesheet {target}: {section}.{key} = {value!r} "
                    f"is not {_kind_name(default)}; skipped",
                    stacklevel=2,
                )
                continue
            if table is None:
                globals()[_SCALAR_SCHEMA[key]] = value
            else:
                table[key] = value
            applied += 1
    return applied


def _toml_scalar(value: object) -> str:
    """A TOML-literal rendering of one schema value."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, float):
        return repr(value)
    return str(value)


def write_default_stylesheet(
    path: PathLike | None = None, overwrite: bool = False
) -> Path | None:
    """Write the shipped defaults as a commented ``style.toml``.

    Seeds the user stylesheet so every overridable key is visible and
    editable; generated straight from :data:`_SCHEMA` /
    :data:`_SCALAR_SCHEMA` so the template can never drift from the
    tables.  An existing file is left untouched unless ``overwrite``;
    an unwritable location warns and returns None (best-effort, like
    the loader).

    Parameters
    ----------
    path : path-like, optional
        Destination; default :func:`stylesheet_path`.
    overwrite : bool, optional
        Replace an existing file (default False).

    Returns
    -------
    pathlib.Path or None
        The written (or already-present) file, or None on failure.
    """
    target = Path(path).expanduser() if path is not None else stylesheet_path()
    if target.exists() and not overwrite:
        return target
    lines = [
        "# PVA canvas stylesheet -- node metrics, fonts, colors, and",
        "# app layout, loaded once at startup (edit a value, then",
        "# restart -- there is no live reload of this file on its own).",
        "# Settings > Style edits are the exception: they apply live and",
        "# rewrite this file immediately (write_default_stylesheet with",
        "# overwrite=True) -- hand edits made while the app is running",
        "# survive only until the next such edit.",
        '# Numbers are ints/floats; colors are hex strings ("#rrggbb")',
        "# or SVG color names; delete or comment out any line to keep",
        "# its default.",
        "",
    ]
    for section, table in _SCHEMA.items():
        lines.append(_SECTION_COMMENTS[section])
        lines.append(f"[{section}]")
        lines.extend(f"{key} = {_toml_scalar(value)}" for key, value in table.items())
        lines.append("")
    lines.append("# selection: borders/hover; fallback: unknown kinds;")
    lines.append("# title_default: the band of unregistered node types.")
    lines.append("[colors]")
    lines.extend(f'{key} = "{globals()[attr]}"' for key, attr in _SCALAR_SCHEMA.items())
    lines.append("")
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines), encoding="utf-8")
    except OSError as exc:
        warnings.warn(
            f"stylesheet {target}: cannot write defaults ({exc})",
            stacklevel=2,
        )
        return None
    return target


# ---------------------------------------------------------------------------
# Live style editing (the Settings window's Style page, views/style_page.py)
# ---------------------------------------------------------------------------


def style_default(section: str, key: str) -> object:
    """``key``'s shipped default -- ``section == "colors"`` for the
    ``[colors]`` scalars, else a :data:`_SCHEMA` table name.  The frozen
    value every override is validated against (:func:`_valid_value`),
    never the live (possibly already-overridden) one."""
    if section == "colors":
        return _SCALAR_DEFAULTS[key]
    return _DEFAULTS[section][key]


def style_value(section: str, key: str) -> object:
    """``key``'s live value -- mirrors :func:`style_default`, reading
    the live table/global instead of the frozen default."""
    if section == "colors":
        return globals()[_SCALAR_SCHEMA[key]]
    return _SCHEMA[section][key]


def validate_style_value(section: str, key: str, value: object) -> None:
    """Check ``section.key = value`` without writing -- the checks
    :func:`set_style_value` runs before persisting, split out so the
    Style page's buffered pending model (``views/style_page.py``'s
    :class:`~_pva.views.style_page.StylePage`) can validate a staged
    edit before it is ever committed.

    Raises
    ------
    ValidationError
        Naming ``section.key`` on an unknown section/key, or a value
        that fails :func:`_valid_value` against the key's own shipped
        default.
    """
    table = None if section == "colors" else _SCHEMA.get(section)
    if section != "colors" and table is None:
        raise ValidationError(f"style: unknown section {section!r}")
    known = key in _SCALAR_SCHEMA if table is None else key in table
    if not known:
        raise ValidationError(f"style: unknown key {section}.{key}")
    default = style_default(section, key)
    if not _valid_value(default, value):
        raise ValidationError(
            f"style: {section}.{key} = {value!r} is not {_kind_name(default)}"
        )


def set_style_value(section: str, key: str, value: object) -> None:
    """Validate (:func:`validate_style_value`) and write one style
    key's live value (the Style page's per-Save write, one call per
    staged key).

    Writes the live table in place, or the ``[colors]`` global, exactly
    as :func:`load_stylesheet` does, then invalidates the
    :func:`resolved_pens` / :func:`resolved_fonts` caches so the next
    paint picks up the change.

    Raises
    ------
    ValidationError
        See :func:`validate_style_value`.
    """
    validate_style_value(section, key, value)
    table = None if section == "colors" else _SCHEMA.get(section)
    if table is None:
        globals()[_SCALAR_SCHEMA[key]] = value
    else:
        table[key] = value
    _resolved.pens = None
    _resolved.fonts = None


def save_stylesheet(path: PathLike | None = None) -> Path | None:
    """Persist the **live** style values to ``path`` (default
    :func:`stylesheet_path`).

    A thin :func:`write_default_stylesheet` alias with
    ``overwrite=True`` -- the Style page calls this once per Save
    (after writing every staged key); any comments in an existing file
    are lost (the file is generated straight from the live tables
    anyway).
    """
    return write_default_stylesheet(path, overwrite=True)


def nudge_font_scale(delta: float | None) -> float:
    """Step the UI font scale (``FONTS["scale"]``) by ``delta`` --
    ``None`` resets it to the shipped default -- snapped to the
    ``FONT_SCALE_STEP`` grid and clamped to ``FONT_SCALE_MIN``..
    ``FONT_SCALE_MAX``, written through :func:`set_style_value` and
    persisted with :func:`save_stylesheet`: View ▸ Font Size's Larger /
    Smaller / Reset (``views/view_menu.py``).  Returns the new scale;
    the caller pushes it into the live window
    (:func:`~_pva.views.style_refresh.refresh_style`)."""
    if delta is None:
        scale = float(style_default("fonts", "scale"))  # type: ignore[arg-type]
    else:
        scale = font_scale() + float(delta)
    scale = min(max(scale, FONT_SCALE_MIN), FONT_SCALE_MAX)
    scale = round(round(scale / FONT_SCALE_STEP) * FONT_SCALE_STEP, 2)
    set_style_value("fonts", "scale", scale)
    save_stylesheet()
    return scale


def style_default_diff() -> list[tuple[str, str, object]]:
    """Every ``(section, key, default)`` whose live value differs from
    the shipped default, without writing -- the non-mutating,
    live-value-only half of :func:`reset_style_defaults` (the Style
    page's own Restore Defaults diffs against the *effective*,
    pending-or-live value instead, so an already-staged edit is never
    missed -- see ``views/style_page.py``'s ``StylePage.
    restore_defaults``).

    Returns
    -------
    list of (section, key, default)
        One entry per key whose live value differs from its shipped
        default -- a key already at its default is not reported.
    """
    diff: list[tuple[str, str, object]] = []
    for section, table in _SCHEMA.items():
        for key, default in _DEFAULTS[section].items():
            if table[key] != default:
                diff.append((section, key, default))
    for key, attr in _SCALAR_SCHEMA.items():
        default = _SCALAR_DEFAULTS[key]
        if globals()[attr] != default:
            diff.append(("colors", key, default))
    return diff


def reset_style_defaults() -> list[tuple[str, str, object]]:
    """Restore every table/global to its frozen shipped default
    (mirrors ``views/settings.py``'s ``restore_defaults``).

    Returns
    -------
    list of (section, key, new)
        One entry per key whose value actually changed
        (:func:`style_default_diff`) -- each applied here through
        :func:`set_style_value`.
    """
    changed = style_default_diff()
    for section, key, default in changed:
        set_style_value(section, key, default)
    return changed


# ---------------------------------------------------------------------------
# Type icons
# ---------------------------------------------------------------------------


class _QtaState:
    """Mutable holder for whether :func:`qta_icon` has already logged a
    resolution failure -- logged once per process, not silently
    swallowed on every call.  A plain module-level bool would need
    ``global`` to flip (ruff PLW0603); an attribute on this instance
    does not."""

    warned: bool = False


_qta_state = _QtaState()


def qta_icon(icon_key: str, color: str | None = None) -> QIcon:
    """Resolve a qtawesome icon key, degrading gracefully.

    ``color`` overrides the default :data:`CHROME`'s ``icon`` tint --
    used for the node header's family-band icon (``title_icon``), which
    must stay dark against its colored band rather than the chrome's
    light-on-dark ``icon`` tone.

    Returns a null :class:`QIcon` when qtawesome is unavailable, the
    key is unknown, or no ``QApplication`` is running (qtawesome needs
    one to load its fonts).  Never raises -- but an unexpected failure
    (qtawesome raises a plain ``Exception`` for an unknown icon name) is
    logged once per process rather than hidden entirely.
    """
    if qta is None:
        return QIcon()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return qta.icon(icon_key, color=color or CHROME["icon"])
    except Exception:
        if not _qta_state.warned:
            _qta_state.warned = True
            _log.warning(
                "qtawesome icon resolution failed for %r", icon_key, exc_info=True
            )
        return QIcon()


def color_swatch_icon(hex_color: str | None, size: int) -> QIcon:
    """A solid-fill **circular** swatch icon for the COLOR editors' swatch
    button (``editors.py``'s ``_make_color_editor``, the Settings ▸ Style
    page's color rows).

    A filled disc of ``hex_color`` when given; a falsy ``hex_color`` -- a
    Parameter's ``None`` *or* COLOR's own blank ``""`` (SCHEMA, "" is
    blank for COLOR like STR/PATH) -- renders :data:`CHROME`'s
    ``surface`` fill with a diagonal ``text_muted`` line clipped to the
    disc, the "empty" indication.  Either way, a 1px :data:`CHROME`'s
    ``border`` outline around the disc; the corners outside it stay
    transparent (the swatch button itself paints no frame, so the color
    reads as a circle).  Needs a live :class:`~PySide6.QtWidgets.
    QApplication` (``QPixmap``/``QPainter`` are ``QtGui``, unlike this
    module's other, app-free factories) -- only ever called from a
    widget-construction path that already has one running.
    """
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)
    border_px = float(METRICS["chrome_border_px"])
    inset = border_px / 2.0
    disc = QRectF(inset, inset, size - border_px, size - border_px)
    painter = QPainter(pixmap)
    try:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        fill = QColor(hex_color) if hex_color else QColor(CHROME["surface"])
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(fill))
        painter.drawEllipse(disc)
        if not hex_color:
            painter.save()
            clip = QPainterPath()
            clip.addEllipse(disc)
            painter.setClipPath(clip)
            painter.setPen(QPen(QColor(CHROME["text_muted"]), border_px))
            painter.drawLine(QPointF(0.0, size), QPointF(size, 0.0))
            painter.restore()
        painter.setPen(QPen(QColor(CHROME["border"]), border_px))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(disc)
    finally:
        painter.end()
    return QIcon(pixmap)


def type_icon(type_name: str, color: str | None = None) -> QIcon:
    """The registered per-type icon for a node type name.

    Looks up ``NODE_REGISTRY[type_name].icon`` and resolves it through
    qtawesome (``color`` passed through to :func:`qta_icon`).  An
    unregistered type name, a missing icon key, or a headless
    environment all degrade to a null :class:`QIcon`.
    """
    try:
        spec = NODE_REGISTRY.get(type_name)
    except KeyError:
        return QIcon()
    return qta_icon(spec.icon, color=color)
