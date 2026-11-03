"""The 3-D viewport: a pyvisual ``Plot3d`` embedded via pyvistaqt.

The pure, Qt-free pieces of this module -- ``RenderSpec``/``CameraSpec``
application, the pyvisual ``Plot3d`` API overrides, and the plotter
theme/scalar-bar helpers -- live in :mod:`_pva.base.plot3d` and are
re-imported here (this module's own ``__all__`` and every existing
caller import unchanged); :class:`OffscreenPlot3d`/:class:`OffscreenViewport`
there are the headless twins of :class:`QtPlot3d`/:class:`PlotViewport`
this module defines.

:class:`QtPlot3d` mixes :class:`~_pva.base.plot3d.PvaPlotMixin` (the
pyvisual ``Plot3d`` API: ``add_mesh``/``add_composite`` overrides
following the pattern of the first-generation
``pva/components/plot/widgets.py``, adapted, never imported --
``Plot3d``'s own zero-argument ``super()`` binds to ``Plot3d`` itself
via PEP 3135, so they are re-implemented with identical logic and a
``super()`` that resolves through the mixins to
:class:`pyvistaqt.QtInteractor` instead) onto pyvisual's own mixins and
``QtInteractor``.

:class:`PlotViewport` executes :class:`RenderSpec`\\ s (SCHEMA, Leaves):
one scene actor per Plot node, dispatched as
``getattr(plot3d, spec.call)(r, t, p, data, **kwargs)`` where
:func:`render_call_kwargs` composes ``kwargs`` from ``args`` and
``passthrough`` plus the camera-preservation policy: only the first
actor the viewport ever shows resets the camera (a one-shot flag), so
adding or replacing actors afterward never moves the user's view (an
explicit ``reset_camera`` in ``passthrough`` still wins).
**The rtp -> xyz transformation and the float32 render-dtype conversion
happen inside those pyvisual ``add_*`` calls** -- the coordinate
convention's plotter boundary; :func:`render_call_arrays` hands over
raw, unconverted arrays.  The viewport also owns pending-actor dimming
(SCHEMA, Execution model: a recomputing Plot's actor stays visible,
optionally dimmed while pending -- :func:`dim_stale_enabled` reads the
``render.dim_stale`` setting, default off), camera application (:class:`CameraSpec`,
rtp -> Cartesian at this same boundary), screenshots for the
Exporter's screenshot kind, and the pick-mode arming API for ``uinput``
primitives (armed picks fire on pyvista's default right-click gesture
or on Cmd/Ctrl+left-click, coexisting with left-drag trackball
rotation).  Point picking hands its callback a
:class:`~_pva.base.picking.PickHits` -- one hit (index 0, the nearest)
with "Pick through" off, every actor crossed along the pick ray,
nearest first, with it on (the ``cell``/``point`` pickers only; the
hardware picker has no multi-hit API and ignores the option).  Mesh
picking hands its callback a :class:`~_pva.base.picking.MeshPick` --
the owning Plot's source dataset (the committed spec's ``data``);
with pick-through on, the nearest crossed Plot's.

Actor lifecycle: :meth:`~PlotViewport.remove_actor` is the in-pass
primitive -- ``execute_spec`` calls it to drop a node's previous actor
before drawing its replacement, and it deliberately leaves the node's
pending flag alone so that flag survives the swap.
:meth:`~PlotViewport.drop_node` (a node leaves the graph for good --
delete) and :meth:`~PlotViewport.clear_scene` (a session load replaces
the whole graph) both additionally discard the pending flag; the app
layer wires them to ``GraphModel.nodeRemoved`` and session-load graph
replacement respectively (SCHEMA, Rule 6).

:func:`suppress_char_events` -- called once by :meth:`QtPlot3d.__init__`
-- drops VTK's classic ``vtkInteractorStyle::OnChar`` handlers: those
OnChar handlers never run in this app's viewport, so their letters
disappear from the Shortcuts page and are free for macros
(``views/keymap.py``'s ``PLOTTER_BINDINGS``);
pyvista's own ``KeyPressEvent`` bindings -- including ``q`` (close) and
``Shift+C`` (cell picking) -- are unaffected and still answer to their
keys.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pyvista as pv
from pyvisual.core.mixins import (
    GeometryMixin,
    GridMeshMixin,
    ObserverMixin,
    StackMeshMixin,
)
from pyvistaqt import QtInteractor
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from ..base import html_export
from ..base.gridlines import GridLinesSpec
from ..base.picking import MeshPick, PickHits, order_by_distance
from ..base.plot3d import (
    PvaPlotMixin,
    apply_camera_spec,
    apply_plotter_theme,
    apply_scalar_bar_fonts,
    letterbox_margins,
    purge_scalar_bars,
    render_call_arrays,
    render_call_kwargs,
    rgba_to_uint8,
    scalar_bar_position,
    set_los_view_embedded,
    surface_polydata,
)
from ..base.render import CameraSpec, RenderSpec
from ..base.settings import Settings, get_settings
from ..utils.typing import PathLike
from .style import APP, METRICS

#: pyvista's name for the picked-point marker actor
#: (``pyvista.plotting.picking.PICKED_REPRESENTATION_NAMES["point"]``,
#: not re-exported at the package level).
_PICKED_POINT_ACTOR = "_picked_point"

#: The Macro Mode corner hint's fixed actor name (``PlotViewport.
#: set_mode_hint``, SCHEMA "Macros") -- ``add_text(..., name=...)``
#: replaces the actor in place on a repeat call, and ``remove_actor``
#: by this name clears it.
_MODE_HINT_ACTOR = "_mode_hint"

__all__ = [
    "render_call_arrays",
    "render_call_kwargs",
    "rgba_to_uint8",
    "surface_polydata",
    "scalar_bar_position",
    "apply_scalar_bar_fonts",
    "purge_scalar_bars",
    "letterbox_margins",
    "set_los_view_embedded",
    "suppress_char_events",
    "dim_stale_enabled",
    "ChordKeys",
    "QtPlot3d",
    "PlotViewport",
]

#: One chord's live-arming quadruple (mode, callback, pyvista pick
#: kwargs, parsed ``target`` mesh) -- mirrors ``controllers.viewport.
#: PickChord``; duplicated here rather than imported so this views
#: module never depends on the controllers layer.  ``callback``
#: receives a :class:`~_pva.base.picking.PickHits` (point) or
#: :class:`~_pva.base.picking.MeshPick` (mesh) per firing.
PickChord = tuple[
    str,
    "Callable[[PickHits], None] | Callable[[MeshPick], None] | None",
    Mapping[str, object],
    "int | None",
]


# ---------------------------------------------------------------------------
# RenderSpec -> call arguments, camera application, and plotter theme/
# scalar-bar helpers -- moved to _pva.base.plot3d (Qt-free), re-imported
# above so this module's __all__ and every existing caller import work
# unchanged.
# ---------------------------------------------------------------------------


def suppress_char_events(iren: Any) -> int:
    """Swallow every ``CharEvent`` on ``iren`` before any interactor
    style sees it -- the user's call: VTK's classic
    ``vtkInteractorStyle::OnChar`` letter set is unwanted noise in this
    app's viewport, not a feature.

    ``vtkObject::InvokeEvent`` runs an object's observers in priority
    order and stops as soon as one aborts (its command's
    ``AbortFlagOn()``); an observer registered here at priority ``1.0``
    (above the style's own default ``0``) therefore always runs first
    and aborts before the style's ``OnChar`` handler ever fires --
    including after a style swap (``enable_trackball_style``, the
    terrain style behind ``add_fixed_solar_north_observer``), since the
    new style's observer is installed at priority 0 again and this one
    stays registered on the interactor throughout. pyvista's own key
    bindings (``q`` close, ``b``, ``v``, ``Shift+C``, ``Up``/``Down``,
    ``+``/``-``) are ``KeyPressEvent`` observers, untouched by this.

    Parameters
    ----------
    iren : vtkRenderWindowInteractor
        The **raw** VTK interactor -- ``AddObserver``'s priority
        argument and ``GetCommand``/``AbortFlagOn`` are VTK's own API,
        not pyvista's ``RenderWindowInteractor`` wrapper (``QtPlot3d``
        passes ``self.iren.interactor``).

    Returns
    -------
    int
        The new observer's tag (``vtkObject.RemoveObserver``-
        compatible), mirroring ``iren.add_observer``'s own return value.
    """
    tag_box: list[int] = []

    def _abort(obj: Any, _event: str) -> None:
        obj.GetCommand(tag_box[0]).AbortFlagOn()

    tag_box.append(iren.AddObserver("CharEvent", _abort, 1.0))
    return tag_box[0]


# ---------------------------------------------------------------------------
# The Qt-embeddable Plot3d
# ---------------------------------------------------------------------------


class QtPlot3d(
    PvaPlotMixin,
    ObserverMixin,
    GeometryMixin,
    GridMeshMixin,
    StackMeshMixin,
    QtInteractor,
):
    """A Qt-embeddable plotter exposing pyvisual's ``Plot3d`` API.

    :class:`~_pva.base.plot3d.PvaPlotMixin` carries the ``add_mesh``/
    ``add_composite``/``add_surface_mesh``/``add_mesh_dataset``
    overrides and the embedded-safe ``observer_los_view`` setter -- see
    the module docstring for why they are re-implemented rather than
    borrowed.  :meth:`_adjust_scalar_bars` stays here rather than on the
    mixin: it reads ``METRICS`` from :mod:`_pva.views.style`, a
    Qt-backed module the shared, headless-safe mixin must not depend
    on.
    """

    def __init__(self, *args: Any, frame: str | None = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.init_pva_plotter(frame)
        # Drop VTK's classic OnChar keybinds (e/f/u/r/w/s/3/p/j/t/c/a
        # and Shift+ variants) -- the user's call: those
        # OnChar handlers never run in this viewport any more (see
        # :func:`suppress_char_events`); pyvista's own key bindings
        # (including q close and Shift+C cell picking) are untouched.
        # ``self.iren`` is pyvista's own wrapper
        # (``pyvista.plotting.render_window_interactor.
        # RenderWindowInteractor``); ``.interactor`` is the raw
        # ``vtkRenderWindowInteractor`` this function's ``AddObserver``
        # call needs.
        suppress_char_events(self.iren.interactor)

    def _adjust_scalar_bars(self) -> None:
        """Reposition scalar bars, center-align their annotations, and
        color their title/label text from this plotter's theme
        (``self.theme.font.color``).  Layout fractions read from
        ``METRICS["scalar_bar_x"/"scalar_bar_y0"/"scalar_bar_dy"]``;
        the per-bar position itself is :func:`scalar_bar_position`,
        a pure function so its geometry tests headless."""
        text_color = self.theme.font.color.float_rgb
        apply_scalar_bar_fonts(
            self, int(self.theme.font.title_size), int(self.theme.font.label_size)
        )
        for i, bar in enumerate(dict(self.scalar_bars).values()):
            bar.SetPosition(*scalar_bar_position(i))
            annotations = bar.GetAnnotationTextProperty()
            annotations.SetJustificationToCentered()
            annotations.SetVerticalJustificationToCentered()
            bar.GetTitleTextProperty().SetColor(*text_color)
            bar.GetLabelTextProperty().SetColor(*text_color)


# ---------------------------------------------------------------------------
# Pick-mode arming / camera events / camera-spec application
# ---------------------------------------------------------------------------


def _call_with_fallback(
    fn: Callable[..., Any], base: dict[str, Any], options: dict[str, Any]
) -> Any:
    """Call ``fn`` with ``base`` overridden by ``options`` (``options``
    wins a shared key -- e.g. Pick Mesh's own ``show`` overriding this
    module's ``show=False`` default), retrying on ``TypeError`` in two
    stages: drop ``options`` (keeping every ``base`` kwarg, so a
    rejected option never silently drops the message text too), then
    ``base["callback"]`` alone.

    Deliberately merges before calling (``{**base, **options}``) rather
    than ``fn(**base, **options)``: the latter raises ``TypeError`` on
    any key ``options`` shares with ``base`` (Python rejects two
    keyword-expansions naming the same argument) even though pyvista
    itself would happily accept the merged call -- that would wrongly
    trip the "older pyvista" fallback below on every such call, instead
    of only on a genuinely unsupported kwarg.

    pyvista itself is not pinned in ``environment.yml`` (only
    pyvistaqt is), so an older ``enable_point_picking`` /
    ``enable_mesh_picking`` signature (missing a kwarg this module
    passes) must not take the pick gesture down entirely.
    """
    try:
        return fn(**{**base, **options})
    except TypeError:
        if options:
            try:
                return fn(**base)
            except TypeError:
                pass
        return fn(callback=base["callback"])


def _split_pick_through(
    options: Mapping[str, object] | None,
) -> tuple[dict[str, object], bool]:
    """Pop ``pick_through`` out of a holder's own pick-options mapping
    -- it is never a pyvista kwarg, so it must be gone before any
    ``enable_point_picking``/``enable_mesh_picking`` call -- and
    resolve whether pick-through is actually live for this arming:
    off when the picker choice riding alongside it is ``'hardware'``
    (no multi-hit API; ``holders.py``'s ``visible_params`` already
    hides the option there, but an old session could still restore it
    set)."""
    opts = dict(options or {})
    flag = bool(opts.pop("pick_through", False))
    return opts, flag and opts.get("picker") != "hardware"


# ---------------------------------------------------------------------------
# Chord keys: the application-wide held-digit tracker
# ---------------------------------------------------------------------------


class ChordKeys:
    """The application-wide held-⌘/Ctrl-digit tracker: pure Python, no
    Qt event plumbing -- ``_ChordKeyFilter`` feeds it
    raw ``(key, modifiers)`` pairs from an installed
    ``QApplication``-level event filter.

    A digit is recorded only when the control modifier (⌘ on macOS,
    Ctrl elsewhere -- both read as ``Qt.KeyboardModifier.
    ControlModifier``) is held **at press**; typing a plain "3" in a
    settings field never registers.  The most recently pressed digit
    wins (:meth:`chord`); releasing a digit key forgets only that
    digit, while releasing the control modifier itself (or the app
    losing focus, ``QEvent.Type.ApplicationDeactivate``) forgets every
    held digit.  Auto-repeat presses/releases are ignored outright --
    they carry no new information and would otherwise re-order
    :meth:`held`.
    """

    #: ``Qt.Key.Key_1``..``Key_9`` -> the digit string.
    _DIGITS: ClassVar[dict[int, str]] = {
        int(getattr(Qt.Key, f"Key_{d}")): str(d) for d in range(1, 10)
    }
    #: Releasing either of these clears every held digit.
    _CLEARING: ClassVar[frozenset[int]] = frozenset(
        {int(Qt.Key.Key_Control), int(Qt.Key.Key_Meta)}
    )

    def __init__(self) -> None:
        self._held: list[str] = []  # most-recently (re-)pressed last

    @classmethod
    def is_digit(cls, key: int) -> bool:
        """True for a ``Key_1``..``Key_9`` code (``Key_0`` and letters
        are never chord digits)."""
        return key in cls._DIGITS

    @property
    def held(self) -> tuple[str, ...]:
        """The currently held digits, oldest-still-held first (the
        last one is :meth:`chord`'s candidate)."""
        return tuple(self._held)

    def press(
        self, key: int, modifiers: Qt.KeyboardModifier, *, auto_repeat: bool = False
    ) -> bool:
        """Record ``key`` as held iff it is a digit, the control
        modifier is held, and this is not an auto-repeat.

        Returns
        -------
        bool
            True iff the digit was (re-)recorded.
        """
        if auto_repeat:
            return False
        digit = self._DIGITS.get(key)
        if digit is None or not (modifiers & Qt.KeyboardModifier.ControlModifier):
            return False
        if digit in self._held:
            self._held.remove(digit)
        self._held.append(digit)
        return True

    def release(self, key: int, *, auto_repeat: bool = False) -> bool:
        """Forget ``key`` (a held digit), or every held digit
        (control/meta released).

        Returns
        -------
        bool
            True iff anything actually changed.
        """
        if auto_repeat:
            return False
        if key in self._CLEARING:
            if not self._held:
                return False
            self.clear()
            return True
        digit = self._DIGITS.get(key)
        if digit is None or digit not in self._held:
            return False
        self._held.remove(digit)
        return True

    def clear(self) -> None:
        """Forget every held digit."""
        self._held.clear()

    def chord(self, modifiers: Qt.KeyboardModifier) -> str:
        """The chord a right-click carrying ``modifiers`` should fire:
        the last-pressed held digit while the control modifier is
        *currently* held (a click needs control held at click time, not
        merely at some earlier press), else ``"none"``."""
        if modifiers & Qt.KeyboardModifier.ControlModifier and self._held:
            return self._held[-1]
        return "none"


class _ChordKeyFilter(QObject):
    """Owns one :class:`ChordKeys`, installed as a
    ``QApplication``-level event filter: observes every
    ``KeyPress``/``KeyRelease`` application-wide (so the chord digit is
    tracked regardless of which viewport -- main or docked -- currently
    has focus) and clears on ``ApplicationDeactivate`` (⌘-Tab away).
    Never consumes an event (always returns False) -- a widget
    that wants to *stop* a Ctrl+digit reaching VTK does so with its own,
    separately installed filter (:meth:`PlotViewport.eventFilter`)."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.keys = ChordKeys()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        etype = event.type()
        if etype == QEvent.Type.KeyPress:
            self.keys.press(
                event.key(), event.modifiers(), auto_repeat=event.isAutoRepeat()
            )
        elif etype == QEvent.Type.KeyRelease:
            self.keys.release(event.key(), auto_repeat=event.isAutoRepeat())
        elif etype == QEvent.Type.ApplicationDeactivate:
            self.keys.clear()
        return False


class _PickArming:
    """Pick-mode arming, camera-event observing, and camera-spec
    application over a duck-typed ``plotter``.

    Extracted from :class:`PlotViewport` so this logic is
    constructible and testable without a ``QApplication`` or a live VTK
    widget: constructing the real :class:`QtPlot3d` (pyvistaqt's
    VTK-backed ``QtInteractor``) segfaults headless even under an
    offscreen ``QApplication`` -- the dual-Qt clash this module's
    docstring notes -- so behavior tests drive this class directly
    against a recording stub plotter instead of going through
    :class:`PlotViewport`.

    Parameters
    ----------
    plotter : object
        Anything exposing the surface this class touches: ``camera``
        (``position`` / ``focal_point`` / ``up`` / ``view_angle``),
        ``enable_point_picking`` / ``enable_mesh_picking`` /
        ``disable_picking``, ``observer_orientation`` (settable,
        :meth:`apply_camera`'s focus-mode application),
        ``iren.add_observer`` / ``iren.remove_observer``, and
        ``render()``.
    letterbox : callable, optional
        ``letterbox(aspect)`` -- the owning :class:`PlotViewport`'s
        :meth:`~PlotViewport.set_letterbox`, called by
        :meth:`apply_camera` to arm or clear the letterbox.  ``None``
        (the default) makes every such call a no-op -- headless
        callers (every test in this module) never need to supply one.
    frame : str, optional
        The owning viewport's coordinate frame --
        ``"cartesian"`` (default) or ``"spherical"``: on
        ``"spherical"``, :meth:`apply_camera` applies ``position`` /
        ``focal`` raw (no :func:`spherical_to_cartesian`), and
        ignores ``focus_mode``/``p_angle`` altogether -- LOS/FOV and
        p-angle-relative-to-solar-north are meaningless without real
        solar-frame Cartesian geometry ("no transform anywhere").
    node_for_actor : callable, optional
        ``node_for_actor(actor) -> node_id | None`` -- the owning
        :class:`PlotViewport`'s :meth:`~PlotViewport.node_for_actor`,
        injected exactly like ``letterbox``.  Resolves a
        picked actor to its Plot node id for a chord's ``target``
        filtering; ``None`` (the default) makes every targeted chord
        ignore every pick (headless callers that never inject one
        never arm a targeted chord in the first place).
    source_for : callable, optional
        ``source_for(node_id) -> dataset | None`` -- the owning
        :class:`PlotViewport`'s :meth:`~PlotViewport.source_for`, the
        committed spec's source dataset for a Plot node.  Mesh picks
        fire it (via :meth:`_mesh_source`); ``None`` (the default)
        makes every mesh pick fire nothing.

    A point pick callback receives a :class:`~_pva.base.picking.
    PickHits`, not a bare tuple/array: one hit (index 0) with the
    holder's "Pick through" option off, every actor the ray crosses
    (nearest first, by camera distance) with it on -- read from the
    live picker's ``GetProp3Ds`` / ``GetPickedPositions``
    (:meth:`_ray_hits`), unavailable on the hardware picker
    (:func:`_split_pick_through` disables pick-through outright in that
    case).  A mesh pick callback receives a :class:`~_pva.base.picking.
    MeshPick`: the picked actor's owning Plot and that Plot's source
    dataset; with pick-through on, the nearest crossed Plot that
    resolves to a known source.  With a ``target`` set, pick-through
    fires on an occluded target (filtered from the whole ray, not just
    the nearest hit); nothing fires when nothing on the ray resolves to
    it, nor when the actor has no owning Plot.  The picked-point/mesh
    highlight (``show_point``/``show``) stays pyvista's own nearest-hit
    marker regardless -- pick-through only changes what the event
    payload carries.
    """

    def __init__(
        self,
        plotter: Any,
        *,
        letterbox: Callable[[float | None], None] | None = None,
        frame: str = "cartesian",
        node_for_actor: Callable[[Any], int | None] | None = None,
        source_for: Callable[[int], object | None] | None = None,
    ) -> None:
        self.plotter = plotter
        self._letterbox = letterbox
        self.frame = frame
        self._node_for_actor = node_for_actor
        self._source_for = source_for
        self._pick_armed = False
        #: True while the one-shot ⌖ pick is armed (:meth:`arm_pick`)
        #: -- takes precedence over any chord: while armed, the
        #: next right-click takes the one-shot regardless of any held
        #: chord, and :meth:`set_pick_chords` only stores (never
        #: re-arms) until it clears.
        self._one_shot = False
        #: The currently armed chord, or ``None`` while
        #: nothing is armed.
        self._armed_chord: str | None = None
        #: The last table handed to :meth:`set_pick_chords`.
        self._chords: dict[str, PickChord] = {}
        self._camera_event_observer: Any = None

    @property
    def pick_armed(self) -> bool:
        """True while a pick mode (point or mesh, chord or one-shot) is
        armed."""
        return self._pick_armed

    @property
    def one_shot_armed(self) -> bool:
        """True while the one-shot ⌖ pick is armed."""
        return self._one_shot

    @property
    def armed_chord(self) -> str | None:
        """The currently armed chord, or ``None`` while nothing (or
        only the one-shot) is armed."""
        return self._armed_chord

    def arm_pick(
        self,
        callback: Callable[[tuple[float, float, float]], None],
        options: Mapping[str, object] | None = None,
    ) -> None:
        """Arm a one-shot point pick (see ``PlotViewport.arm_pick``) --
        takes precedence over any chord until it fires or is
        canceled.

        The one-shot pick keeps its own public contract -- ``callback``
        still receives a plain Cartesian ``(x, y, z)`` triple, never a
        :class:`~_pva.base.picking.PickHits` -- by wrapping it before
        handing it to :meth:`_enable_point_picking`, whose own
        ``_picked`` always delivers a ``PickHits``."""

        def _one_shot_callback(hits: PickHits) -> None:
            callback(tuple(float(v) for v in hits.points[0]))

        self._enable_point_picking(_one_shot_callback, persistent=False, options=options)
        self._one_shot = True
        self._armed_chord = None

    def set_pick_chords(self, chords: Mapping[str, PickChord]) -> None:
        """Store the live per-chord arming table (replaces
        ``set_pick_mode``) and re-arm accordingly.

        While the one-shot ⌖ pick is armed, this only stores the table
        -- the one-shot still takes the next right-click regardless;
        the chords resume once it fires or is canceled.
        Otherwise: the currently armed chord re-arms with its
        (possibly changed) entry if it is still present; else the
        ``"none"`` chord arms eagerly if present (matches the pre-chord
        behavior: activating a holder shows the pick hint immediately);
        else nothing arms -- a digit-only table arms nothing until the
        matching right-press (the just-in-time rule).

        Raises
        ------
        ValueError
            Any entry's mode is not ``"point"``/``"mesh"``.
        """
        for mode, _callback, _options, _target in chords.values():
            if mode not in ("point", "mesh"):
                raise ValueError(f"unknown pick mode {mode!r}")
        self._chords = dict(chords)
        if self._one_shot:
            return
        self._rearm_current()

    def _rearm_current(self) -> None:
        if self._armed_chord is not None and self._armed_chord in self._chords:
            self._arm(self._armed_chord)
        elif "none" in self._chords:
            self._arm("none")
        else:
            self._disarm()

    def arm_chord(self, chord: str) -> bool:
        """Just-in-time chord arming: a right-press carrying
        ``chord`` (:meth:`ChordKeys.chord`) tries to arm it.

        Returns
        -------
        bool
            False without touching anything while the one-shot is
            armed (it takes this click instead); True on the same
            chord already armed (no-op, avoids chord-switch flicker);
            False (after disarming) when ``chord`` has no table entry;
            else True, having armed it.
        """
        if self._one_shot:
            return False
        if chord == self._armed_chord:
            return True
        if chord not in self._chords:
            self._disarm()
            return False
        self._arm(chord)
        return True

    def command_click(self, chord: str, pos: Any) -> bool:
        """The Cmd/Ctrl+left-click gesture (see ``PlotViewport.
        eventFilter``): complete an already-armed pick exactly like a
        right-click would, or -- with nothing armed yet -- try to
        just-in-time arm ``chord`` and fire it immediately.

        A one-shot ⌖ pick takes the click ahead of any chord, mirroring
        :meth:`arm_chord`'s own precedence: while armed,
        :meth:`pick_at` fires it regardless of ``chord``, so a
        ⌘-click completes a ⌖-armed pick exactly as a right-click
        would.
        """
        if self._one_shot:
            return self.pick_at(pos)
        return self.arm_chord(chord) and self.pick_at(pos)

    def _arm(self, chord: str) -> None:
        mode, callback, options, target = self._chords[chord]
        if mode == "point":
            self._enable_point_picking(
                callback, persistent=True, options=options, target=target
            )
        else:
            self._enable_mesh_picking(callback, options=options, target=target)
        self._armed_chord = chord

    def disarm_pick(self) -> None:
        """Cancel any armed pick (chord or one-shot) and restore normal
        interaction.

        Never re-arms anything (picking is never re-enabled inside
        a pick callback) -- the chord table resumes only at the next
        right-click (:meth:`arm_chord`) or the next
        :meth:`set_pick_chords` call.
        """
        self._disarm()

    def _disarm(self) -> None:
        self._pick_armed = False
        self._one_shot = False
        self._armed_chord = None
        with contextlib.suppress(AttributeError, RuntimeError, ValueError):
            self.plotter.disable_picking()
        # pyvista's ``disable_picking`` drops only the hint text; the
        # last picked-point marker is a named actor it clears solely on
        # an empty-space right-click, so a re-arm with ``show_point``
        # off (or a plain disarm) would leave it behind.  Every re-arm
        # passes through here, so the marker always reflects the
        # current arming.
        with contextlib.suppress(AttributeError, RuntimeError, ValueError):
            self.plotter.remove_actor(_PICKED_POINT_ACTOR, render=False)

    def _matches_target(self, target: int | None, actor: Any) -> bool:
        """Whether a pick landing on ``actor`` counts for a chord armed
        with ``target``: ``target is None`` (``"any"``) never
        filters; otherwise ``actor`` must resolve (via the injected
        :attr:`_node_for_actor`) to that exact Plot node id -- a picked
        actor of ``None`` (empty space) or no injected resolver never
        matches a real target."""
        if target is None:
            return True
        if self._node_for_actor is None or actor is None:
            return False
        return self._node_for_actor(actor) == target

    def _ray_hits(
        self, picker: Any, target: int | None
    ) -> tuple[list[Any], np.ndarray] | None:
        """Every actor/position the live ``picker`` crossed on its last
        pick, sorted nearest first by camera distance
        (:func:`~_pva.base.picking.order_by_distance`) and filtered to
        those matching ``target`` (:meth:`_matches_target`) -- or
        ``None`` when ``picker`` lacks the multi-hit API
        (``GetProp3Ds``/``GetPickedPositions``; ``vtkHardwarePicker``
        has neither and would segfault offscreen if probed)."""
        get_props = getattr(picker, "GetProp3Ds", None)
        get_positions = getattr(picker, "GetPickedPositions", None)
        if get_props is None or get_positions is None:
            return None
        props = get_props()
        positions = get_positions()
        n = min(props.GetNumberOfItems(), positions.GetNumberOfPoints())
        actors = [props.GetItemAsObject(i) for i in range(n)]
        xyz = np.array(
            [positions.GetPoint(i) for i in range(n)], dtype=float
        ).reshape(-1, 3)
        if n:
            order = order_by_distance(
                xyz, np.asarray(self.plotter.camera.position, dtype=float)
            )
            actors = [actors[i] for i in order]
            xyz = xyz[order]
        kept = [i for i, actor in enumerate(actors) if self._matches_target(target, actor)]
        return [actors[i] for i in kept], (xyz[kept] if kept else xyz[:0])

    def _enable_point_picking(
        self,
        callback: Callable[[PickHits], None],
        *,
        persistent: bool,
        options: Mapping[str, object] | None = None,
        target: int | None = None,
    ) -> None:
        if self._pick_armed:
            self._disarm()
        self._pick_armed = True
        opts, pick_through = _split_pick_through(options)

        def _picked(point: Any, picker: Any = None, *args: Any) -> None:
            if not self._pick_armed:
                return
            xyz = np.asarray(point, dtype=float).ravel()[:3]
            hits: PickHits | None = None
            if pick_through and picker is not None:
                ray = self._ray_hits(picker, target)
                if ray is not None:
                    _actors, positions = ray
                    if positions.shape[0]:
                        hits = PickHits(positions, np.arange(positions.shape[0]))
                    elif target is not None:
                        # Nothing on the ray resolves to the armed
                        # target -- an occluded target still fires
                        # (via the branch above); an *absent* one
                        # fires nothing, even with ``pickable_window``.
                        return
                    # else: empty space, no target -- fall through to
                    # the single-hit path below (``pickable_window``:
                    # empty space still fires, as today).
            if hits is None:
                actor = picker.GetActor() if picker is not None else None
                if not self._matches_target(target, actor):
                    return
                hits = PickHits.single(xyz)
            if not persistent:
                self.disarm_pick()
            callback(hits)

        message = (
            "Right-click or Cmd/Ctrl-click to pick points"
            if persistent
            else "Right-click or Cmd/Ctrl-click to pick a point"
        )
        # ``use_picker=True`` rides in ``base``, not ``options`` --
        # ``_call_with_fallback`` drops every ``options`` key on a
        # TypeError, but target filtering needs the picker on
        # every call this module makes, targeted chord or not.
        base = {"callback": _picked, "show_message": message, "use_picker": True}
        _call_with_fallback(self.plotter.enable_point_picking, base, opts)

    def _mesh_source(self, actor: Any) -> MeshPick | None:
        """The :class:`~_pva.base.picking.MeshPick` for a picked
        ``actor``: its owning Plot id (:attr:`_node_for_actor`) and that
        Plot's source dataset (:attr:`_source_for`), or ``None`` when
        either is unavailable."""
        if self._node_for_actor is None or self._source_for is None or actor is None:
            return None
        node_id = self._node_for_actor(actor)
        if node_id is None:
            return None
        data = self._source_for(node_id)
        if data is None:
            return None
        return MeshPick(node_id, data)

    def _enable_mesh_picking(
        self,
        callback: Callable[[MeshPick], None],
        *,
        options: Mapping[str, object] | None = None,
        target: int | None = None,
    ) -> None:
        if self._pick_armed:
            self._disarm()
        self._pick_armed = True
        opts, pick_through = _split_pick_through(options)

        def _picked(actor: Any, *args: Any) -> None:
            if not self._pick_armed or actor is None:
                return
            if pick_through:
                picker = getattr(getattr(self.plotter, "iren", None), "picker", None)
                ray = self._ray_hits(picker, target) if picker is not None else None
                if ray is not None:
                    actors, _positions = ray
                    for a in actors:
                        pick = self._mesh_source(a)
                        if pick is not None:
                            callback(pick)
                            return
                    return
            if not self._matches_target(target, actor):
                return
            pick = self._mesh_source(actor)
            if pick is not None:
                callback(pick)

        # ``use_actor=True`` (mesh picking's own equivalent of
        # ``use_picker`` -- it has no raw picker to hand the callback)
        # rides in ``base`` for the same reason as point picking's
        # ``use_picker`` above; the callback receives the picked actor
        # itself rather than its mesh, so target resolution needs
        # nothing further and the payload comes from the viewport's
        # kept spec for the owning Plot.
        base = {
            "callback": _picked,
            "show": False,
            "show_message": "Right-click or Cmd/Ctrl-click to pick a mesh",
            "use_actor": True,
        }
        _call_with_fallback(self.plotter.enable_mesh_picking, base, opts)

    def pick_at(self, pos: Any) -> bool:
        """Fire the currently armed pick at widget-local point ``pos``
        (a ``QPoint``/``QPointF``) -- the Cmd/Ctrl+left-click gesture
        (see ``PlotViewport.eventFilter``).

        Mirrors pyvista's own ``_launch_pick_event``: converts ``pos``
        to VTK screen coordinates (y flipped, scaled by the plotter
        widget's device pixel ratio -- pyvistaqt's ``QVTKRenderWindow
        Interactor._setEventInformation`` does the same conversion for
        a real mouse event) and calls ``iren.picker.Pick(x, y, 0,
        iren.get_poked_renderer())`` directly, so the already-armed
        picker's own ``EndPickEvent`` observer fires the normal
        callback path exactly as a right-click would.

        Returns
        -------
        bool
            Whether a pick was armed (and therefore fired) -- ``False``,
            untouched, while nothing is armed.
        """
        if not self._pick_armed:
            return False
        plotter = self.plotter
        scale = float(getattr(plotter, "devicePixelRatio", lambda: 1.0)())
        height = plotter.height()
        x = int(round(pos.x() * scale))
        y = int(round((height - pos.y() - 1) * scale))
        iren = plotter.iren
        iren.picker.Pick(x, y, 0, iren.get_poked_renderer())
        return True

    # -- camera events (SCHEMA, Plotter) --------------------------------------

    def enable_camera_events(
        self,
        callback: Callable[
            [tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]],
            None,
        ],
    ) -> None:
        """Arm the Plotter's ``camera`` event (see ``PlotViewport.
        enable_camera_events``): fire ``callback`` with ``(position,
        focal_point, up)`` (Cartesian) once per camera gesture --
        ``EndInteractionEvent``, never per render frame."""
        self.disable_camera_events()

        def _on_end_interaction(*_args: Any) -> None:
            camera = self.plotter.camera
            callback((camera.position, camera.focal_point, camera.up))

        self._camera_event_observer = self.plotter.iren.add_observer(
            "EndInteractionEvent", _on_end_interaction
        )

    def disable_camera_events(self) -> None:
        """Disarm the Plotter's ``camera`` event, if armed."""
        observer = self._camera_event_observer
        if observer is not None:
            self.plotter.iren.remove_observer(observer)
            self._camera_event_observer = None

    # -- camera spec application (SCHEMA, Leaves) -----------------------------

    def apply_camera(self, spec: CameraSpec) -> None:
        """Apply an **active** Camera node's spec to the plotter,
        idempotently -- delegates to :func:`~_pva.base.plot3d.
        apply_camera_spec`, whose docstring has the full apply-order
        rationale (the one documented apply order, the LOS two-pass
        convergence, the spherical-raw path)."""
        apply_camera_spec(
            self.plotter, spec, frame=self.frame, letterbox=self._apply_letterbox
        )

    def _apply_letterbox(self, aspect: float | None) -> None:
        """Call the injected :attr:`_letterbox` callback, if any --
        ``None``-safe so a headless ``_PickArming(plotter)`` (no
        ``letterbox=`` kwarg) still applies cameras untouched."""
        if self._letterbox is not None:
            self._letterbox(aspect)


def dim_stale_enabled(settings: Settings) -> bool:
    """Whether a pending Plot's actor should dim while it awaits
    re-evaluation (``render.dim_stale``, default off).

    Read fresh on every :meth:`PlotViewport._apply_pending` call
    (never cached) so flipping the setting takes effect immediately --
    the pending flag bookkeeping itself (:attr:`PlotViewport._pending`)
    is unaffected either way, so turning the setting back on later
    dims an already-pending actor at its next state change.
    """
    return bool(settings.get("render.dim_stale"))


# ---------------------------------------------------------------------------
# The viewport widget
# ---------------------------------------------------------------------------


class PlotViewport(QWidget):
    """The application's 3-D viewport: actor lifecycle over a
    :class:`QtPlot3d`.

    One actor per Plot node id; :meth:`execute_spec` replaces, hides,
    or draws it from a :class:`RenderSpec`; :meth:`set_pending` marks a
    recomputing node's actor as pending instead of removing it (the
    pending marking of SCHEMA's Execution model), optionally dimming it
    (:func:`dim_stale_enabled`, ``render.dim_stale``, default off).
    :meth:`drop_node` and
    :meth:`clear_scene` are the two ways a node's bookkeeping (actor
    and pending flag) is fully forgotten -- deletion and session load,
    respectively; :meth:`remove_actor` alone, by contrast, is the
    in-pass primitive ``execute_spec`` uses to replace an actor and
    deliberately keeps the pending flag across that swap.

    Pick arming (chorded), camera-event observing, and
    camera-spec application (:meth:`apply_camera`, :meth:`arm_pick`,
    :meth:`set_pick_chords`, :meth:`arm_chord`, :meth:`disarm_pick`,
    :meth:`enable_camera_events`, :meth:`disable_camera_events`) are
    delegated to a plain-Python :class:`_PickArming` instance --
    the real :class:`QtPlot3d` cannot be constructed headless (it
    segfaults even under an offscreen ``QApplication``, per the module
    docstring), so behavior tests drive ``_PickArming`` directly
    against a recording stub plotter instead of this class.

    An event filter installed on ``self`` (:meth:`eventFilter`) arms
    the right-clicked chord just in time (a right-press on the
    plotter reads the application-wide held digit,
    :meth:`chord_keys`, and calls :meth:`arm_chord`) -- an armed pick
    (chorded, or a one-shot ⌖ pick from :meth:`arm_pick`) then fires on
    that right-click *or* on a Cmd/Ctrl+left-click (an additional
    trigger, :meth:`_PickArming.command_click`; right-click stays
    untouched) -- and consumes a held Ctrl/⌘+digit key at the plotter
    widget so pyvistaqt/VTK never sees it -- the held digit belongs to
    the chord gesture alone (VTK's own ``'3'`` stereo toggle is moot
    since :func:`suppress_char_events`, but the key must still not leak
    past the chord filter).

    Parameters
    ----------
    parent : QWidget, optional
        The usual Qt ownership parent.
    plotter : object, optional
        Injectable plotter, default ``None`` -- constructs the
        real :class:`QtPlot3d`.  Anything satisfying the surface
        :class:`_PickArming` documents works; a non-\\ :class:`QWidget`
        stub (the headless test path) is simply not added to this
        widget's layout, but a ``QObject`` one (including a
        ``QWidget`` stub) still gets the event filter installed.
    frame : str, optional
        The owning Plotter node's coordinate frame -- ``"cartesian"``
        (default) or ``"spherical"``.  Forwarded to a freshly constructed
        :class:`QtPlot3d` and to :class:`_PickArming`; :attr:`frame`
        exposes it and :meth:`set_frame` changes it later (a
        main-viewport Plotter-type swap).
    """

    #: Lazily installed on the current ``QApplication`` by
    #: :meth:`chord_keys` -- shared by every ``PlotViewport`` instance
    #: (main + docked) so the held-digit state is one application-wide
    #: fact, not per-viewport.
    _chord_filter: ClassVar[_ChordKeyFilter | None] = None

    @classmethod
    def chord_keys(cls) -> ChordKeys:
        """The application-wide :class:`ChordKeys` tracker, installing
        its owning :class:`_ChordKeyFilter` on the current
        ``QApplication`` the first time any viewport needs it."""
        if cls._chord_filter is None:
            app = QApplication.instance()
            cls._chord_filter = _ChordKeyFilter(app)
            if app is not None:
                app.installEventFilter(cls._chord_filter)
        return cls._chord_filter.keys

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        plotter: Any = None,
        frame: str = "cartesian",
    ) -> None:
        super().__init__(parent)
        self._frame = frame
        self.plotter = QtPlot3d(self, frame=frame) if plotter is None else plotter
        # Also stamp an injected (test-double) plotter directly -- a
        # real QtPlot3d already got it through its own ``frame=``
        # kwarg above, so this is a harmless repeat for that case and
        # the only way an injected stub's ``add_mesh``-equivalent
        # transform logic ever sees it.
        self.plotter.PLOTTER_FRAME = frame
        self._layout = QVBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        if isinstance(self.plotter, QWidget):
            self._layout.addWidget(self.plotter)
        self._actors: dict[int, pv.Actor] = {}
        #: The committed spec behind each actor, keyed by Plot id --
        #: kept so a mesh pick can fire the Plot's source dataset
        #: (:meth:`source_for`).
        self._specs: dict[int, RenderSpec] = {}
        self._base_opacity: dict[int, float] = {}
        self._pending: set[int] = set()
        self._sun_actor: pv.Actor | None = None
        self._grid_actor: pv.Actor | None = None
        # One-shot: the very first actor fits the view; afterward the
        # camera never auto-moves (user request -- a lone Plot's
        # remove-then-re-add on a parameter edit must not re-fit).
        self._has_fit = False
        #: The letterbox's current aspect, or ``None`` while no
        #: letterbox is armed -- saved with the session's ``viewports``
        #: entry by the window and re-armed on load.
        self._letterbox_aspect: float | None = None
        #: The Plotter node's own ``background`` param, if set -- wins
        #: over the plotter theme's background (:meth:`set_background`
        #: / :meth:`apply_theme`); ``None`` means "use the theme".
        self._background_override: str | None = None
        self._paint_letterbox_palette()
        self._arming = _PickArming(
            self.plotter,
            letterbox=self.set_letterbox,
            frame=frame,
            node_for_actor=self.node_for_actor,
            source_for=self.source_for,
        )
        if isinstance(self.plotter, QObject):
            self.plotter.installEventFilter(self)

    # -- frame -----------------------------------------------------------

    @property
    def frame(self) -> str:
        """This viewport's coordinate frame -- ``"cartesian"`` or
        ``"spherical"``, set at construction and by :meth:`set_frame`."""
        return self._frame

    def set_frame(self, frame: str) -> None:
        """Switch this viewport's coordinate frame (a main-viewport
        Plotter-type swap, ``ViewportController.apply_plotter_
        settings``): clears every tracked actor (:meth:`clear_scene`)
        and resets the one-shot camera-fit flag, so the next actor
        added under the new frame fits the view fresh -- exactly like a
        session load's first actor.  A no-op when ``frame`` already
        matches.

        Also drops every other piece of frame-dependent viewport state
        that :meth:`clear_scene` alone does not touch: the sun glyph
        (:meth:`set_show_sun`, ``False``) and the grid lines
        (:meth:`set_grid_lines`, ``None``) -- an RTP Plotter has no
        ``show_sun`` or ``show_grid`` param at all, so
        ``apply_plotter_settings`` would never call these again and a
        sun or grid actor added while the viewport was still an XYZ
        Plotter would otherwise be stranded forever -- and the letterbox
        (:meth:`set_letterbox`, ``None``) -- a LOS/FOV-armed aspect
        from the old (cartesian) frame is just as meaningless on the
        new one.
        """
        if frame == self._frame:
            return
        self._frame = frame
        self.plotter.PLOTTER_FRAME = frame
        self._arming.frame = frame
        self.clear_scene()
        self._has_fit = False
        self.set_show_sun(False)
        self.set_grid_lines(None)
        self.set_letterbox(None)

    # -- chord gesture (Cmd/Ctrl+left-click) ----------------------------

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """Arm the right-clicked chord just in time; fire an armed pick
        on a Cmd/Ctrl+left-click (additional to right-click,
        which stays untouched, and to a one-shot ⌖ pick, which a
        Cmd/Ctrl+left-click completes exactly like a right-click would
        -- :meth:`_PickArming.command_click`); consume a held Ctrl/⌘+
        digit key on the plotter widget itself so pyvistaqt/VTK never
        sees it -- the held digit belongs to the chord gesture alone
        (VTK's own ``'3'`` stereo toggle is moot since
        :func:`suppress_char_events`, but the key must still not leak
        past this filter).

        Never consumes the right-click itself (returns False): VTK's
        own right-press observer must still fire the pick.  A
        Ctrl+left-press is consumed (returns True) only when a pick was
        actually armed and fired (:meth:`_PickArming.command_click`) --
        otherwise it is left alone (returns False) so VTK's own
        Ctrl+left-drag camera spin still starts when nothing is armed.
        """
        etype = event.type()
        if etype in (
            QEvent.Type.MouseButtonPress,
            QEvent.Type.MouseButtonDblClick,
        ):
            if event.button() == Qt.MouseButton.RightButton:
                self._arming.arm_chord(self.chord_keys().chord(event.modifiers()))
                return False
            if (
                event.button() == Qt.MouseButton.LeftButton
                and event.modifiers() & Qt.KeyboardModifier.ControlModifier
            ):
                return self._arming.command_click(
                    self.chord_keys().chord(event.modifiers()),
                    event.position().toPoint(),
                )
            return False
        return (
            etype in (QEvent.Type.KeyPress, QEvent.Type.KeyRelease)
            and ChordKeys.is_digit(event.key())
            and bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        )

    # -- actor identity (target-mesh filtering) --------------------------

    def node_for_actor(self, actor: Any) -> int | None:
        """The Plot node id owning ``actor``, or ``None`` -- injected
        into :class:`_PickArming` (``node_for_actor=``, like
        ``letterbox=``) so a targeted chord can ignore a pick that
        lands on the wrong actor.

        Identity match against the live actor map first; falls back to
        ``GetAddressAsString('vtkActor')`` (a picker's/mesh-picking's
        own actor argument may be a distinct Python wrapper object
        around the same underlying VTK instance, per pyvista's own
        ``weakref``-heavy picking internals) before giving up."""
        for node_id, tracked in self._actors.items():
            if tracked is actor:
                return node_id
        try:
            address = actor.GetAddressAsString("vtkActor")
        except AttributeError:
            return None
        for node_id, tracked in self._actors.items():
            try:
                if tracked.GetAddressAsString("vtkActor") == address:
                    return node_id
            except AttributeError:
                continue
        return None

    # -- letterbox --------------------------------------------------------

    def resizeEvent(self, event: Any) -> None:  # noqa: N802
        """Re-derive the letterbox margins for the new size -- the
        stored aspect never changes on a resize, only the widget's
        pixel dimensions the margins are computed from."""
        super().resizeEvent(event)
        if self._letterbox_aspect is not None:
            self._layout.setContentsMargins(
                *letterbox_margins(self._letterbox_aspect, self.width(), self.height())
            )

    @property
    def letterbox_aspect(self) -> float | None:
        """The currently armed letterbox aspect, or ``None``."""
        return self._letterbox_aspect

    def mark_fitted(self) -> None:
        """Mark the view as already fitted, so no actor refits it.

        Used after a session restore applies a saved camera pose, so the
        loaded graph's first actor keeps it.  Sets the one-shot
        ``_has_fit`` flag and pyvista's own ``camera_set`` flag (which a
        later ``add_actor`` with the default ``reset_camera`` consults).
        """
        self._has_fit = True
        self.plotter.camera_set = True

    def set_letterbox(self, aspect: float | None) -> None:
        """Arm (``aspect`` a positive finite float) or clear (``None``
        or a degenerate value) the letterbox: the wrapper layout's
        content margins become the largest centered rectangle of that
        aspect inside the widget's current size
        (:func:`letterbox_margins`), so the embedded plotter widget
        itself *is* the requested aspect -- pyvisual's LOS getter,
        scalar bars, the axes widget, Follow, and screenshots then all
        read back exactly what was applied, with no VTK
        renderer-viewport cropping.

        Idempotent: storing the same ``aspect`` again does not touch
        the layout.  A non-finite or non-positive ``aspect`` normalizes
        to ``None`` before storing -- so :attr:`letterbox_aspect` never
        reports ``NaN``, and repeated ``NaN`` calls (unlike ``NaN``,
        which never compares equal to itself) do not re-run
        ``setContentsMargins`` on every call.  Injected into
        :class:`_PickArming` (the node path) and, via the Camera tab,
        into ``CameraObserver`` (the pane path) as a plain callback --
        both apply paths reach this through the same seam.
        """
        if aspect is not None and not (math.isfinite(aspect) and aspect > 0):
            aspect = None
        if aspect == self._letterbox_aspect:
            return
        self._letterbox_aspect = aspect
        self._layout.setContentsMargins(
            *letterbox_margins(aspect, self.width(), self.height())
        )

    # -- actor lifecycle -----------------------------------------------------

    def execute_spec(self, spec: RenderSpec) -> pv.Actor | None:
        """Execute one render spec: drop the node's previous actor,
        then dispatch ``spec.call`` with the declared args and the
        sparse passthrough overrides.

        The rtp -> xyz transform and float32 conversion happen inside
        the dispatched pyvisual ``add_*`` call (this is the plotter
        boundary); an invisible spec only removes.

        Camera preservation: :func:`render_call_kwargs` sets
        ``reset_camera=True`` only for the **first actor this viewport
        ever shows** (the one-shot ``_has_fit`` flag) -- every later
        add, including re-rendering a lone actor after a parameter
        edit, leaves the user's camera alone unless the spec's
        passthrough overrides it.

        Returns
        -------
        pv.Actor or None
            The new actor, or ``None`` when ``spec.visible`` is False.
        """
        self.remove_actor(spec.node_id)
        if not spec.visible:
            return None
        args = render_call_arrays(spec)
        method = getattr(self.plotter, spec.call)
        kwargs = render_call_kwargs(spec, first_actor=not self._has_fit)
        actor = method(*args, **kwargs)
        self._has_fit = True
        self._actors[spec.node_id] = actor
        self._specs[spec.node_id] = spec
        prop = actor.GetProperty()
        self._base_opacity[spec.node_id] = (
            float(prop.GetOpacity()) if hasattr(prop, "GetOpacity") else 1.0
        )
        if spec.node_id in self._pending:
            self._apply_pending(spec.node_id, True)
        return actor

    def remove_actor(self, node_id: int) -> None:
        """Drop the actor owned by ``node_id``, if any (deleting a Plot
        node, or a failed upstream skipping its descendants).

        Deliberately leaves ``_pending`` untouched: ``execute_spec``
        calls this to drop the previous actor before adding the
        replacement, and that in-pass remove-then-re-add must keep the
        node's pending flag across the swap.  Use :meth:`drop_node` to
        also discard the pending flag (node deletion, scene clear)."""
        actor = self._actors.pop(node_id, None)
        self._specs.pop(node_id, None)
        self._base_opacity.pop(node_id, None)
        if actor is not None:
            self.plotter.remove_actor(actor)
            purge_scalar_bars(self.plotter, actor)

    def drop_node(self, node_id: int) -> None:
        """Fully forget ``node_id``: remove its actor (if any) and
        discard its pending flag -- unlike :meth:`remove_actor`, which
        an in-pass actor replacement depends on to *keep* the flag.
        Called when a node leaves the graph for good (delete)."""
        self.remove_actor(node_id)
        self._pending.discard(node_id)
        self.plotter.render()

    def clear_scene(self) -> None:
        """Drop every tracked actor and pending flag (a session load
        replacing the graph out from under the old actors).

        Leaves ``_has_fit`` untouched -- a session load should not
        re-fit the user's camera; the first actor of the *session*
        already fit it."""
        for node_id in list(self._actors):
            self.remove_actor(node_id)
        self._pending.clear()
        self.plotter.render()

    def source_for(self, node_id: int) -> object | None:
        """The source dataset of the spec last committed for
        ``node_id`` (``spec.data``), or ``None`` when it has none --
        injected into :class:`_PickArming` (``source_for=``)."""
        spec = self._specs.get(node_id)
        return None if spec is None else spec.data

    def actor_for(self, node_id: int) -> pv.Actor | None:
        """The live actor for ``node_id``, or None."""
        return self._actors.get(node_id)

    def actor_ids(self) -> tuple[int, ...]:
        """The node ids that currently have a live actor."""
        return tuple(self._actors)

    # -- pending dimming -----------------------------------------------------

    def set_pending(self, node_id: int, pending: bool) -> None:
        """Mark/unmark a recomputing node's actor as pending.

        The previous payload stays visible rather than vanishing --
        optionally dimmed (opacity scaled by
        ``style.METRICS['pending_opacity']``) when :func:`dim_stale_enabled`
        is on; the flag survives an actor replacement within the pass.
        """
        if pending:
            self._pending.add(node_id)
        else:
            self._pending.discard(node_id)
        self._apply_pending(node_id, pending)

    def _apply_pending(self, node_id: int, pending: bool) -> None:
        actor = self._actors.get(node_id)
        if actor is None:
            return
        prop = actor.GetProperty()
        if not hasattr(prop, "SetOpacity"):
            # A dataset(volume) actor's property is a vtkVolumeProperty
            # -- no scalar opacity to dim; volumes are never dimmed
            # while pending (SCHEMA § dataset(volume)).
            return
        base = self._base_opacity.get(node_id, 1.0)
        if pending and dim_stale_enabled(get_settings()):
            opacity = base * float(METRICS["pending_opacity"])
        else:
            opacity = base
        prop.SetOpacity(opacity)
        self.plotter.render()

    # -- camera --------------------------------------------------------------

    def apply_camera(self, spec: CameraSpec) -> None:
        """Apply an **active** Camera node's spec to the plotter,
        idempotently -- delegated to :class:`_PickArming`, whose
        docstring has the full idempotence rationale.  Inactive specs
        are ignored (the free interactive camera applies; single-active
        enforcement is a controller concern)."""
        self._arming.apply_camera(spec)

    # -- export --------------------------------------------------------------

    def screenshot(
        self,
        path: PathLike,
        *,
        scale: int | None = None,
        transparent_background: bool | None = None,
    ) -> Path:
        """Capture the viewport to ``path`` (PNG) -- shared by the
        Exporter's (still-deferred) screenshot kind and the Export
        submenu (SCHEMA, "Capture"); returns the written path.

        ``scale``/``transparent_background`` are keyword-only so the
        Exporter's existing call shape (positional ``path`` only) is
        unchanged.  ``self.plotter.render()`` runs first -- pyvista
        only actually renders itself on first use, so a viewport that
        has never been shown/redrawn since its last real render would
        otherwise screenshot stale content.
        """
        out = Path(path)
        self.plotter.render()
        self.plotter.screenshot(
            str(out), transparent_background=transparent_background, scale=scale
        )
        return out

    def export_html(self, path: PathLike, *, title: str | None = None) -> Path:
        """Write the viewport's scene as a standalone HTML page at
        ``path`` (:func:`~_pva.base.html_export.export_html`) -- the
        Export submenu's "Save as HTML…" (SCHEMA, "Capture"); returns
        the written path (``.html`` appended when ``path`` carries no
        HTML suffix).  Renders first, for the same reason
        :meth:`screenshot` does: a viewport never shown/redrawn since
        its last real render would otherwise export stale content.
        """
        self.plotter.render()
        return html_export.export_html(
            self.plotter.render_window, Path(path), title=title
        )

    # -- pick-from-plotter arming (uinput / Plotter persistent pick mode) ---

    @property
    def pick_armed(self) -> bool:
        """True while a pick mode (point or mesh, chord or one-shot) is
        armed."""
        return self._arming.pick_armed

    @property
    def armed_chord(self) -> str | None:
        """The currently armed chord, or ``None`` while nothing (or
        only the one-shot) is armed."""
        return self._arming.armed_chord

    def arm_pick(
        self,
        callback: Callable[[tuple[float, float, float]], None],
        options: Mapping[str, object] | None = None,
    ) -> None:
        """Arm a one-shot point pick (the pickable-parameter ⌖ affordance).

        The next picked point is handed to ``callback`` as a Cartesian
        ``(x, y, z)`` tuple in plotter space and the viewport disarms;
        converting back to (r, t, p) for the armed ``uinput`` primitive
        is the app layer's concern
        (``pyvisual.core.parsers.cartesian_to_spherical``).  Takes
        precedence over any chord while armed.

        Parameters
        ----------
        options : mapping, optional
            ``enable_point_picking`` kwargs beyond ``callback`` /
            ``show_message`` (``picker``, ``tolerance``, ``show_point``,
            ``point_size``, ``color``, ``pickable_window``) -- for the
            ⌖ pick, :func:`~_pva.controllers.uinput.one_shot_pick_options`
            reads the Picking Settings tab live, at arm time.
        """
        self._arming.arm_pick(callback, options)

    def set_pick_chords(self, chords: Mapping[str, PickChord]) -> None:
        """Store this Plotter's live per-chord pick arming table
        (replaces ``set_pick_mode``) and re-arm accordingly
        (``ViewportController.apply_plotter_settings``, derived from
        the wired event holders' ``active``/``chord`` state,
        ``base/arming.py`` -- SCHEMA, Plotter).

        Parameters
        ----------
        chords : mapping of str to (str, callable, mapping, int or None)
            ``{chord: (mode, callback, options, target)}`` -- ``mode``
            is ``'point'`` or ``'mesh'``; ``callback`` receives a
            :class:`~_pva.base.picking.PickHits` per ``'point'`` firing
            -- one hit (index 0) with the holder's "Pick through"
            option off, every actor the ray crosses, nearest first,
            with it on (the hardware picker has no multi-hit API and
            ignores the option regardless) -- or a
            :class:`~_pva.base.picking.MeshPick` per ``'mesh'`` firing,
            the owning Plot's source dataset (the nearest crossed
            Plot's with pick-through on);
            ``options`` is the winning holder's own ``pick_options()``
            (``base/arming.py``'s ``ChordArming.options``, including
            ``pick_through`` itself -- popped back out here before any
            pyvista call); ``target`` is that holder's parsed
            ``target`` mesh -- the Plot node id a pick must land on to
            count, or ``None`` for "any" (never filtered,
            ``base/arming.py``'s ``ChordArming.target``).  With
            pick-through on, an occluded target still fires (filtered
            from the whole ray, not just the nearest hit); nothing
            fires when nothing on the ray resolves to it.  The picked
            highlight (``show_point``/``show``) stays pyvista's own
            nearest-hit marker regardless of pick-through.  The rtp
            conversion for the Plotter's event ports happens at the
            app layer's pick adapter boundary, exactly like the
            one-shot :meth:`arm_pick`.  A chord absent from ``chords``
            arms nothing until it is explicitly removed from every held
            digit's table (an empty mapping disarms everything, same
            as the retired ``set_pick_mode('none', ...)``).

        Raises
        ------
        ValueError
            Any entry's mode is not ``'point'``/``'mesh'``.
        """
        self._arming.set_pick_chords(chords)

    def arm_chord(self, chord: str) -> bool:
        """Just-in-time chord arming: try to arm ``chord``
        right now (a right-press's own event filter call,
        :meth:`eventFilter`).  See ``_PickArming.arm_chord`` for the
        exact precedence/no-op/fallback rules."""
        return self._arming.arm_chord(chord)

    def disarm_pick(self) -> None:
        """Cancel any armed pick (chord or one-shot) and restore normal
        interaction -- never re-arms anything; the chord table
        resumes only at the next right-click or ``set_pick_chords``
        call."""
        self._arming.disarm_pick()

    # -- camera events (SCHEMA, Plotter) --------------------------------------

    def enable_camera_events(
        self,
        callback: Callable[
            [tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]],
            None,
        ],
    ) -> None:
        """Arm the Plotter's ``camera`` event: fire ``callback`` with
        ``(position, focal_point, up)`` (Cartesian) once per camera
        gesture -- ``EndInteractionEvent``, never per render frame."""
        self._arming.enable_camera_events(callback)

    def disable_camera_events(self) -> None:
        """Disarm the Plotter's ``camera`` event, if armed."""
        self._arming.disable_camera_events()

    # -- viewport settings (SCHEMA, Plotter params) ---------------------------

    def set_background(self, color: str | None) -> None:
        """Set (or, blank, reset to the plotter theme's own
        background) the viewport's background color.

        Remembers ``color`` as :attr:`_background_override` (the
        Plotter node's own ``background`` param, when set) so
        :meth:`apply_theme` can re-apply it after pushing a Settings >
        Plotter edit -- a theme background edit must not silently
        override a Plotter node's explicit choice.

        Also (re-)paints the letterbox bars -- the strip of ``self``
        visible through the wrapper layout's margins whenever
        :meth:`set_letterbox` is armed -- from
        ``APP["viewport_letterbox"]`` via the palette ``Window`` role
        and ``autoFillBackground`` (never ``setStyleSheet``, the
        TOML-stylesheet rule): a distinct, deliberately darker tone
        from the plotter's own background so the frame reads as
        letterboxing, not a stray margin.  Called with every live
        Style-page edit (``style_refresh.refresh_style``'s step 5,
        ``set_background(None)``), so the bars' color is live too.
        """
        self._background_override = color or None
        self.plotter.set_background(color or self.plotter.theme.background.hex_rgb)
        self._paint_letterbox_palette()
        apply_font = getattr(self.plotter, "_apply_viewport_font", None)
        if apply_font is not None:
            apply_font()

    def apply_theme(self) -> None:
        """Push the current pyvista theme (Settings > Plotter,
        ``pv.global_theme``) onto this viewport's plotter and
        re-apply the background override, if any -- the Settings >
        Plotter page's live-refresh hook
        (``views/style_refresh.py``'s ``refresh_plotter_theme``)."""
        apply_plotter_theme(self.plotter)
        self.set_background(self._background_override)

    def _paint_letterbox_palette(self) -> None:
        """Paint the letterbox bars from ``APP["viewport_letterbox"]``
        via the palette ``Window`` role + ``autoFillBackground`` (never
        ``setStyleSheet``, the TOML-stylesheet rule) -- shared by
        :meth:`__init__` (so the bars are correct even before the first
        :meth:`set_background` call) and :meth:`set_background` itself
        (so a live Style-page edit repaints them too)."""
        self.setAutoFillBackground(True)
        palette = self.palette()
        palette.setColor(
            QPalette.ColorRole.Window, QColor(str(APP["viewport_letterbox"]))
        )
        self.setPalette(palette)

    def set_show_axes(self, show: bool) -> None:
        """Toggle the orientation axes widget."""
        if show:
            self.plotter.show_axes()
        else:
            self.plotter.hide_axes()

    def set_show_sun(self, show: bool) -> None:
        """Toggle the sun glyph (``pyvisual`` ``add_sun``)."""
        actor = self._sun_actor
        if show:
            if actor is None:
                self._sun_actor = self.plotter.add_sun()
        elif actor is not None:
            self.plotter.remove_actor(actor)
            self._sun_actor = None

    def set_grid_lines(self, spec: GridLinesSpec | None) -> None:
        """Show (``spec``) or remove (``None``) the structured spherical
        grid lines (``pyvisual`` ``add_grid``), replacing any grid
        already drawn; a ``None`` color / line width keeps pyvisual's
        default."""
        if self._grid_actor is not None:
            self.plotter.remove_actor(self._grid_actor)
            self._grid_actor = None
        if spec is None:
            return
        kwargs: dict[str, Any] = {}
        if spec.color is not None:
            kwargs["color"] = spec.color
        if spec.line_width is not None:
            kwargs["line_width"] = spec.line_width
        self._grid_actor = self.plotter.add_grid(spec.r, spec.t, spec.p, **kwargs)

    def set_depth_peeling(
        self, enabled: bool, peels: int, occlusion_ratio: float
    ) -> None:
        """Toggle depth peeling (Plotter's ``depth_peeling``/
        ``peels``/``occlusion_ratio`` params) -- best effort: pyvista's
        ``enable_depth_peeling`` returning False (an unsupported GPU) is
        ignored, never raised, and any other plotter fault here is
        likewise swallowed (mirroring :meth:`set_mode_hint`)."""
        with contextlib.suppress(Exception):
            if enabled:
                self.plotter.enable_depth_peeling(
                    number_of_peels=peels, occlusion_ratio=occlusion_ratio
                )
            else:
                self.plotter.disable_depth_peeling()

    # -- Macro Mode corner hint (SCHEMA, "Macros") ---------------------------

    def set_mode_hint(self, text: str | None) -> None:
        """Show (``text``) or clear (``None``) a small corner text
        actor -- "Macro mode" while Macro Mode is on, in every 3D
        viewport (main + docked, ``ViewportController.set_mode_hint``
        fans this out).  Best-effort like the pick hints elsewhere in
        this class: a plotter fault here must never take the app down.
        """
        with contextlib.suppress(Exception):
            if text is None:
                self.plotter.remove_actor(_MODE_HINT_ACTOR, render=False)
                return
            self.plotter.add_text(
                text,
                position="upper_right",
                font_size=float(METRICS["mode_hint_font_size"]),
                color=self.plotter.theme.font.color.hex_rgb,
                name=_MODE_HINT_ACTOR,
            )
