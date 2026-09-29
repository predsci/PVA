"""Live style refresh: apply a Style page commit to the already-built
main window without a restart (SCHEMA § Global settings -- Style).

Only the tokens cheap enough to re-derive in place are handled here --
window/splitter sizes, the scene extent, the palette geometry, and the
splash timings all take a restart (``StyleSpec.restart``,
``views/style_page.py``), so :class:`~_pva.views.style_page.StylePage`
never calls :func:`refresh_style` for one of those.

Defensive throughout (``getattr(..., None)`` on every step): a bare
stub window in tests -- or a real window mid-construction, before every
attribute below exists -- must never raise here.
"""

from __future__ import annotations

from typing import Any

from PySide6.QtGui import QBrush, QColor
from PySide6.QtWidgets import QApplication

from .style import CANVAS_COLORS, apply_chrome

__all__ = ["refresh_style", "refresh_plotter_theme"]


def refresh_style(window: Any) -> None:
    """Re-apply the live style tables to ``window`` in place.

    1. Chrome (QSS, palette, app font) app-wide, via
       :func:`~_pva.views.style.apply_chrome`.
    2. ``window.graph_view``'s background brush.
    3. Every live canvas item that caches something style-derived
       (``item.refresh_style()``, called when the item declares one --
       :class:`~.canvas.edge_item.EdgeItem` / :class:`~.canvas.
       node_item.NodeItem` and friends).
    4. ``window.pane_docks``'s tab-bar fonts and pane title bars.
    5. Every open ``window.dataset_tables`` values window's cell font
       (:class:`~_pva.views.table_view.DatasetTableWindow`).
    6. ``window.viewport_host``'s tab-bar fonts and dock title bars
       (mirrors step 4).
    7. ``window.viewport``'s theme background / letterbox (``set_background(None)``
       re-applies the plotter theme's own background -- Settings > Plotter, not a
       Style token -- and repaints the letterbox bars from the live
       ``app.viewport_letterbox`` style token).
    8. Every extra Plotter viewport's theme background / letterbox
       (``window.core.viewport_ctrl.viewports``, mirrors step 7).
    """
    app = QApplication.instance()
    if app is not None:
        apply_chrome(app)

    graph_view = getattr(window, "graph_view", None)
    if graph_view is not None:
        graph_view.setBackgroundBrush(QBrush(QColor(CANVAS_COLORS["background"])))
        graph_view.viewport().update()

    scene = getattr(window, "scene", None)
    if scene is not None:
        for item in scene.items():
            item_refresh = getattr(item, "refresh_style", None)
            if item_refresh is not None:
                item_refresh()
        scene.update()

    pane_docks = getattr(window, "pane_docks", None)
    docks_refresh = getattr(pane_docks, "refresh_style", None)
    if docks_refresh is not None:
        docks_refresh()

    dataset_tables = getattr(window, "dataset_tables", None)
    tables_refresh = getattr(dataset_tables, "refresh_style", None)
    if tables_refresh is not None:
        tables_refresh()

    viewport_host = getattr(window, "viewport_host", None)
    host_refresh = getattr(viewport_host, "refresh_style", None)
    if host_refresh is not None:
        host_refresh()

    viewport = getattr(window, "viewport", None)
    set_background = getattr(viewport, "set_background", None)
    if set_background is not None:
        set_background(None)

    core = getattr(window, "core", None)
    viewport_ctrl = getattr(core, "viewport_ctrl", None)
    viewports = getattr(viewport_ctrl, "viewports", None)
    if viewports:
        for extra in viewports.values():
            extra_set_background = getattr(extra, "set_background", None)
            if extra_set_background is not None:
                extra_set_background(None)


def refresh_plotter_theme(window: Any) -> None:
    """Push a Settings > Plotter Save into every live viewport and
    re-render every Plot (SCHEMA § Global settings, Plotter).

    Unlike :func:`refresh_style`'s per-token nudge, always a full
    sweep: :meth:`~_pva.views.viewport.PlotViewport.apply_theme` on
    ``window.viewport`` and every ``window.core.viewport_ctrl.
    viewports`` value, then one
    :meth:`~_pva.controllers.viewport.ViewportController.rerender_all`
    call so mesh-level defaults (colormap, solid color, ...) show
    immediately even on an already-evaluated Plot.

    Defensive throughout (``getattr(..., None)`` on every step), like
    :func:`refresh_style`: a bare stub window -- or a real window
    mid-construction -- must never raise here.
    """
    viewport = getattr(window, "viewport", None)
    apply_theme = getattr(viewport, "apply_theme", None)
    if apply_theme is not None:
        apply_theme()

    core = getattr(window, "core", None)
    viewport_ctrl = getattr(core, "viewport_ctrl", None)
    viewports = getattr(viewport_ctrl, "viewports", None)
    if viewports:
        for extra in viewports.values():
            extra_apply_theme = getattr(extra, "apply_theme", None)
            if extra_apply_theme is not None:
                extra_apply_theme()

    rerender_all = getattr(viewport_ctrl, "rerender_all", None)
    if rerender_all is not None:
        rerender_all()
