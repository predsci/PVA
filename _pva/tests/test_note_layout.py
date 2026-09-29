"""Tests for ``views/canvas/note_layout.py``: the pure sticky-note
title/body layout (SCHEMA, "Notes") -- headless, no ``QGraphicsItem``
involved.
"""

from __future__ import annotations

import pytest

from _pva.views import style
from _pva.views.canvas.note_layout import body_wrap_width, host_note_layout, note_layout

#: A plain-dict snapshot of the shipped metrics -- proves the module
#: needs nothing but a ``Mapping``, not the live ``style.METRICS``.
_M = dict(style.METRICS)


class TestNoteLayout:
    def test_collapsed_height_is_title_only(self):
        layout = note_layout(500.0, collapsed=True, metrics=_M)
        assert layout.height == pytest.approx(_M["sticky_title_h"])
        assert layout.body_h == 0.0

    def test_expanded_height_grows_with_text_height(self):
        tall = _M["sticky_body_min_h"] + 40.0
        layout = note_layout(tall, collapsed=False, metrics=_M)
        expected = _M["sticky_title_h"] + 2 * _M["sticky_pad"] + tall
        assert layout.height == pytest.approx(expected)
        assert layout.body_h == pytest.approx(tall)

    def test_body_floors_at_min_height(self):
        layout = note_layout(0.0, collapsed=False, metrics=_M)
        assert layout.body_h == pytest.approx(_M["sticky_body_min_h"])
        expected = _M["sticky_title_h"] + 2 * _M["sticky_pad"] + _M["sticky_body_min_h"]
        assert layout.height == pytest.approx(expected)

    def test_body_rect_inset_by_pad(self):
        layout = note_layout(100.0, collapsed=False, metrics=_M)
        pad = _M["sticky_pad"]
        assert layout.body_x == pytest.approx(pad)
        assert layout.body_y == pytest.approx(_M["sticky_title_h"] + pad)
        assert layout.body_w == pytest.approx(_M["sticky_width"] - 2 * pad)

    def test_chevron_sits_in_title_bar_right_end(self):
        layout = note_layout(0.0, collapsed=True, metrics=_M)
        assert layout.chevron_x + layout.chevron_size <= layout.width
        # Inset from the right edge by the note's own padding.
        assert layout.width - (layout.chevron_x + layout.chevron_size) == pytest.approx(
            _M["sticky_pad"]
        )
        assert layout.chevron_x > layout.width / 2.0  # right end, not centered
        assert layout.chevron_y >= 0.0
        assert layout.chevron_y + layout.chevron_size <= layout.title_h

    def test_body_wrap_width(self):
        expected = _M["sticky_width"] - 2 * _M["sticky_pad"]
        assert body_wrap_width(_M) == pytest.approx(expected)


class TestHostNoteLayout:
    def test_collapsed_is_icon_only(self):
        layout = host_note_layout(500.0, collapsed=True, metrics=_M)
        assert layout.icon_r == pytest.approx(_M["sticky_icon_radius"])
        assert layout.popup_w == 0.0
        assert layout.popup_h == 0.0
        assert layout.body_h == 0.0

    def test_expanded_popup_sits_above_right_of_icon(self):
        gap = _M["sticky_popup_gap"]
        layout = host_note_layout(100.0, collapsed=False, metrics=_M)
        assert layout.popup_x == pytest.approx(gap)
        assert layout.popup_y + layout.popup_h == pytest.approx(-gap)

    def test_popup_height_formula(self):
        tall = _M["sticky_body_min_h"] + 40.0
        layout = host_note_layout(tall, collapsed=False, metrics=_M)
        expected = _M["sticky_title_h"] + 2 * _M["sticky_pad"] + tall
        assert layout.popup_h == pytest.approx(expected)
        assert layout.body_h == pytest.approx(tall)

    def test_body_rect_inset_by_pad(self):
        layout = host_note_layout(100.0, collapsed=False, metrics=_M)
        pad = _M["sticky_pad"]
        assert layout.body_x == pytest.approx(layout.popup_x + pad)
        assert layout.body_y == pytest.approx(layout.popup_y + layout.title_h + pad)
        assert layout.body_w == pytest.approx(layout.popup_w - 2 * pad)

    def test_body_floors_at_min_height(self):
        layout = host_note_layout(0.0, collapsed=False, metrics=_M)
        assert layout.body_h == pytest.approx(_M["sticky_body_min_h"])
