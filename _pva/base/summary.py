"""``ComponentSummary`` / ``PayloadSummary``: the shared, Qt-free
payload description vocabulary (SCHEMA, "Node representation" / "GUI
surfaces").

Lives in ``base`` (not ``models``) so that an :class:`~_pva.base.
engines.abc.Engine` -- which sits in ``base/engines/`` -- can build a
:class:`PayloadSummary` directly (``Engine.summary()``, e.g.
:meth:`~_pva.base.engines.fileset.FileSetEngine.summary`) without a
``models`` -> ``base`` reverse dependency.  ``models/payload.py``
re-exports both names unchanged, so every existing import path
(``from _pva.models.payload import PayloadSummary``, etc.) still
works.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["ComponentSummary", "PayloadSummary"]


@dataclass(frozen=True)
class ComponentSummary:
    """One addressable component of a dataset (or generator handle)
    payload.

    Parameters
    ----------
    name : str
        The exact ``components()`` vocabulary name -- component drag
        edges key on it.
    role : str
        ``'value'`` | ``'scale'`` | ``'points'`` | ``'file'`` (a
        directory-backed generator's one dot per quantity).
    shape : tuple of int
        The component's array shape.
    dtype : str
        The component's dtype, stringified.
    unit : str
        The component's unit, stringified; ``""`` for dimensionless,
        ``"mixed"`` for a stack's ``'points'`` bundle whose (r, t, p)
        units are not mutually convertible. The individual
        ``points_r`` / ``points_t`` / ``points_p`` entries always
        carry their own real unit, even when the bundle reports
        ``"mixed"``.
    caption : str, optional
        A pre-composed caption overriding the default ``"<shape> ·
        <unit>"`` rendering (``views/canvas/node_item.py``'s
        ``_component_caption``) -- e.g. a fileset quantity dot's own
        pattern-derived text, which carries no shape/unit at all.
        ``None`` (the default) falls back to the shape/unit rendering.
    """

    name: str
    role: str
    shape: tuple[int, ...]
    dtype: str
    unit: str
    caption: str | None = None


@dataclass(frozen=True)
class PayloadSummary:
    """A cheap, display-ready description of one payload.

    Parameters
    ----------
    kind : str
        ``'grid'`` | ``'stack'`` | ``'fieldlines'`` | ``'surface'`` |
        ``'mesh'`` | ``'array'`` | ``'number'`` | ``'time'`` (a
        `~_pva.base.primitives.TimeStamp`) | ``'fileset'`` (a
        directory-backed generator handle) | any other
        ``Engine.subtype`` an engine's own :meth:`~_pva.base.engines.
        abc.Engine.summary` chooses to report.
    caption : str
        A one-line summary (e.g. ``"grid · scalar"``,
        ``"fieldlines · 12 lines · 200 points"``,
        ``"surface · 642 pts · 1280 faces"``, ``"array"``,
        ``"files · 24 steps · 3 quantities"``).
    shape, dtype, unit : optional
        Set for primitives (`Array` / `Number`); ``None`` for datasets,
        which carry per-component shape/dtype/unit instead.
    variant : str, optional
        The grid variant (``'mesh'`` | ``'scalar'`` | ``'vector'`` |
        ``'multi'``); ``None`` off grids.
    free_axes : tuple of str, optional
        The grid's non-singular axis names; ``None`` off grids.
    nbytes : int
        Payload memory in bytes.
    components : tuple of ComponentSummary
        Empty for primitives (they have no addressable components).
    """

    kind: str
    caption: str
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    unit: str | None = None
    variant: str | None = None
    free_axes: tuple[str, ...] | None = None
    nbytes: int = 0
    components: tuple[ComponentSummary, ...] = ()
