"""Declarative registries: node types, functions, engines.

Registries over branching (SCHEMA, "Project layout and coding
practices"): node classes, numpy functions (with their unit policies),
and engine classes register declaratively; adding an entry touches no
dispatch code.

- :data:`NODE_REGISTRY` maps type name -> :class:`NodeSpec`
  (:func:`register_node` class decorator).
- :data:`FUNC_REGISTRY` maps function name -> :class:`FuncSpec`.  The
  machinery only lives here — ``base.nodes.functions.registry_entries``
  populates the entries at import time.
- :data:`ENGINE_REGISTRY` maps engine name -> Engine subclass
  (:func:`register_engine` class decorator).

The standard unit policies for the function registry are module
callables: each maps a tuple of input units to the output unit.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

import astropy.units as u

from ..utils.registry import Registry
from .engines.abc import Engine
from .errors import ValidationError
from .features import feature_enabled
from .nodes.abc import Node

__all__ = [
    "FAMILIES",
    "NodeSpec",
    "NODE_REGISTRY",
    "register_node",
    "hidden_types",
    "UnitPolicy",
    "preserve",
    "dimensionless",
    "angle_to_dimensionless",
    "derive_multiply",
    "derive_divide",
    "derive_power",
    "derive_sqrt",
    "reciprocal",
    "FuncSpec",
    "FUNC_REGISTRY",
    "ENGINE_REGISTRY",
    "register_engine",
]

#: The node families of the Nodes-menu tree (SCHEMA, "GUI surfaces").
FAMILIES: tuple[str, ...] = (
    "primitives",
    "datasets",
    "generators",
    "materializers",
    "functions",
    "leaves",
    "plotter",
)


# ---------------------------------------------------------------------------
# Node registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class NodeSpec:
    """One registered node type.

    Parameters
    ----------
    cls : type
        The `Node` subclass.
    family : str
        One of :data:`FAMILIES`.
    icon : str
        The qtawesome-style icon key (e.g. ``'mdi.file-outline'``).
    menu_path : tuple of str
        The Nodes-menu tree path (e.g. ``('Functions', 'Binary Functions')``).
    feature : str, optional
        The :mod:`~_pva.base.features` switch gating where the type is
        offered to the user; ``None`` (the default) is always offered.
        A gated type stays registered, so sessions containing it load
        whatever the switch says.
    """

    cls: type[Node]
    family: str
    icon: str
    menu_path: tuple[str, ...]
    feature: str | None = None

    def __post_init__(self) -> None:
        if not (isinstance(self.cls, type) and issubclass(self.cls, Node)):
            raise ValidationError(
                f"NodeSpec.cls must be a Node subclass; got {self.cls!r}"
            )
        if self.family not in FAMILIES:
            raise ValidationError(
                f"unknown family {self.family!r}; expected one of {FAMILIES}"
            )
        object.__setattr__(self, "menu_path", tuple(self.menu_path))


#: Type name -> NodeSpec.
NODE_REGISTRY: Registry[str, NodeSpec] = Registry("NODE_REGISTRY")

_N = TypeVar("_N", bound=type[Node])


def register_node(
    *,
    family: str,
    icon: str,
    menu_path: Sequence[str],
    name: str | None = None,
    feature: str | None = None,
) -> Callable[[_N], _N]:
    """Class decorator registering a Node subclass in :data:`NODE_REGISTRY`.

    Also sets ``cls.type_name`` to the registration key.

    Parameters
    ----------
    family : str
        One of :data:`FAMILIES`.
    icon : str
        The qtawesome-style icon key.
    menu_path : sequence of str
        The Nodes-menu tree path.
    name : str, optional
        The type name to register under; defaults to the class name.
    feature : str, optional
        The feature switch gating where the type is offered (see
        :attr:`NodeSpec.feature`).

    Raises
    ------
    ValidationError
        On an unknown family or a non-Node class.
    ValueError
        On a duplicate type name.
    """

    def _register(cls: _N) -> _N:
        type_name = name if name is not None else cls.__name__
        NODE_REGISTRY.register(
            type_name, NodeSpec(cls, family, icon, tuple(menu_path), feature)
        )
        cls.type_name = type_name
        return cls

    return _register


def hidden_types(type_names: Iterable[str]) -> tuple[str, ...]:
    """The registered names among ``type_names`` whose feature is off.

    Parameters
    ----------
    type_names : iterable of str
        Node type names, e.g. those a template or session file uses.

    Returns
    -------
    tuple of str
        The names whose :attr:`NodeSpec.feature` is disabled, in input
        order.  Unregistered names are ignored (the loader reports
        those separately).
    """
    return tuple(
        name
        for name in type_names
        if name in NODE_REGISTRY
        and not feature_enabled(NODE_REGISTRY.get(name).feature)
    )


# ---------------------------------------------------------------------------
# Unit policies
# ---------------------------------------------------------------------------

#: A unit policy: (input units tuple) -> output unit.
type UnitPolicy = Callable[[tuple[Any, ...]], u.UnitBase]


def preserve(units: tuple[Any, ...]) -> u.UnitBase:
    """Unit-preserving ops (rounding, negative, extrema): the first
    input's unit passes through."""
    return u.Unit(units[0])


def dimensionless(units: tuple[Any, ...]) -> u.UnitBase:
    """Dimensionless-out ops (exp/log family, sign): output is bare."""
    return u.dimensionless_unscaled


#: Angle-in ops (sin, cos, tan, ...): dimensionless out -- identical to
#: :func:`dimensionless`, named separately at the registration call
#: sites for readability (base B-cleanup: was a byte-for-byte copy).
angle_to_dimensionless = dimensionless


def derive_multiply(units: tuple[Any, ...]) -> u.UnitBase:
    """multiply: the product of the two input units (m, s -> m s)."""
    return u.Unit(units[0]) * u.Unit(units[1])


def derive_divide(units: tuple[Any, ...]) -> u.UnitBase:
    """divide: the quotient of the two input units (m, s -> m / s)."""
    return u.Unit(units[0]) / u.Unit(units[1])


def derive_power(units: tuple[Any, int | float]) -> u.UnitBase:
    """power: ``units`` is ``(base_unit, exponent)`` -- unlike every
    other two-argument policy here, the second element is a bare,
    dimensionless *number*, not a second unit (``(m, 2) -> m2``); its
    own signature documents that shape rather than reusing
    :data:`UnitPolicy`'s generic ``tuple[Any, ...]``.
    """
    base, exponent = units
    return u.Unit(base) ** exponent


def derive_sqrt(units: tuple[Any, ...]) -> u.UnitBase:
    """sqrt: the input unit to the one-half power (m2 -> m)."""
    return u.Unit(units[0]) ** 0.5


def reciprocal(units: tuple[Any, ...]) -> u.UnitBase:
    """reciprocal: the inverse of the input unit (s -> 1 / s)."""
    return u.Unit(units[0]) ** -1


# ---------------------------------------------------------------------------
# Function registry
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FuncSpec:
    """One registered function: the numpy callable plus its policies.

    Parameters
    ----------
    name : str
        The function name — the key a Function node's per-type hook
        (one registered node type per function) looks up in
        :data:`FUNC_REGISTRY`.
    func : callable
        The numpy callable (ufunc or app-defined).
    arity : int
        1 (Unary Functions, unary Conditionals/Calculus) or 2 (Binary
        Functions, comparisons).
    unit_policy : callable
        ``(input units tuple) -> output unit`` — one of the module
        policies or a custom callable.
    nan_variant : callable, optional
        The nan-safe sibling (``nansum`` for ``sum``), selected by the
        node's nan-safe BOOL parameter.
    """

    name: str
    func: Callable[..., Any]
    arity: int
    unit_policy: UnitPolicy
    nan_variant: Callable[..., Any] | None = None

    def __post_init__(self) -> None:
        if not callable(self.func):
            raise ValidationError(f"FuncSpec {self.name!r}: func must be callable")
        if self.arity not in (1, 2):
            raise ValidationError(
                f"FuncSpec {self.name!r}: arity must be 1 or 2; got {self.arity!r}"
            )
        if not callable(self.unit_policy):
            raise ValidationError(
                f"FuncSpec {self.name!r}: unit_policy must be callable"
            )
        if self.nan_variant is not None and not callable(self.nan_variant):
            raise ValidationError(
                f"FuncSpec {self.name!r}: nan_variant must be callable"
            )


#: Function name -> FuncSpec.  Populated by
#: ``base.nodes.functions.registry_entries``, not here.
FUNC_REGISTRY: Registry[str, FuncSpec] = Registry("FUNC_REGISTRY")


# ---------------------------------------------------------------------------
# Engine registry
# ---------------------------------------------------------------------------

#: Engine name -> Engine subclass.
ENGINE_REGISTRY: Registry[str, type[Engine]] = Registry("ENGINE_REGISTRY")

_E = TypeVar("_E", bound=type[Engine])


def register_engine(name: str | None = None) -> Callable[[_E], _E]:
    """Class decorator registering an Engine subclass in
    :data:`ENGINE_REGISTRY`.

    Parameters
    ----------
    name : str, optional
        The key to register under; defaults to the class name.

    Raises
    ------
    ValidationError
        If the decorated class is not an Engine subclass.
    ValueError
        On a duplicate name.
    """

    def _register(cls: _E) -> _E:
        if not (isinstance(cls, type) and issubclass(cls, Engine)):
            raise ValidationError(f"register_engine: {cls!r} is not an Engine subclass")
        ENGINE_REGISTRY.register(name if name is not None else cls.__name__, cls)
        return cls

    return _register
