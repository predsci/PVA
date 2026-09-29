"""Generic keyed registry: registries over branching.

Node types, functions, engines, and icons all register declaratively in a
``Registry``; adding an entry touches no dispatch code.
"""

from __future__ import annotations

from collections.abc import ItemsView, Iterator, KeysView, ValuesView


class Registry[K, V]:
    """An insertion-ordered, write-once keyed collection.

    Parameters
    ----------
    name : str
        Display name used in error messages.
    """

    __slots__ = ("_name", "_items")

    def __init__(self, name: str) -> None:
        self._name = name
        self._items: dict[K, V] = {}

    @property
    def name(self) -> str:
        return self._name

    def register(self, key: K, value: V) -> V:
        """Register ``value`` under ``key``; duplicate keys are an error."""
        if key in self._items:
            raise ValueError(f"{self._name}: duplicate key {key!r}")
        self._items[key] = value
        return value

    def get(self, key: K) -> V:
        try:
            return self._items[key]
        except KeyError:
            raise KeyError(f"{self._name}: unknown key {key!r}") from None

    def __contains__(self, key: object) -> bool:
        return key in self._items

    def __iter__(self) -> Iterator[K]:
        return iter(self._items)

    def __len__(self) -> int:
        return len(self._items)

    def keys(self) -> KeysView[K]:
        return self._items.keys()

    def values(self) -> ValuesView[V]:
        return self._items.values()

    def items(self) -> ItemsView[K, V]:
        return self._items.items()
