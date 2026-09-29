"""Tests for the utils layer: Registry and typing aliases."""

import pytest

from _pva.utils.registry import Registry


def test_register_and_get():
    reg: Registry[str, int] = Registry("numbers")
    assert reg.register("one", 1) == 1
    assert reg.get("one") == 1
    assert "one" in reg
    assert len(reg) == 1


def test_duplicate_key_rejected():
    reg: Registry[str, int] = Registry("numbers")
    reg.register("one", 1)
    with pytest.raises(ValueError, match="numbers: duplicate key 'one'"):
        reg.register("one", 2)


def test_unknown_key_named_in_error():
    reg: Registry[str, int] = Registry("numbers")
    with pytest.raises(KeyError, match="numbers: unknown key 'two'"):
        reg.get("two")


def test_insertion_order_and_views():
    reg: Registry[str, int] = Registry("numbers")
    reg.register("b", 2)
    reg.register("a", 1)
    assert list(reg) == ["b", "a"]
    assert list(reg.keys()) == ["b", "a"]
    assert list(reg.values()) == [2, 1]
    assert list(reg.items()) == [("b", 2), ("a", 1)]


def test_typing_aliases_importable():
    from _pva.utils.typing import PathLike, PlainData  # noqa: F401
