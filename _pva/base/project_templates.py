"""Project templates: full sessions (``.pyv``) offered from File ▸ New
from Template ▸ (SCHEMA, "GUI surfaces").

A project template is nothing more than an ordinary session file living
under a shipped (:func:`stock_project_templates`) or user
(:func:`user_project_templates`) folder tree -- picking one is exactly
:meth:`~_pva.controllers.session.SessionController.load` with
``untitled=True``, no separate file format or loader.  This module's
only job is discovery: :func:`scan_project_tree` walks a root into a
:class:`~_pva.base.templates.TemplateTree` (the same dataclass the
``.pyvt`` groups tree uses), a subfolder becoming a Stock ▸ / Saved ▸
submenu (title = folder name verbatim) and a ``.pyv`` file becoming an
entry labeled by its own filename stem -- unlike a group's entry label
(its inner ``name`` field), nothing here ever opens a file: the folder
tree itself is the whole contract, and a malformed or refuse-newer
``.pyv`` only surfaces when the user actually picks it (``session.load``
already reports load failures to the terminal pane the ordinary way).
"""

from __future__ import annotations

import importlib.resources
from pathlib import Path

from ..utils.typing import PathLike
from .paths import templates_dir
from .session import EXTENSION
from .templates import TemplateTree, template_offered

__all__ = [
    "scan_project_tree",
    "stock_project_templates",
    "user_project_templates",
]


def scan_project_tree(root: PathLike, *, offered_only: bool = False) -> TemplateTree:
    """Recursively scan ``root`` into a :class:`~_pva.base.templates.
    TemplateTree` of ``.pyv`` project templates.

    Hidden names (a leading ``.``) and ``__pycache__`` are skipped;
    only ``.pyv`` files become entries, labeled by their own filename
    stem (never opened -- unlike :func:`~_pva.base.templates.
    scan_template_tree`'s ``.pyvt`` groups, whose entry label is the
    file's inner ``name``) unless ``offered_only`` is set, which opens
    each to leave out a file using a node type of a disabled feature
    (:func:`~_pva.base.templates.template_offered`).  A missing ``root``
    returns an empty tree (never an error -- nothing has been saved/
    shipped there yet).
    """
    directory = Path(root)
    if not directory.is_dir():
        return TemplateTree()
    folders: list[tuple[str, TemplateTree]] = []
    entries: list[tuple[str, Path]] = []
    for entry in directory.iterdir():
        if entry.name.startswith(".") or entry.name == "__pycache__":
            continue
        if entry.is_dir():
            folders.append(
                (entry.name, scan_project_tree(entry, offered_only=offered_only))
            )
        elif entry.suffix == EXTENSION:
            if offered_only and not template_offered(entry):
                continue
            entries.append((entry.stem, entry))
    folders.sort(key=lambda item: item[0])
    entries.sort(key=lambda item: item[0])
    return TemplateTree(folders=tuple(folders), entries=tuple(entries))


def stock_project_templates() -> TemplateTree:
    """Stock project templates shipped under
    ``_pva/base/stock_templates/``, as a nested
    :class:`~_pva.base.templates.TemplateTree`.

    Located via :mod:`importlib.resources`, the same way
    :func:`~_pva.base.templates.stock_groups` locates the ``.pyvt``
    groups tree.  Templates using a node type of a disabled feature are
    left out.
    """
    root = importlib.resources.files("_pva.base") / "stock_templates"
    if not root.is_dir():
        return TemplateTree()
    return scan_project_tree(Path(str(root)), offered_only=True)


def user_project_templates(directory: PathLike | None = None) -> TemplateTree:
    """User-saved project templates under ``directory`` (default
    :func:`~_pva.base.paths.templates_dir`), as a nested
    :class:`~_pva.base.templates.TemplateTree` -- a subfolder becomes a
    Saved ▸ submenu.

    A missing directory returns an empty tree (never an error --
    nothing has been saved there yet).
    """
    root = Path(directory) if directory is not None else templates_dir()
    return scan_project_tree(root)
