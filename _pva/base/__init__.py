"""The Qt-free base layer: payloads, datasets, parameters, registries,
the graph, node families, and engines (SCHEMA).

Importing this package registers every concrete node class in
``NODE_REGISTRY`` and every engine in ``ENGINE_REGISTRY`` (a side
effect of importing each concrete node module below), so a bare
``import _pva.base`` is enough to restore sessions or build graphs
programmatically.

This package's own namespace re-exports only a small curated surface —
errors, the graph types, the payload types, the parameter types,
``Settings`` / ``get_settings``, and ``NODE_REGISTRY``.  Everything
else (node classes, the function/engine registries, engine classes) is
reached through its owning submodule (``_pva.base.nodes.leaves``,
``_pva.base.registries``, ``_pva.base.engines.reader``, ...) — no
production code imports a node class from this package, and importing
the concrete node modules for their registration side effect must
*not* rebind their names here: doing so would shadow the payload
modules of the same name (``_pva.base.primitives`` is the payload
module `Array`/`FileRef`/`Number` live in; the *node* module of the
same name is `_pva.base.nodes.primitives`).
"""

from __future__ import annotations

from .errors import (
    AlignmentError,
    EngineError,
    EvaluationError,
    PvaError,
    SessionError,
    TopologyError,
    ValidationError,
)
from .settings import (
    NAMESPACE_LABELS,
    SETTING_SPECS,
    Settings,
    SettingKind,
    SettingSpec,
    get_settings,
    load_user_settings,
)
from .params import ParamKind, Parameter, ParameterSet
from .primitives import Array, FileRef, Number, TimeStamp
from .dataset import FieldLines, GridDataset, StackDataset, SurfaceDataset, VolumeDataset
from .mesh import MeshDataset
from .registries import NODE_REGISTRY
from .graph import DataEdge, Graph, PassResult
from .groups import BoundaryPorts, Group, boundary_ports, port_label
from .macros import Macro, MacroAction
from .notes import Note, NoteHost, NoteHostKind

# Registry population: importing each concrete node module registers its
# node classes in NODE_REGISTRY (via the `register_node` decorator) as an
# import side effect.  The module objects are deliberately *not* bound to
# a name in this namespace (see the module docstring) -- these imports
# are for the side effect only; no noqa needed, pyproject's per-file-
# ignores already exempts every __init__.py from F401.
from .nodes import accumulator as _accumulator
from .nodes import constructors as _constructors
from .nodes import fields as _fields
from .nodes import flow_along_lines as _flow_along_lines
from .nodes import functions as _functions
from .nodes import generators as _generators
from .nodes import holders as _holders
from .nodes import leaves as _leaves
from .nodes import materializers as _materializers
from .nodes import plotter as _plotter
from .nodes import primitives as _node_primitives
from .nodes import readers as _readers
from .nodes import shapes as _shapes
from .nodes import snapshot as _snapshot
from .nodes import sonification as _sonification

__all__ = [
    "AlignmentError",
    "EngineError",
    "EvaluationError",
    "PvaError",
    "SessionError",
    "TopologyError",
    "ValidationError",
    "Settings",
    "get_settings",
    "load_user_settings",
    "SettingKind",
    "SettingSpec",
    "NAMESPACE_LABELS",
    "SETTING_SPECS",
    "ParamKind",
    "Parameter",
    "ParameterSet",
    "Array",
    "FileRef",
    "Number",
    "TimeStamp",
    "FieldLines",
    "GridDataset",
    "StackDataset",
    "SurfaceDataset",
    "VolumeDataset",
    "MeshDataset",
    "NODE_REGISTRY",
    "DataEdge",
    "Graph",
    "PassResult",
    "Group",
    "BoundaryPorts",
    "boundary_ports",
    "port_label",
    "Note",
    "NoteHost",
    "NoteHostKind",
    "Macro",
    "MacroAction",
]
