"""The Snapshot node (deep copy) and the generic node-state codec.

SCHEMA (Copying): a **deep copy** captures the selected node's computed
payload into a Snapshot — a disconnected, self-contained dataset node.
The payload is the node's identity (there are no inputs and no
parameters to re-derive it from), so Snapshot is the first adopter of
the generic ``Node.persistent_state()`` session-sidecar hook (SCHEMA §
Session file) — the one deliberate exception to "sessions store no
payloads" (Rule 7). ``save_payload`` / ``load_payload`` are that hook's
codec: a single payload (Snapshot's case) or a ``list`` of them (an
Accumulator's entries, ``base/nodes/accumulator.py``) round-trips
through one ``.npz`` sidecar next to the ``.pyv`` file, referenced
relatively so a session and its sidecars move as a bundle.

Snapshots are never added from the Nodes menu (their constructor requires
a payload); they come into existence only through the Deep Copy action.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from astropy import units as u

from ...utils.typing import PathLike
from ..audio import AudioSignal
from ..dataset import (
    FieldLines,
    GridDataset,
    StackDataset,
    SurfaceDataset,
    VolumeDataset,
)
from ..errors import SessionError, ValidationError
from ..mesh import MeshDataset
from ..primitives import Array, Number
from ..registries import register_node
from .abc import Kind, Node, kind_of

__all__ = ["SnapshotNode", "save_payload", "load_payload"]

#: Payload classes a Snapshot may hold (dataset / array / number — an
#: engine handle or file reference is not data). ``SurfaceDataset`` is
#: a ``StackDataset`` subclass, so it is already covered here.
#: ``VolumeDataset`` is its own dataclass (not a ``GridDataset``
#: subclass — it never carries spherical scales), so it is listed
#: explicitly: a copy/Deep Copy of a Volume Patch's output must work.
_SNAPSHOT_TYPES = (
    Array,
    Number,
    GridDataset,
    StackDataset,
    VolumeDataset,
    MeshDataset,
    AudioSignal,
)


@register_node(
    family="datasets",
    icon="mdi.camera",
    menu_path=(),
    name="Snapshot",
)
class SnapshotNode(Node):
    """A disconnected node holding a deep-copied payload.

    ``[] -> dataset | primitive`` — the payload captured at deep-copy
    time *is* the node: no inputs, no parameters, cache pinned
    ``'always'``, and ``evaluate`` simply returns the stored payload.
    Feeds Functions and Leaves like any other dataset/primitive source.

    Parameters
    ----------
    payload : Array, Number, GridDataset, StackDataset, FieldLines,
        SurfaceDataset, VolumeDataset, or MeshDataset
        The captured payload.
    title : str, optional
        Display title (the deep-copy action sets ``<source> snapshot``).

    Raises
    ------
    ValidationError
        If ``payload`` is not a snapshot-able payload type.
    """

    __slots__ = ("_payload",)

    #: Pinned cache policy: the captured payload *is* the node.
    cache_policy_pinned: ClassVar[str | None] = "always"

    def __init__(self, payload: object, title: str | None = None) -> None:
        if not isinstance(payload, _SNAPSHOT_TYPES):
            raise ValidationError(
                "a Snapshot holds a dataset or primitive payload; got "
                f"{type(payload).__name__}"
            )
        self._payload = payload
        super().__init__(title)
        self.store_cache(payload)
        self.mark_clean()

    @property
    def payload(self) -> object:
        """The captured payload."""
        return self._payload

    def output_kind(self) -> Kind:
        return kind_of(self._payload)

    def evaluate(self, inputs: dict[str, object]) -> object:
        """Return the captured payload (nothing to compute)."""
        return self._payload

    # -- persistent state (the generic session sidecar, base/session.py) --

    def persistent_state(self) -> object:
        """The captured payload -- a Snapshot's session-saved state
        (SCHEMA, Copying: the one deliberate exception to "sessions
        store no payloads")."""
        return self._payload

    @classmethod
    def from_state(cls, state: object) -> SnapshotNode:
        """Reconstruct from a saved payload.

        Overrides the default ``cls()`` + ``restore_state`` pathway:
        the constructor *requires* the payload, so there is no bare
        ``cls()`` to restore state onto.
        """
        return cls(state)


# ---------------------------------------------------------------------------
# Payload persistence (the session sidecar)
# ---------------------------------------------------------------------------


def _quantity_entry(
    arrays: dict[str, np.ndarray], key: str, q: u.Quantity
) -> dict[str, str]:
    """Store one Quantity's array under ``key``; return its meta entry."""
    arrays[key] = np.asarray(q.value)
    return {"key": key, "unit": str(q.unit)}


def _mesh_sidecar_path(target: Path, index: int | None) -> Path:
    """The ``.vtk`` sidecar path for a mesh payload next to the
    ``.npz`` at ``target``: ``<stem>.vtk`` for a single payload,
    ``<stem>_e{index}.vtk`` for list entry ``index``."""
    if index is None:
        return target.with_suffix(".vtk")
    return target.with_name(f"{target.stem}_e{index}.vtk")


def _payload_meta(
    arrays: dict[str, np.ndarray],
    prefix: str,
    payload: object,
    mesh_path: Path | None = None,
) -> dict[str, Any]:
    """One payload's meta entry, its arrays namespaced by ``prefix`` --
    shared by :func:`save_payload`'s single-payload and list forms (a
    list namespaces each entry ``f"e{i}_"`` so their arrays never
    collide in one ``.npz``).

    A `MeshDataset` payload writes its native mesh to ``mesh_path``
    (a ``.vtk`` sidecar next to the ``.npz``) instead of into the
    ``arrays``/``.npz`` payload; ``mesh_path`` is required in that case.
    """
    meta: dict[str, Any] = {"class": type(payload).__name__}
    if isinstance(payload, (Array, Number)):
        meta["data"] = _quantity_entry(arrays, f"{prefix}data", payload.quantity)
    elif isinstance(payload, (GridDataset, StackDataset)):
        meta["scales"] = [
            _quantity_entry(arrays, f"{prefix}{key}", q)
            for key, q in zip(("r", "t", "p"), (payload.r, payload.t, payload.p))
        ]
        meta["values"] = [
            {
                "name": name,
                **_quantity_entry(arrays, f"{prefix}value_{i}", q),
            }
            for i, (name, q) in enumerate(payload.values.items())
        ]
        if isinstance(payload, SurfaceDataset):
            faces_key = f"{prefix}faces"
            arrays[faces_key] = np.asarray(payload.faces)
            meta["faces"] = faces_key
        if isinstance(payload, StackDataset) and payload.time is not None:
            meta["time"] = _quantity_entry(arrays, f"{prefix}time", payload.time)
    elif isinstance(payload, AudioSignal):
        arrays[f"{prefix}samples"] = payload.samples
        meta["sample_rate"] = payload.sample_rate
        meta["voices"] = list(payload.voices)
        meta["samples"] = f"{prefix}samples"
    elif isinstance(payload, VolumeDataset):
        meta["origin"] = _quantity_entry(arrays, f"{prefix}origin", payload.origin)
        meta["spacing"] = _quantity_entry(arrays, f"{prefix}spacing", payload.spacing)
        meta["values"] = [
            {
                "name": name,
                **_quantity_entry(arrays, f"{prefix}value_{i}", q),
            }
            for i, (name, q) in enumerate(payload.values.items())
        ]
    elif isinstance(payload, MeshDataset):
        assert mesh_path is not None  # always given by save_payload
        payload.mesh.save(str(mesh_path), binary=True)
        meta["mesh"] = {
            "path": mesh_path.name,
            "vtk_type": type(payload.mesh).__name__,
            "units": {name: str(unit) for name, unit in payload.units.items()},
        }
    else:
        raise SessionError(
            f"cannot save a state payload of type {type(payload).__name__}"
        )
    return meta


def save_payload(path: PathLike, payload: object) -> Path:
    """Write one node's :meth:`~_pva.base.nodes.abc.Node.
    persistent_state` (or a Snapshot's payload) as an ``.npz`` file.

    ``payload`` is either a single payload (Array / Number / GridDataset
    / StackDataset / FieldLines / SurfaceDataset / VolumeDataset /
    MeshDataset -- a Snapshot's state) or a ``list`` of them (an Accumulator's entries,
    meta key ``"entries"``).  The file holds the raw arrays plus a
    ``meta`` JSON string naming the payload class(es), the value-array
    names, and every component's unit — enough for :func:`load_payload`
    to reconstruct the payload(s) exactly (dtypes preserved by npz). A
    `MeshDataset` writes its native mesh to a ``.vtk`` sidecar next to
    the ``.npz`` (:func:`_mesh_sidecar_path`) instead of into the npz
    arrays.

    Raises
    ------
    SessionError
        On an unsupported payload type or a write failure.
    """
    arrays: dict[str, np.ndarray] = {}
    target = Path(path)
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(payload, list):
            meta: dict[str, Any] = {
                "entries": [
                    _payload_meta(
                        arrays,
                        f"e{i}_",
                        item,
                        _mesh_sidecar_path(target, i)
                        if isinstance(item, MeshDataset)
                        else None,
                    )
                    for i, item in enumerate(payload)
                ]
            }
        else:
            meta = _payload_meta(
                arrays,
                "",
                payload,
                _mesh_sidecar_path(target, None)
                if isinstance(payload, MeshDataset)
                else None,
            )
        with open(target, "wb") as stream:
            np.savez(stream, meta=np.array(json.dumps(meta)), **arrays)
    except OSError as exc:
        raise SessionError(f"cannot write node state payload {target}: {exc}") from exc
    return target


def _read_quantity(data: Any, entry: dict[str, str], where: str) -> u.Quantity:
    key, unit = entry["key"], entry["unit"]
    if key not in data:
        raise SessionError(f"{where}: missing array {key!r}")
    try:
        return u.Quantity(data[key], u.Unit(unit), dtype=None, copy=False)
    except Exception as exc:  # noqa: BLE001 -- session boundary
        raise SessionError(f"{where}: cannot restore {key!r}: {exc}") from exc


def _load_mesh(meta: dict[str, Any], where: str, base_dir: Path) -> MeshDataset:
    """Reconstruct a `MeshDataset` from its ``.vtk`` sidecar."""
    mesh_meta = meta.get("mesh")
    if mesh_meta is None:
        raise SessionError(f"{where}: missing mesh metadata")
    mesh_path = base_dir / mesh_meta["path"]
    if not mesh_path.exists():
        raise SessionError(f"{where}: missing mesh sidecar {mesh_path}")
    import pyvista as pv

    mesh = pv.read(str(mesh_path))
    expected_type = mesh_meta.get("vtk_type")
    if expected_type is not None and type(mesh).__name__ != expected_type:
        raise SessionError(
            f"{where}: mesh sidecar {mesh_path} loaded as "
            f"{type(mesh).__name__}; expected {expected_type}"
        )
    units = {
        name: u.Unit(unit_str) for name, unit_str in mesh_meta.get("units", {}).items()
    }
    return MeshDataset(mesh, units)


def _load_one(data: Any, meta: dict[str, Any], where: str, base_dir: Path) -> object:
    """Reconstruct one payload from its meta entry (shared by the
    single-payload and list forms of :func:`load_payload`)."""
    cls_name = meta.get("class")
    if cls_name in ("Array", "Number"):
        q = _read_quantity(data, meta["data"], where)
        return Array(q) if cls_name == "Array" else Number(q)
    if cls_name in (
        "GridDataset",
        "StackDataset",
        "FieldLines",
        "SurfaceDataset",
    ):
        scales = [_read_quantity(data, entry, where) for entry in meta["scales"]]
        values = {
            entry["name"]: _read_quantity(data, entry, where)
            for entry in meta["values"]
        }
        time = None
        if cls_name != "GridDataset" and "time" in meta:
            time = _read_quantity(data, meta["time"], where)
        if cls_name == "SurfaceDataset":
            faces_key = meta.get("faces", "faces")
            if faces_key not in data:
                raise SessionError(f"{where}: missing array {faces_key!r}")
            return SurfaceDataset(*scales, values, faces=data[faces_key], time=time)
        if cls_name == "GridDataset":
            return GridDataset(*scales, values)
        cls = {"StackDataset": StackDataset, "FieldLines": FieldLines}[cls_name]
        return cls(*scales, values, time=time)
    if cls_name == "VolumeDataset":
        origin = _read_quantity(data, meta["origin"], where)
        spacing = _read_quantity(data, meta["spacing"], where)
        values = {
            entry["name"]: _read_quantity(data, entry, where)
            for entry in meta["values"]
        }
        return VolumeDataset(origin, spacing, values)
    if cls_name == "AudioSignal":
        key = meta.get("samples", "samples")
        if key not in data:
            raise SessionError(f"{where}: missing array {key!r}")
        return AudioSignal(
            data[key], int(meta["sample_rate"]), tuple(meta.get("voices", ()))
        )
    if cls_name == "MeshDataset":
        return _load_mesh(meta, where, base_dir)
    raise SessionError(f"{where}: unknown payload class {cls_name!r}")


def load_payload(path: PathLike) -> object:
    """Read one node's state written by :func:`save_payload`.

    Returns a single payload, or a ``list`` of them when the file was
    written from a list (an Accumulator's entries).  A `MeshDataset`
    entry is read back from its ``.vtk`` sidecar, resolved relative to
    ``path``'s own directory (so a session and its sidecars move as a
    bundle).

    Raises
    ------
    SessionError
        On a missing/unreadable file or a malformed payload.
    """
    source = Path(path)
    try:
        with np.load(source, allow_pickle=False) as data:
            meta = json.loads(str(data["meta"]))
            where = f"node state payload {source}"
            base_dir = source.parent
            if "entries" in meta:
                return [
                    _load_one(data, entry, where, base_dir) for entry in meta["entries"]
                ]
            return _load_one(data, meta, where, base_dir)
    except SessionError:
        raise
    except OSError as exc:
        raise SessionError(f"cannot read node state payload {source}: {exc}") from exc
    except Exception as exc:  # noqa: BLE001 -- session boundary
        raise SessionError(f"node state payload {source} is malformed: {exc}") from exc
