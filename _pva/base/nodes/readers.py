"""Reader nodes: primitives holding the file path.

SCHEMA (Generators > Reader): a Reader is a **root generator**
(``[] -> generator(reader)``, no input ports -- like :class:`~.generators.
SpacecraftNode`): the file path itself is now the reader's own
identity-defining state (the ``source``/``path``/``dataset``/``file``
parameters this module's :class:`_FileSourceMixin` declares -- the
former ``FileNode`` primitive's whole surface, folded in), not a
separate upstream node's payload delivered over a port.  Every one of
the ten registered types below shares that mixin plus the common
``_DirectoryReaderMixin``/``_ReaderNodeBase``/``_TableNodeBase``
machinery and fixes its own engine configuration:

- **MAS File** / **POT3D File** -- ``model='mas'``/``'pot3d'``, the
  model-aware :class:`~_pva.base.engines.reader.ReaderEngine` path
  (mesh staggering, native units); ``variable`` offers the model's
  known quantities.  Blank ``variable`` / ``unit`` / ``mesh`` fields
  show what the reader resolved (the quantity inferred from the
  filename, the model's unit, the file's mesh staggering) as their
  derived default; psi_io still decides at read time.
  MAS File alone also offers ``psi-data-utils-run``: a directory set
  over a psi-data-utils run's cache folder -- ``dataset`` picks the
  run, ``quantities`` lists its catalog variables, and missing files
  are fetched on evaluate.
- Every directory-capable reader also offers ``cache``: the directory
  group's rows over the export cache folder (``data.export_directory``,
  or the exports folder under the PVA home), so files an exporter
  writes there are read back by the same graph.
- **Custom 3D File** -- the full interpretation surface: mas
  mode (PsiData, ``model='custom'``) when ``scales == 'attached'`` and
  ``mesh`` is set, else the generic raw backend (any other
  ``scales``/blank ``mesh`` combination) -- see
  :class:`~_pva.base.engines.reader.ReaderEngine`'s own docstring for
  what every kwarg means.
- **Map File** / **LongLat File** -- fixed 2-D interpretations (a MAS
  ``(theta, phi)`` map; a generic longitude/latitude map converted to
  native radians) with only ``unit`` (and, for LongLat, ``order`` /
  ``axes``) left open.
- **HDF 1D File** -- a single named coordinate axis (``r``/``t``/``p``)
  off a generic raw HDF file (SCHEMA: the historical "HDF Reader"
  stock template's `Examples/rscale` case).
- **Table HDF** / **Table CSV** / **Table DAT** -- a flat point table
  (:class:`~_pva.base.engines.table.TableEngine`), no HDF grid
  involved at all; the Read node accepts ``method='all'`` only for
  these.
- **Geometry File** -- one or more N-D HDF datasets sharing a point
  layout (:class:`~_pva.base.engines.geometry_file.GeometryEngine`):
  a chosen ``geometry`` dataset's length-3 axis names the point
  coordinates (``components``, a permutation of ``r,t,p`` or
  ``x,y,z``); rank 2 yields a point stack, rank 3 a
  :class:`~_pva.base.dataset.FieldLines`. Also windowless, like the
  Table readers.

Every one of the ten also offers a ``directory`` source (SCHEMA,
"directory sets"): a pattern-matched set of on-disk sequences, read one
sequence at a time: the reader's ``time_mode`` / ``time_index`` /
``time`` / ``time_value`` rows choose the sequence it emits (By
Sequence, By Date, or By Time).  The Table and
Geometry readers carry no per-quantity override the way the HDF forms
do (their own ``variable``/``unit``/``mesh`` fields per entry) -- each
configured quantity there just names a distinct pattern-var file, and
every sequence is read as one whole file (Read's ``method`` still
accepts ``'all'`` only).

The other HDF readers show ``dimensionless`` as the derived default of
a blank ``unit`` until a built engine reports otherwise.

Every reader parameter except the step rows (``time_mode``,
``time_index``, ``time``, ``time_value``) is identity-defining (module
docstring, generators.py): an edit reinitializes the underlying engine
(:meth:`GeneratorNode.mark_identity_dirty`) and reruns every downstream
Read node on the next demand.
"""

from __future__ import annotations

import os
from collections.abc import Iterable
from typing import Any, ClassVar

import astropy.units as u
import psi_io
import psi_io.models as _psi_models

from ..datafiles import catalog, data_directory, fetch_datafile
from ..engines.abc import Engine
from ..engines.fileset import DirectorySpec, FileSetEngine, scan_quantities
from ..engines.geometry_file import ANGLE_UNITS, GeometryEngine
from ..engines.reader import DIMENSIONLESS_TEXT, ReaderEngine
from ..engines.table import TABLE_FORMATS, TIME_UNITS, TableEngine
from ..errors import EvaluationError, ValidationError
from ..params import ParamKind, Parameter, ParameterSet
from ..paths import canonical_path
from ..primitives import FileRef
from ..psi_export import export_directory
from ..quantity import to_unit
from ..registries import register_node
from ..settings import get_settings
from ..timeaxis import (
    TimeSpec,
    TimeStepNote,
    select_sequence,
    set_time_param_domains,
    step_note,
)
from ..usedfiles import engine_files
from .abc import GeneratorNode, Kind, Port, _param_port_kinds

__all__ = [
    "MAS_VARIABLES",
    "POT3D_VARIABLES",
    "MASFileNode",
    "POT3DFileNode",
    "Custom3DFileNode",
    "MapFileNode",
    "LongLatFileNode",
    "HDF1DFileNode",
    "TableHDFNode",
    "TableCSVNode",
    "TableDATNode",
    "GeometryFileNode",
]

#: The MAS / POT3D quantity names psi_io knows how to read -- there is
#: no public "list of names" getter, only a per-name properties lookup
#: (:func:`psi_io.get_mas_quantity_properties` /
#: :func:`psi_io.get_pot3d_quantity_properties`), so the keys are read
#: once off psi_io's private per-model mapping.  The loop right below
#: is a cheap (~22 calls) startup assertion that every key still
#: resolves through the public getter -- a psi_io upgrade that renames
#: or drops one fails loudly here instead of silently shrinking the
#: Variable dropdown.
MAS_VARIABLES: tuple[str, ...] = tuple(_psi_models._MAS_QUANTITY_PROPS_MAPPING)
POT3D_VARIABLES: tuple[str, ...] = tuple(_psi_models._POT3D_QUANTITY_PROPS_MAPPING)
for _variable in MAS_VARIABLES:
    psi_io.get_mas_quantity_properties(_variable)
for _variable in POT3D_VARIABLES:
    psi_io.get_pot3d_quantity_properties(_variable)
del _variable

_READER_MENU: tuple[str, str] = ("Generators", "Reader")


# ---------------------------------------------------------------------------
# Shared file-source surface (folded-in File primitive)
# ---------------------------------------------------------------------------


class _FileSourceMixin:
    """The former ``FileNode`` primitive's whole surface, as a mixin
    every reader node folds in (module docstring): ``source`` picks
    between a hand-typed ``path``, a ``psi-data-utils`` ``dataset``/
    ``file`` picker pair, or (``_DIRECTORY_SOURCE``-gated) a
    pattern-matched directory of on-disk sequences -- a typed folder
    (``directory``) or the export cache folder (``cache``) -- or
    (``_PSI_RUN_SOURCE``-gated) a directory set over a psi-data-utils
    run's cache folder; :meth:`resolve_file` is the ``FileNode.
    evaluate`` body, returning the resolved
    :class:`~_pva.base.primitives.FileRef` instead of yielding one as a
    separate node's payload, and :meth:`resolve_source` is its
    superset (a `FileRef` or a `~_pva.base.engines.fileset.
    DirectorySpec`).  Qt-free; carries no state of its own -- every
    reader holds the resolved reference (either shape) in its own
    ``_source`` slot, declared on :class:`_DirectoryReaderMixin`.
    """

    __slots__ = ()

    #: True admits ``"directory"`` as a ``source`` choice (SCHEMA,
    #: "directory sets"): a pattern-matched set of on-disk sequences,
    #: one addressable dot per quantity, with a sequence -> time axis.
    #: True on every registered reader; a subclass may set this False
    #: to drop the choice.
    _DIRECTORY_SOURCE: ClassVar[bool] = True

    #: True admits ``"psi-data-utils-run"`` as a ``source`` choice: the
    #: directory-set behavior over a psi-data-utils run's cache folder
    #: (``dataset`` picks the run, ``quantities`` its variables, missing
    #: files are fetched on evaluate).  Needs ``_DIRECTORY_SOURCE``;
    #: True on ``MASFileNode`` only.
    _PSI_RUN_SOURCE: ClassVar[bool] = False

    #: The ``t0`` of the psi-data-utils run source (a directory set's
    #: own ``t0`` is blank by default).
    _DEFAULT_T0: ClassVar[str] = "2000-01-01T00:00:00"

    #: The directory group's default filename pattern
    #: (:mod:`~_pva.base.patterns`).
    _DEFAULT_PATTERN: ClassVar[str] = "{var}{seq:03d}.h5"

    #: The reader's own class time unit: ``dt``'s default unit (and a
    #: bare, unit-less ``deltas`` entry's adopted unit) -- MAS/POT3D
    #: forms default to code time (``FNORMT``); every other form
    #: defaults to hours.  Overridden on ``MASFileNode``/
    #: ``POT3DFileNode``.
    _DEFAULT_TIME_UNIT: ClassVar[str] = "h"

    #: ``dt``'s unit CHOICE, in display order (the first entry is also
    #: its default unit -- ``Parameter.unit_choices[0]``).  Overridden
    #: in lockstep with :attr:`_DEFAULT_TIME_UNIT`.
    _DT_UNIT_CHOICES: ClassVar[tuple[str, ...]] = ("h", "s", "min", "d", "FNORMT")

    #: QUANTITIES field name -> the ``ReaderEngine`` kwarg it maps to:
    #: shared across every reader -- only the fields a given
    #: node's own :meth:`_quantity_fields` actually declares are ever
    #: consulted (:meth:`_ReaderNodeBase._build_directory_engine`).
    _FIELD_KWARGS: ClassVar[dict[str, str]] = {
        "quantity": "name",
        "unit": "unit",
        "mesh": "mesh",
    }

    #: QUANTITIES field name -> the shared (single-value) Parameter it
    #: overrides -- used only to hide that shared param in directory
    #: mode (the shared variable/unit/mesh params are hidden).
    #: ``"quantity"`` maps to ``"variable"`` (not
    #: ``"name"`` -- that is the *engine* kwarg, see
    #: :attr:`_FIELD_KWARGS`); every reader's own top-level parameter is
    #: named ``variable``, not ``quantity``.
    _FIELD_TO_SHARED_PARAM: ClassVar[dict[str, str]] = {
        "quantity": "variable",
        "unit": "unit",
        "mesh": "mesh",
    }

    def _quantity_fields(self) -> tuple[Parameter, ...]:
        """The QUANTITIES ``quantities`` param's per-entry card fields:
        one small CHOICE/STR template Parameter
        per editable override -- default a lone ``unit`` STR (Map /
        LongLat); every other reader overrides this."""
        return (
            Parameter("unit", ParamKind.STR, "", label="Unit"),
        )

    def _file_source_params(self) -> tuple[Parameter, ...]:
        cat = catalog()
        choices = ["path", "psi-data-utils"]
        if self._DIRECTORY_SOURCE:
            choices.append("directory")
            choices.append("cache")
        labels = None
        if self._DIRECTORY_SOURCE:
            labels = {"cache": "Cache Directory"}
        if self._DIRECTORY_SOURCE and self._PSI_RUN_SOURCE:
            choices.append("psi-data-utils-run")
            labels["psi-data-utils-run"] = "psi-data-utils (run)"
        entries = [
            Parameter(
                "source",
                ParamKind.CHOICE,
                "path",
                choices=choices,
                choice_labels=labels,
                label="Source",
            ),
            Parameter("path", ParamKind.PATH, ""),
            Parameter(
                "dataset",
                ParamKind.CHOICE,
                None,
                choices=list(cat.datasets) or [""],
                label="Dataset",
            ),
            Parameter("file", ParamKind.CHOICE, None, choices=[""], label="File"),
        ]
        if self._DIRECTORY_SOURCE:
            entries.extend(self._directory_params())
        return tuple(entries)

    #: The step-selection rows every directory-capable reader carries.
    _STEP_PARAM_NAMES: ClassVar[tuple[str, ...]] = (
        "time_mode",
        "time_index",
        "time",
        "time_value",
    )

    def _step_params(self) -> tuple[Parameter, ...]:
        """The rows choosing the one on-disk sequence this reader
        emits: ``time_mode`` picks between the sequence number
        (``time_index``), a date (``time``, nearest file; needs ``t0``)
        and an elapsed time in the reader's time unit (``time_value``,
        nearest file)."""
        return (
            Parameter(
                "time_mode",
                ParamKind.CHOICE,
                "index",
                choices=["index", "value", "elapsed"],
                choice_labels={
                    "index": "By Sequence",
                    "value": "By Date",
                    "elapsed": "By Time",
                },
                label="Time Mode",
            ),
            Parameter(
                "time_index",
                ParamKind.INT,
                None,
                minimum=0,
                step=1,
                label="Sequence",
                port=True,
            ),
            Parameter(
                "time",
                ParamKind.DATETIME,
                "",
                label="Date (nearest file)",
                port=True,
            ),
            Parameter(
                "time_value",
                ParamKind.FLOAT,
                None,
                unit_choices=list(self._DT_UNIT_CHOICES),
                label="Time (nearest file)",
                port=True,
            ),
        )

    def _step_visible(self) -> tuple[str, ...]:
        mode = self.params["time_mode"].value  # type: ignore[attr-defined]
        if mode == "value":
            return ("time_mode", "time")
        if mode == "elapsed":
            return ("time_mode", "time_value")
        return ("time_mode", "time_index")

    def _directory_params(self) -> tuple[Parameter, ...]:
        """The directory group's own params (SCHEMA, "directory
        sets"), in the design-decision-6 declared order: the scanned
        folder, filename pattern, and the sequence -> time axis surface
        first, the addressable ``quantities`` last (right before
        ``target``: freeze/form order follows declaration)."""
        return (
            Parameter("directory", ParamKind.DIRECTORY, "", label="Directory"),
            Parameter(
                "pattern", ParamKind.PATTERN, self._DEFAULT_PATTERN, label="Pattern"
            ),
            Parameter(
                "t0", ParamKind.DATETIME, "", label="t0 (optional)"
            ),
            Parameter(
                "sequence_scale",
                ParamKind.CHOICE,
                "linear",
                choices=["linear", "geometric", "explicit", "table"],
                label="Sequence Scale",
            ),
            Parameter(
                "dt",
                ParamKind.FLOAT,
                1.0,
                minimum=0.0,
                unit_choices=list(self._DT_UNIT_CHOICES),
                label="dt",
            ),
            Parameter("ratio", ParamKind.FLOAT, 2.0, minimum=0.0, label="Ratio"),
            Parameter("deltas", ParamKind.STRLIST, (), label="Deltas"),
            Parameter("table_path", ParamKind.PATH, "", label="Table Path"),
            *self._step_params(),
            Parameter(
                "quantities",
                ParamKind.QUANTITIES,
                (),
                choices=[],
                fields=self._quantity_fields(),
                label="Quantities",
            ),
        )

    def _file_source_visible(self) -> tuple[str, ...]:
        """The ``path`` row for ``source == "path"``, the ``dataset``/
        ``file`` picker pair for ``source == "psi-data-utils"``, or the
        directory group's own rows for ``source == "directory"`` --
        never more than one of the three.  ``"psi-data-utils-run"``
        shows ``dataset``, the step rows and ``quantities`` only, and
        ``"cache"`` the directory group's rows without ``directory``
        (the folder is the export cache)."""
        source = self.params["source"].value  # type: ignore[attr-defined]
        if source == "path":
            return ("source", "path")
        if self._in_psi_run_mode():
            return ("source", "dataset") + self._step_visible() + ("quantities",)
        if self._DIRECTORY_SOURCE and source == "directory":
            return ("source",) + self._directory_visible()
        if self._DIRECTORY_SOURCE and source == "cache":
            return ("source",) + tuple(
                name for name in self._directory_visible() if name != "directory"
            )
        return ("source", "dataset", "file")

    def _directory_visible(self) -> tuple[str, ...]:
        names = [
            "directory",
            "pattern",
            "t0",
            "sequence_scale",
        ]
        scale = self.params["sequence_scale"].value  # type: ignore[attr-defined]
        if scale in ("linear", "geometric"):
            names.append("dt")
        if scale == "geometric":
            names.append("ratio")
        elif scale == "explicit":
            names.append("deltas")
        elif scale == "table":
            names.append("table_path")
        names.extend(self._step_visible())
        names.append("quantities")
        return tuple(names)

    def _in_directory_mode(self) -> bool:
        """True while ``source`` is ``"directory"`` or ``"cache"`` on a
        reader that admits them -- the gate for every directory-mode-only
        behavior (the QUANTITIES rescan, hiding the shared per-quantity
        params)."""
        return (
            self._DIRECTORY_SOURCE
            and self.params["source"].value in ("directory", "cache")  # type: ignore[attr-defined]
        )

    def _in_cache_mode(self) -> bool:
        """True while ``source == "cache"`` on a reader that admits it."""
        return (
            self._DIRECTORY_SOURCE
            and self.params["source"].value == "cache"  # type: ignore[attr-defined]
        )

    def _scan_directory(self) -> str:
        """The folder a directory-mode reader scans: the export cache
        folder in ``cache`` mode, else the ``directory`` parameter."""
        if self._in_cache_mode():
            return str(export_directory(get_settings()))
        return self.params["directory"].value or ""  # type: ignore[attr-defined]

    def watched_directory(self) -> str | None:
        """The canonical path of the folder this reader scans while in
        ``directory`` or ``cache`` mode (``None`` otherwise, or when
        the folder is blank) -- :meth:`~_pva.base.graph.Graph.
        files_changed` dirties a reader whose folder contains a written
        file, even before it has read anything."""
        if not self._in_directory_mode():
            return None
        folder = self._scan_directory()
        if not folder.strip():
            return None
        return canonical_path(folder)

    def _in_psi_run_mode(self) -> bool:
        """True while ``source == "psi-data-utils-run"`` on a reader that
        admits it."""
        return (
            self._DIRECTORY_SOURCE
            and self._PSI_RUN_SOURCE
            and self.params["source"].value == "psi-data-utils-run"  # type: ignore[attr-defined]
        )

    def _hidden_shared_param_names(self) -> frozenset[str]:
        """The shared (single-value) parameter names to drop from
        ``visible_params`` while in directory mode: the ones this
        reader's own :meth:`_quantity_fields` overrides per quantity."""
        field_names = {f.name for f in self._quantity_fields()}
        return frozenset(
            self._FIELD_TO_SHARED_PARAM[f]
            for f in field_names
            if f in self._FIELD_TO_SHARED_PARAM
        )

    def _rescan_quantities(self) -> None:
        """Re-derive ``quantities``' CHOICE domain from an on-disk scan
        of ``directory`` (the export cache folder in ``cache`` mode)
        and ``pattern``, quietly --
        the entries' own values are left untouched (no pruning on
        rescan).  A no-op on a reader with no
        ``quantities`` param."""
        if "quantities" not in self.params:  # type: ignore[attr-defined]
            return
        directory = self._scan_directory()
        pattern = self.params["pattern"].value or ""  # type: ignore[attr-defined]
        self.params["quantities"].narrow_choices(  # type: ignore[attr-defined]
            scan_quantities(directory, pattern)
        )

    def _narrow_run_domains(self) -> None:
        """Run mode: restrict ``dataset``'s choices to the catalog's run
        datasets and ``quantities``' to the chosen run's variables,
        quietly (catalog only, never a disk scan)."""
        cat = catalog()
        dataset = self.params["dataset"]  # type: ignore[attr-defined]
        runs = cat.run_datasets(self._DEFAULT_PATTERN)
        dataset.narrow_choices(list(runs) or [""])
        if dataset.value is not None and dataset.value not in runs:
            dataset.set(None, notify=False)
        self.params["quantities"].narrow_choices(  # type: ignore[attr-defined]
            cat.run_variables(dataset.value or "", self._DEFAULT_PATTERN)
        )

    def _restore_dataset_choices(self) -> None:
        """Picker mode: ``dataset`` offers every catalog dataset."""
        self.params["dataset"].narrow_choices(  # type: ignore[attr-defined]
            list(catalog().datasets) or [""]
        )

    def _on_file_source_change(self, param: Parameter) -> None:
        """``dataset`` re-narrows ``file``'s domain, quietly, to its
        own catalog entries (and, in run mode, ``quantities``' to the
        run's variables); ``directory``/``pattern`` re-narrow
        ``quantities``' domain to a fresh on-disk scan (a ``directory``
        edit is ignored in cache and run mode, where the folder is not
        the typed one); ``source`` swaps ``dataset``'s domain between
        the run datasets and the full catalog, and entering cache mode
        rescans the export folder."""
        if param.name == "dataset":
            self._narrow_files(param.value)
            if self._in_psi_run_mode():
                self._narrow_run_domains()
        elif param.name == "directory" and not (
            self._in_psi_run_mode() or self._in_cache_mode()
        ):
            self._rescan_quantities()
        elif param.name == "pattern" and not self._in_psi_run_mode():
            self._rescan_quantities()
        elif param.name == "source" and self._in_cache_mode():
            self._rescan_quantities()
        if param.name == "source" and self._DIRECTORY_SOURCE and self._PSI_RUN_SOURCE:
            if self._in_psi_run_mode():
                self._narrow_run_domains()
            else:
                self._restore_dataset_choices()

    def _narrow_files(self, dataset: str | None) -> None:
        """Re-derive ``file``'s choices from ``dataset``'s catalog
        entries, preselecting the first one quietly (no nested change
        hook firing, no double dirty -- ``dataset``'s own edit already
        covers this identity-defining change)."""
        names = list(catalog().names(dataset)) if dataset else []
        file_param = self.params["file"]  # type: ignore[attr-defined]
        file_param.narrow_choices(names or [""])
        file_param.set(names[0] if names else None, notify=False)

    def download_key(self) -> str:
        """The registry key for the current ``dataset``/``file`` pair
        (evaluate-time validation, in picker mode).

        Raises
        ------
        ValidationError
            If the catalog could not be built (``problem`` set), or
            ``dataset``/``file`` is blank, or the pair is unknown.
        """
        cat = catalog()
        if cat.problem is not None:
            raise ValidationError(f"{self.type_name} (node {self.id}): {cat.problem}")  # type: ignore[attr-defined]
        dataset = self.params["dataset"]  # type: ignore[attr-defined]
        file = self.params["file"]  # type: ignore[attr-defined]
        if dataset.is_blank or file.is_blank:
            raise ValidationError(
                f"{self.type_name} (node {self.id}): choose a dataset and file first"  # type: ignore[attr-defined]
            )
        return cat.key(dataset.value, file.value)

    def resolve_file(self) -> FileRef:
        """Resolve the current source to a :class:`FileRef`
        (``FileNode.evaluate``'s former body).

        In ``"path"`` mode, wraps the ``path`` parameter unchanged.  In
        ``"psi-data-utils"`` mode, fetches the chosen ``dataset``/
        ``file`` pair into the live settings' data directory
        (hash-verified against the cache) and wraps the *fetched* path
        -- ``path`` itself is never written.

        Raises
        ------
        EvaluationError
            If ``path`` mode's path is blank; if picker mode's
            ``dataset``/``file`` selection is invalid
            (:meth:`download_key`); or if the fetch itself fails.
        """
        source = self.params["source"]  # type: ignore[attr-defined]
        if source.value == "path":
            path = self.params["path"]  # type: ignore[attr-defined]
            if path.is_blank:
                self._fail("path is blank — enter a file path")  # type: ignore[attr-defined]
            return FileRef(path.value)
        try:
            key = self.download_key()
        except ValidationError as exc:
            raise EvaluationError(str(exc), node_id=self.id) from exc  # type: ignore[attr-defined]
        directory = data_directory(get_settings())
        result = self.run_engine(  # type: ignore[attr-defined]
            fetch_datafile, "download", key=key, directory=directory
        )
        return FileRef(str(result.path))

    def resolve_source(self) -> FileRef | DirectorySpec:
        """Resolve the current source: a single file
        (``path``/``psi-data-utils``, :meth:`resolve_file`) or a
        directory-set spec (``source == "directory"``, SCHEMA,
        "directory sets"; ``"psi-data-utils-run"``,
        :meth:`_resolve_psi_run`) -- the identity :meth:`build_engine` builds
        either a :class:`~_pva.base.engines.reader.ReaderEngine` or a
        :class:`~_pva.base.engines.fileset.FileSetEngine` from.

        Raises
        ------
        EvaluationError
            See :meth:`resolve_file`, or (directory mode) a blank
            ``directory``/``pattern``/``quantities``, or (run mode) a
            blank ``dataset``, blank ``quantities``, a dataset that is
            not a run, or a failed fetch.
        """
        source = self.params["source"]  # type: ignore[attr-defined]
        if self._DIRECTORY_SOURCE and source.value in ("directory", "cache"):
            return self._resolve_directory()
        if self._in_psi_run_mode():
            return self._resolve_psi_run()
        return self.resolve_file()

    def _resolve_psi_run(self) -> DirectorySpec:
        """``"psi-data-utils-run"``: fetch every ticked quantity's file
        into the data directory (a cache hit costs a hash check) and
        describe the run's cache folder as a directory set."""
        dataset = self.params["dataset"]  # type: ignore[attr-defined]
        if dataset.is_blank:
            self._fail("choose a dataset first")  # type: ignore[attr-defined]
        entries = self.params["quantities"].value or ()  # type: ignore[attr-defined]
        if not entries:
            self._fail("quantities is blank — add at least one quantity")  # type: ignore[attr-defined]
        cat = catalog()
        try:
            if cat.problem is not None:
                raise ValidationError(
                    f"{self.type_name} (node {self.id}): {cat.problem}"  # type: ignore[attr-defined]
                )
            if dataset.value not in cat.run_datasets(self._DEFAULT_PATTERN):
                raise ValidationError(
                    f"{self.type_name} (node {self.id}): dataset "  # type: ignore[attr-defined]
                    f"{dataset.value!r} is not a run dataset"
                )
            run_directory = cat.run_directory(dataset.value)
            keys = [
                cat.run_key(dataset.value, entry["name"], self._DEFAULT_PATTERN)
                for entry in entries
            ]
        except ValidationError as exc:
            raise EvaluationError(str(exc), node_id=self.id) from exc  # type: ignore[attr-defined]
        root = data_directory(get_settings())
        for key in keys:
            self.run_engine(  # type: ignore[attr-defined]
                fetch_datafile, "download", key=key, directory=root
            )
        self._quantity_entries = tuple(entries)  # type: ignore[attr-defined]
        return DirectorySpec(
            directory=str(root / run_directory),
            pattern=self._DEFAULT_PATTERN,
            quantities=tuple(entry["name"] for entry in entries),
            time=TimeSpec(
                t0=self._DEFAULT_T0,
                scale="linear",
                dt=None,
                ratio=2.0,
                deltas=(),
                table_path="",
                default_unit=u.Unit(self._DEFAULT_TIME_UNIT),
            ),
        )

    def _resolve_directory(self) -> DirectorySpec:
        directory = self.params["directory"]  # type: ignore[attr-defined]
        if self._in_cache_mode():
            folder = self._scan_directory()
        else:
            if directory.is_blank:
                self._fail("directory is blank — choose a folder")  # type: ignore[attr-defined]
            folder = directory.value
        pattern = self.params["pattern"]  # type: ignore[attr-defined]
        if pattern.is_blank:
            self._fail("pattern is blank — enter a filename pattern")  # type: ignore[attr-defined]
        entries = self.params["quantities"].value or ()  # type: ignore[attr-defined]
        if not entries:
            self._fail("quantities is blank — add at least one quantity")  # type: ignore[attr-defined]
        # Stashed for `_build_directory_engine` (the per-entry field
        # overrides): the factory needs the whole
        # entry, not just its name, and `resolve_source` is the one
        # path every evaluate/refresh_domains pass runs through before
        # `build_engine` is ever called.
        self._quantity_entries = tuple(entries)  # type: ignore[attr-defined]
        dt_param = self.params["dt"]  # type: ignore[attr-defined]
        time_spec = TimeSpec(
            t0=self.params["t0"].value or None,  # type: ignore[attr-defined]
            scale=self.params["sequence_scale"].value,  # type: ignore[attr-defined]
            dt=None if dt_param.is_blank else dt_param.forwarded_value(),
            ratio=float(self.params["ratio"].value or 2.0),  # type: ignore[attr-defined]
            deltas=self.params["deltas"].value or (),  # type: ignore[attr-defined]
            table_path=self.params["table_path"].value or "",  # type: ignore[attr-defined]
            default_unit=u.Unit(self._DEFAULT_TIME_UNIT),
        )
        return DirectorySpec(
            directory=folder,
            pattern=pattern.value,
            quantities=tuple(entry["name"] for entry in entries),
            time=time_spec,
        )


# ---------------------------------------------------------------------------
# Shared resolved-source state and engine-building dispatch
# ---------------------------------------------------------------------------


class _DirectoryReaderMixin(_FileSourceMixin, GeneratorNode):
    """The resolved-source state and engine-building dispatch every
    reader shares, directory-capable or not (module docstring):
    ``_ReaderNodeBase`` (the HDF-backed forms), ``_TableNodeBase`` (the
    flat point tables), and ``GeometryFileNode`` all inherit this
    instead of ``_FileSourceMixin`` directly -- combining a mixin with
    ``GeneratorNode`` needs one single inheritance edge shared by every
    reader, not three separate ones, or Python's own slotted-
    multiple-inheritance rule ("multiple bases have instance lay-out
    conflict") blocks the class definition outright once the mixin
    itself carries state.

    ``_source`` holds whichever shape :meth:`_FileSourceMixin.
    resolve_source` last returned (a plain :class:`FileRef`, or --
    directory mode -- a :class:`~_pva.base.engines.fileset.
    DirectorySpec`); :meth:`_adopt_resolved` marks the node's engine
    identity dirty on a genuine change; :meth:`build_engine` dispatches
    to a single per-file engine (:meth:`_build_file_engine`, per
    concrete class) or, for a resolved directory set, a
    :class:`~_pva.base.engines.fileset.FileSetEngine` wrapping it
    (:meth:`_build_directory_engine`) -- the default implementation
    below is a quantity-agnostic factory that just re-calls
    :meth:`_build_file_engine` per resolved path (the Table/Geometry
    readers, whose per-file settings are the node's own params, shared
    unchanged by every file in the set); ``_ReaderNodeBase`` overrides
    it for the HDF forms' quantity-aware per-entry overrides (mesh/unit
    per MAS variable)."""

    __slots__ = ("_source", "_quantity_entries", "last_time_step")

    def __init__(self, title: str | None = None) -> None:
        super().__init__(title)
        self._source: FileRef | DirectorySpec | None = None
        #: The step the last directory-set evaluation emitted
        #: (``None`` outside directory mode or before an evaluation);
        #: read duck-typed by the evaluation worker for the node-card
        #: caption tag.
        self.last_time_step: TimeStepNote | None = None
        #: The current directory-mode ``quantities`` entries, stashed
        #: by :meth:`_FileSourceMixin._resolve_directory` for a
        #: quantity-aware :meth:`_build_directory_engine` override
        #: (``_ReaderNodeBase``'s per-entry mesh/unit overrides) --
        #: unused by the default (quantity-agnostic) implementation
        #: below; empty outside directory mode / before the first
        #: resolve.
        self._quantity_entries: tuple[dict[str, str], ...] = ()

    def declare_ports(self) -> Iterable[Port]:
        """A directory-capable reader's three catalog drive ports (the
        step rows); every other reader is portless."""
        if not self._DIRECTORY_SOURCE:
            return ()
        return (
            Port(
                "time_index",
                _param_port_kinds(ParamKind.INT),
                optional=True,
                shadows=("time_index",),
                drives="time_index",
                doc="Drives the Sequence parameter while connected",
            ),
            Port(
                "time",
                _param_port_kinds(ParamKind.DATETIME),
                optional=True,
                shadows=("time",),
                drives="time",
                doc="Drives the Date parameter while connected",
            ),
            Port(
                "time_value",
                _param_port_kinds(ParamKind.FLOAT),
                optional=True,
                shadows=("time_value",),
                drives="time_value",
                doc="Drives the Time parameter while connected",
            ),
        )

    def _on_param_change(self, param: Parameter) -> None:
        """Every reader parameter is read configuration: the ``file``
        domain narrows first (file-source mixin), then the underlying
        engine is scheduled to reinitialize -- except the step rows,
        which only select a sequence of the same engine."""
        self._on_file_source_change(param)
        if param.name not in self._STEP_PARAM_NAMES:
            self.mark_identity_dirty()
        super()._on_param_change(param)

    def _refresh_step_domains(self) -> None:
        """Bound and derive the step rows from the directory set's time
        axis (no-op outside directory mode)."""
        engine = self.engine  # type: ignore[attr-defined]
        if isinstance(engine, FileSetEngine):
            set_time_param_domains(self.params, engine.time_axis)  # type: ignore[attr-defined]

    def _adopt_resolved(self, source: FileRef | DirectorySpec) -> None:
        if self._source is not None and source != self._source:
            self.mark_identity_dirty()
        self._source = source

    def _build_file_engine(self, file_ref: FileRef) -> Engine:
        """The single-file engine for this reader's own configuration.
        Overridden per concrete class."""
        raise NotImplementedError

    def _build_directory_engine(self, spec: DirectorySpec) -> FileSetEngine:
        """The default directory-set engine handle (class docstring):
        one lazily-built, cached per-file engine per sequence, ignoring
        which quantity is asked for beyond picking its file -- every
        quantity shares this node's one engine configuration untouched.
        Overridden by ``_ReaderNodeBase`` for the HDF forms' per-entry
        overrides."""
        return FileSetEngine(
            spec,
            reader_factory=lambda file_ref, quantity: self._build_file_engine(file_ref),
        )

    def build_engine(self) -> Engine:
        if self._source is None:
            raise EvaluationError(
                f"{self.type_name} (node {self.id}): no file resolved yet — "
                "configure the source and evaluate",
                node_id=self.id,
            )
        if isinstance(self._source, DirectorySpec):
            return self._build_directory_engine(self._source)
        return self._build_file_engine(self._source)

    def evaluate(self, inputs: dict[str, object]) -> Engine:
        self._adopt_resolved(self.resolve_source())
        engine = self.engine  # type: ignore[attr-defined]
        self.last_time_step = None
        if isinstance(engine, FileSetEngine):
            axis = engine.time_axis
            value_param = self.params["time_value"]
            unit = value_param.unit or value_param.unit_choices[0]
            value = value_param.effective
            elapsed = (
                None
                if value is None
                else float(to_unit(u.Quantity(value, unit), u.day).value)
            )
            try:
                seq = select_sequence(
                    axis,
                    mode=self.params["time_mode"].value,
                    index=self.params["time_index"].effective,
                    iso=self.params["time"].effective,
                    elapsed=elapsed,
                )
            except ValueError as exc:
                self._fail(str(exc))
            engine.select(seq)
            files = [
                os.path.basename(engine.path_for(q, seq))
                for q in engine.spec.quantities
            ]
            note = step_note(axis, files, seq, unit=unit)
            self.last_time_step = note
        return engine  # type: ignore[return-value]

    def used_files(self) -> tuple[tuple[str, str], ...]:
        """The ``(label, absolute path)`` pairs this reader's built
        engine reads (``()`` until it exists)."""
        return engine_files(self._engine)

    def _resolved_probe(self) -> Engine:
        """The single-file engine to narrow this node's own field-
        picker domains from (the Table/Geometry readers' own
        ``refresh_domains``): the resolved engine itself outside
        directory mode, or -- a directory set -- the first sequence's
        per-file reader for a representative quantity
        (:meth:`~_pva.base.engines.fileset.FileSetEngine.probe`)."""
        engine = self.engine  # type: ignore[attr-defined]
        if isinstance(engine, FileSetEngine):
            return engine.probe()
        return engine


# ---------------------------------------------------------------------------
# HDF-backed readers (ReaderEngine)
# ---------------------------------------------------------------------------


class _ReaderNodeBase(_DirectoryReaderMixin):
    """Shared HDF reader implementation (MAS / POT3D / Custom 3D / Map
    / LongLat / HDF 1D File)."""

    __slots__ = ()

    #: A reader's params are read configuration, not drive-able knobs;
    #: the only drive-able rows are the two step ports, declared by hand
    #: (:meth:`_DirectoryReaderMixin.declare_ports`).
    auto_param_ports: ClassVar[bool] = False

    #: The fixed PsiData model this form uses whenever it runs in mas
    #: mode (``None`` is never used -- every subclass sets one, even
    #: raw-only forms, since :meth:`build_engine` only forwards
    #: ``model`` when :meth:`_engine_mode` says "mas").
    _MODEL: ClassVar[str] = "mas"

    #: Reader parameter -> the :class:`~_pva.base.engines.reader.
    #: ReaderMetadata` field whose resolved value it shows as its
    #: derived default while blank.
    _DERIVED_METADATA: ClassVar[dict[str, str]] = {
        "variable": "name",
        "unit": "unit",
        "mesh": "mesh",
    }

    #: Derived defaults a form shows before (or without) a resolved
    #: engine, keyed by parameter name.
    _DERIVED_DEFAULTS: ClassVar[dict[str, str | None]] = {}

    # -- declaration ---------------------------------------------------------

    def declare_params(self) -> ParameterSet:
        entries = [
            *self._file_source_params(),
            Parameter(
                "target",
                ParamKind.CHOICE,
                None,
                choices=[""],
                label="Target Dataset",
            ),
            *self._extra_params(),
        ]
        params = ParameterSet(tuple(entries))
        for name, value in self._DERIVED_DEFAULTS.items():
            if name in params:
                params[name].set_derived(value)
        return params

    def _extra_params(self) -> tuple[Parameter, ...]:
        """The parameters beyond the shared file-source + ``target``
        pair.  Overridden per subclass."""
        return ()

    def visible_params(self) -> tuple[str, ...]:
        extra_names = tuple(p.name for p in self._extra_params())
        if self._in_directory_mode() or self._in_psi_run_mode():
            hidden = self._hidden_shared_param_names()
            extra_names = tuple(name for name in extra_names if name not in hidden)
        return self._file_source_visible() + ("target",) + extra_names

    # -- engine ------------------------------------------------------------

    def _engine_mode(self) -> str:
        """``'raw'`` or ``'mas'`` -- fixed per subclass, except Custom
        3D File, which overrides this."""
        raise NotImplementedError

    def _engine_kwargs(self) -> dict[str, Any]:
        """The forwarded parameters, shaped into ``ReaderEngine``
        kwargs.  Overridden per subclass."""
        raise NotImplementedError

    def _build_file_engine(self, file_ref: FileRef) -> ReaderEngine:
        mode = self._engine_mode()
        kwargs = self._engine_kwargs()
        if mode == "mas":
            kwargs.setdefault("model", self._MODEL)
        return ReaderEngine(file_ref, mode=mode, **kwargs)

    def _build_directory_engine(self, spec: DirectorySpec) -> FileSetEngine:
        """The directory-set engine handle: one lazily-built, cached
        :class:`ReaderEngine` per ``(quantity, sequence)`` pair, all
        sharing this node's own engine configuration (SCHEMA,
        "directory sets") except the per-quantity card overrides --
        only the fields this reader's own
        :meth:`_quantity_fields` declares are ever consulted, so a
        fixed identity kwarg no per-quantity field shadows (Map File's
        ``mesh="mm"``/``name="Data"``) survives untouched.  ``quantity``
        (mapped to the ``name`` kwarg) applies in every engine mode --
        a raw-mode reader gets the discovered name as its array label,
        same as mas mode's PsiData variable override; ``unit``/``mesh``
        apply only when the entry's own value is non-blank -- ``mesh``
        additionally never applies outside ``mode == 'mas'`` (a raw
        engine call rejects it outright; Custom 3D's own
        :meth:`Custom3DFileNode._engine_mode` already guarantees every
        entry carries one whenever ``mode`` comes back ``'mas'``)."""
        mode = self._engine_mode()
        base_kwargs = self._engine_kwargs()
        if mode == "mas":
            base_kwargs.setdefault("model", self._MODEL)
        field_names = tuple(f.name for f in self._quantity_fields())
        stripped = {
            self._FIELD_KWARGS[f] for f in field_names if f in self._FIELD_KWARGS
        }
        shared_kwargs = {k: v for k, v in base_kwargs.items() if k not in stripped}
        entries_by_name = {entry["name"]: entry for entry in self._quantity_entries}

        def factory(file_ref: FileRef, quantity: str) -> ReaderEngine:
            kwargs = dict(shared_kwargs)
            entry = entries_by_name.get(quantity, {})
            for field_name in field_names:
                kwarg_name = self._FIELD_KWARGS.get(field_name)
                if kwarg_name is None or (kwarg_name == "mesh" and mode != "mas"):
                    continue
                field_value = entry.get(field_name, "")
                if field_name == "quantity":
                    kwargs[kwarg_name] = field_value or quantity
                elif field_value:
                    kwargs[kwarg_name] = field_value
            return ReaderEngine(file_ref, mode=mode, **kwargs)

        return FileSetEngine(spec, reader_factory=factory)

    # -- node contract -----------------------------------------------------

    def output_kind(self) -> Kind:
        return Kind("generator", "reader")

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        """Re-derive the ``target`` CHOICE from the resolved source's
        metadata, and (directory mode) ``quantities``' CHOICE from a
        fresh on-disk scan.  Failures leave the
        domain pending — never raise."""
        if self._in_directory_mode():
            self._rescan_quantities()
        elif self._in_psi_run_mode():
            self._narrow_run_domains()
        try:
            self._adopt_resolved(self.resolve_source())
            names = list(self.engine.dataset_names())  # type: ignore[attr-defined]
            self._refresh_step_domains()
        except Exception:  # noqa: BLE001 -- domains stay pending
            self._clear_derived_metadata()
            return
        target = self.params["target"]
        target.narrow_choices(names)
        if target.value is not None and target.value not in names:
            # Quiet reset: a domain refresh must never fire the
            # change hook.
            target.set(None, notify=False)
        self._apply_derived_metadata(self.engine)  # type: ignore[attr-defined]

    def _apply_derived_metadata(self, engine: Engine) -> None:
        """Show what the built engine resolved as the derived default
        of every blank mapped parameter (and, in directory mode, of
        every quantity card field).  A typed parameter keeps the derived
        value it already has; one with none gets the resolved value so
        its reset affordance exists.  Any failure clears the derived
        defaults instead."""
        try:
            if isinstance(engine, FileSetEngine):
                self.params["quantities"].set_derived(self._quantity_derived(engine) or None)
                return
            meta = engine.resolved_metadata()  # type: ignore[attr-defined]
            for name, field in self._DERIVED_METADATA.items():
                if name not in self.params:
                    continue
                param = self.params[name]
                if not param.is_blank and param.derived is not None:
                    continue
                value = getattr(meta, field)
                if (
                    param.kind is ParamKind.CHOICE
                    and value is not None
                    and value not in (param.choices or ())
                ):
                    value = None
                param.set_derived(value)
        except Exception:  # noqa: BLE001 -- derived defaults are best-effort
            self._clear_derived_metadata()

    def _quantity_derived(self, engine: FileSetEngine) -> tuple[dict[str, str], ...]:
        """One derived entry per configured quantity card, from its
        first sequence's resolved metadata; a quantity whose reader
        cannot be built is skipped."""
        fields = {f.name: f for f in self._quantity_fields()}
        out: list[dict[str, str]] = []
        for entry in self._quantity_entries:
            try:
                meta = engine.reader(entry["name"], engine.sequences[0]).resolved_metadata()  # type: ignore[attr-defined]
            except Exception:  # noqa: BLE001 -- skip this card
                continue
            derived = {"name": entry["name"]}
            for field_name, field in fields.items():
                kwarg = self._FIELD_KWARGS.get(field_name)
                text = getattr(meta, kwarg, None) if kwarg else None
                text = "" if text is None else str(text)
                if field.kind is ParamKind.CHOICE and text not in (field.choices or ()):
                    text = ""
                derived[field_name] = text
            out.append(derived)
        return tuple(out)

    def _clear_derived_metadata(self) -> None:
        """Fall back to the class defaults for every blank mapped
        parameter and drop the quantity card hints; typed parameters
        keep their derived value."""
        for name in self._DERIVED_METADATA:
            if name in self.params and self.params[name].is_blank:
                self.params[name].set_derived(self._DERIVED_DEFAULTS.get(name))
        if "quantities" in self.params:
            self.params["quantities"].set_derived(None)


@register_node(
    family="generators",
    icon="mdi.weather-sunny",
    menu_path=("Generators", "Reader", "HDF 3D"),
    name="MAS File",
)
class MASFileNode(_ReaderNodeBase):
    """``[] -> generator(reader)`` -- the MAS-model reader: owns all
    mesh-stagger handling and the PsiData read kwargs; ``variable``
    offers MAS's known quantities (:data:`MAS_VARIABLES`).  A blank
    ``variable`` / ``unit`` / ``mesh`` shows the value the reader
    resolved (inferred from the filename, the model table, or the file)
    as its derived default.  Also offers the ``psi-data-utils-run``
    source (a psi-data-utils run's cache folder as a directory set)."""

    __slots__ = ()

    _MODEL: ClassVar[str] = "mas"
    _PSI_RUN_SOURCE: ClassVar[bool] = True
    _DEFAULT_TIME_UNIT: ClassVar[str] = "FNORMT"
    _DT_UNIT_CHOICES: ClassVar[tuple[str, ...]] = ("FNORMT", "s", "min", "h", "d")

    def _extra_params(self) -> tuple[Parameter, ...]:
        return (
            Parameter(
                "variable",
                ParamKind.CHOICE,
                None,
                choices=MAS_VARIABLES,
                label="Variable",
            ),
            Parameter("unit", ParamKind.STR, None, label="Quantity Unit"),
            Parameter("mesh", ParamKind.STR, None, label="Mesh Staggering"),
        )

    def _quantity_fields(self) -> tuple[Parameter, ...]:
        return (
            Parameter(
                "quantity",
                ParamKind.CHOICE,
                "",
                choices=("",) + MAS_VARIABLES,
                label="Quantity",
            ),
            Parameter("unit", ParamKind.STR, "", label="Unit"),
            Parameter("mesh", ParamKind.STR, "", label="Mesh Staggering"),
        )

    def _engine_mode(self) -> str:
        return "mas"

    def _engine_kwargs(self) -> dict[str, Any]:
        forwarded = self.params.forwarded()
        return {
            "target": forwarded.get("target") or None,
            "unit": forwarded.get("unit"),
            "mesh": forwarded.get("mesh"),
            "name": forwarded.get("variable") or None,
        }


@register_node(
    family="generators",
    icon="mdi.magnet",
    menu_path=("Generators", "Reader", "HDF 3D"),
    name="POT3D File",
)
class POT3DFileNode(_ReaderNodeBase):
    """``[] -> generator(reader)`` -- the POT3D-model reader: the same
    surface as MAS File, but fixes ``model='pot3d'`` and offers only
    POT3D's known quantities (:data:`POT3D_VARIABLES`); blank fields
    show the resolved value as a derived default."""

    __slots__ = ()

    _MODEL: ClassVar[str] = "pot3d"
    _DEFAULT_TIME_UNIT: ClassVar[str] = "FNORMT"
    _DT_UNIT_CHOICES: ClassVar[tuple[str, ...]] = ("FNORMT", "s", "min", "h", "d")

    def _extra_params(self) -> tuple[Parameter, ...]:
        return (
            Parameter(
                "variable",
                ParamKind.CHOICE,
                None,
                choices=POT3D_VARIABLES,
                label="Variable",
            ),
            Parameter("unit", ParamKind.STR, None, label="Quantity Unit"),
            Parameter("mesh", ParamKind.STR, None, label="Mesh Staggering"),
        )

    def _quantity_fields(self) -> tuple[Parameter, ...]:
        return (
            Parameter(
                "quantity",
                ParamKind.CHOICE,
                "",
                choices=("",) + POT3D_VARIABLES,
                label="Quantity",
            ),
            Parameter("unit", ParamKind.STR, "", label="Unit"),
            Parameter("mesh", ParamKind.STR, "", label="Mesh Staggering"),
        )

    def _engine_mode(self) -> str:
        return "mas"

    def _engine_kwargs(self) -> dict[str, Any]:
        forwarded = self.params.forwarded()
        return {
            "target": forwarded.get("target") or None,
            "unit": forwarded.get("unit"),
            "mesh": forwarded.get("mesh"),
            "name": forwarded.get("variable") or None,
        }


@register_node(
    family="generators",
    icon="mdi.file-cog-outline",
    menu_path=("Generators", "Reader", "HDF 3D"),
    name="Custom 3D File",
)
class Custom3DFileNode(_ReaderNodeBase):
    """``[] -> generator(reader)`` -- the full interpretation
    surface: mode ``'mas'`` (``model='custom'``) iff
    ``scales == 'attached'`` and ``mesh`` is non-blank, else the
    generic raw backend for every other combination (``axes`` then
    drives placement directly, ``scale_r``/``scale_t``/``scale_p``
    offer an explicit per-axis scale override)."""

    __slots__ = ()

    _DERIVED_DEFAULTS: ClassVar[dict[str, str | None]] = {"unit": DIMENSIONLESS_TEXT}

    _MODEL: ClassVar[str] = "custom"

    def _extra_params(self) -> tuple[Parameter, ...]:
        return (
            Parameter("variable", ParamKind.STR, None, label="Variable Name"),
            Parameter("unit", ParamKind.STR, None, label="Quantity Unit"),
            Parameter("mesh", ParamKind.STR, None, label="Mesh Staggering (e.g. hmm)"),
            Parameter("scalar", ParamKind.BOOL, True, label="Scalar Field"),
            Parameter("order", ParamKind.CHOICE, "F", choices=["F", "C"], label="Array Order"),
            Parameter("axes", ParamKind.STR, "r,t,p", label="Axis Names (physical order)"),
            Parameter(
                "scales",
                ParamKind.CHOICE,
                "attached",
                choices=["attached", "index", "none"],
                label="Scales",
            ),
            Parameter(
                "scale_r", ParamKind.CHOICE, None, choices=[""], label="r Scale Override"
            ),
            Parameter(
                "scale_t", ParamKind.CHOICE, None, choices=[""], label="theta Scale Override"
            ),
            Parameter(
                "scale_p", ParamKind.CHOICE, None, choices=[""], label="phi Scale Override"
            ),
        )

    def _quantity_fields(self) -> tuple[Parameter, ...]:
        return (
            Parameter("quantity", ParamKind.STR, "", label="Variable Name"),
            Parameter("unit", ParamKind.STR, "", label="Unit"),
            Parameter("mesh", ParamKind.STR, "", label="Mesh Staggering (e.g. hmm)"),
        )

    def visible_params(self) -> tuple[str, ...]:
        names = list(self._file_source_visible())
        names.append("target")
        hidden = (
            self._hidden_shared_param_names() if self._in_directory_mode() else frozenset()
        )
        if "variable" not in hidden:
            names.append("variable")
        if "unit" not in hidden:
            names.append("unit")
        scales = self.params["scales"].value
        if scales == "attached":
            if "mesh" not in hidden:
                names.append("mesh")
            names.append("scalar")
        names += ["order", "axes", "scales"]
        if scales != "none":
            axes_list = [
                a.strip() for a in (self.params["axes"].value or "").split(",") if a.strip()
            ]
            for axis, pname in (("r", "scale_r"), ("t", "scale_t"), ("p", "scale_p")):
                if axis in axes_list:
                    names.append(pname)
        return tuple(names)

    def _engine_mode(self) -> str:
        scales = self.params["scales"].value
        if scales != "attached":
            return "raw"
        if self._in_directory_mode():
            entries = self.params["quantities"].value or ()
            if entries and all(entry.get("mesh") for entry in entries):
                return "mas"
            return "raw"
        return "raw" if self.params["mesh"].is_blank else "mas"

    def _engine_kwargs(self) -> dict[str, Any]:
        forwarded = self.params.forwarded()
        kwargs: dict[str, Any] = {
            "target": forwarded.get("target") or None,
            "unit": forwarded.get("unit"),
            "order": forwarded.get("order"),
            "axes": forwarded.get("axes"),
            "name": forwarded.get("variable") or None,
        }
        if self._engine_mode() == "mas":
            kwargs["mesh"] = forwarded.get("mesh")
            kwargs["scalar"] = forwarded.get("scalar")
        else:
            overrides = {}
            for axis, pname in (("r", "scale_r"), ("t", "scale_t"), ("p", "scale_p")):
                value = forwarded.get(pname)
                if value:
                    overrides[axis] = value
            kwargs["scales_mode"] = self.params["scales"].value or "attached"
            kwargs["scale_overrides"] = overrides or None
        return kwargs

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        super().refresh_domains(inputs)
        try:
            candidates = list(self.engine.scale_candidates())  # type: ignore[attr-defined]
        except Exception:  # noqa: BLE001 -- domains stay pending
            return
        choices = [""] + candidates
        for name in ("scale_r", "scale_t", "scale_p"):
            param = self.params[name]
            param.narrow_choices(choices)
            if param.value and param.value not in candidates:
                param.set(None, notify=False)


@register_node(
    family="generators",
    icon="mdi.map-outline",
    menu_path=("Generators", "Reader", "HDF 2D"),
    name="Map File",
)
class MapFileNode(_ReaderNodeBase):
    """``[] -> generator(reader)`` -- a fixed MAS ``(theta, phi)`` map
    interpretation (a 2-D Custom File special case): only ``unit`` is
    left open."""

    __slots__ = ()

    _DERIVED_DEFAULTS: ClassVar[dict[str, str | None]] = {"unit": DIMENSIONLESS_TEXT}

    _MODEL: ClassVar[str] = "custom"

    def _extra_params(self) -> tuple[Parameter, ...]:
        return (Parameter("unit", ParamKind.STR, None, label="Quantity Unit"),)

    def _engine_mode(self) -> str:
        return "mas"

    def _engine_kwargs(self) -> dict[str, Any]:
        forwarded = self.params.forwarded()
        return {
            "target": forwarded.get("target") or None,
            "unit": forwarded.get("unit"),
            "mesh": "mm",
            "axes": ("t", "p"),
            "scalar": True,
            "order": "F",
            "name": "Data",
        }


@register_node(
    family="generators",
    icon="mdi.earth",
    menu_path=("Generators", "Reader", "HDF 2D"),
    name="LongLat File",
)
class LongLatFileNode(_ReaderNodeBase):
    """``[] -> generator(reader)`` -- a generic longitude/latitude map,
    converted to native ``(theta, phi)`` radians (the raw backend's
    ``convention='longlat'``)."""

    __slots__ = ()

    _DERIVED_DEFAULTS: ClassVar[dict[str, str | None]] = {"unit": DIMENSIONLESS_TEXT}

    _MODEL: ClassVar[str] = "mas"  # unused -- LongLat always runs raw

    def _extra_params(self) -> tuple[Parameter, ...]:
        return (
            Parameter("unit", ParamKind.STR, None, label="Quantity Unit"),
            Parameter("order", ParamKind.CHOICE, "F", choices=["F", "C"], label="Array Order"),
            Parameter(
                "axes",
                ParamKind.CHOICE,
                "lon,lat",
                choices=["lon,lat", "lat,lon"],
                label="Axis Order (on disk)",
            ),
        )

    def _engine_mode(self) -> str:
        return "raw"

    def _engine_kwargs(self) -> dict[str, Any]:
        forwarded = self.params.forwarded()
        axes = ("p", "t") if self.params["axes"].value == "lon,lat" else ("t", "p")
        return {
            "target": forwarded.get("target") or None,
            "unit": forwarded.get("unit"),
            "order": forwarded.get("order"),
            "axes": axes,
            "scales_mode": "attached",
            "convention": "longlat",
        }


@register_node(
    family="generators",
    icon="mdi.chart-line",
    menu_path=_READER_MENU,
    name="HDF 1D File",
)
class HDF1DFileNode(_ReaderNodeBase):
    """``[] -> generator(reader)`` -- a single named coordinate axis
    off a generic raw HDF file (SCHEMA: the historical "HDF Reader"
    stock template's `Examples/rscale` case)."""

    __slots__ = ()

    _DERIVED_DEFAULTS: ClassVar[dict[str, str | None]] = {"unit": DIMENSIONLESS_TEXT}

    _MODEL: ClassVar[str] = "mas"  # unused -- HDF 1D always runs raw

    def _extra_params(self) -> tuple[Parameter, ...]:
        return (
            Parameter("variable", ParamKind.STR, None, label="Variable Name"),
            Parameter("unit", ParamKind.STR, None, label="Quantity Unit"),
            Parameter("axis", ParamKind.CHOICE, "r", choices=["r", "t", "p"], label="Axis"),
            Parameter(
                "scales",
                ParamKind.CHOICE,
                "attached",
                choices=["attached", "index", "none"],
                label="Scales",
            ),
        )

    def _quantity_fields(self) -> tuple[Parameter, ...]:
        return (
            Parameter("quantity", ParamKind.STR, "", label="Variable Name"),
            Parameter("unit", ParamKind.STR, "", label="Unit"),
        )

    def _engine_mode(self) -> str:
        return "raw"

    def _engine_kwargs(self) -> dict[str, Any]:
        forwarded = self.params.forwarded()
        axis = self.params["axis"].value or "r"
        return {
            "target": forwarded.get("target") or None,
            "unit": forwarded.get("unit"),
            "name": forwarded.get("variable") or None,
            "axes": (axis,),
            "scales_mode": self.params["scales"].value or "attached",
        }


# ---------------------------------------------------------------------------
# Table readers (TableEngine)
# ---------------------------------------------------------------------------


class _TableNodeBase(_DirectoryReaderMixin):
    """Shared flat-table reader implementation (Table HDF / CSV /
    DAT)."""

    __slots__ = ()

    #: See :attr:`_ReaderNodeBase.auto_param_ports`.
    auto_param_ports: ClassVar[bool] = False

    #: A flat point table carries no per-quantity override (a directory
    #: set's configured quantities all share this node's one column/
    #: frame/time configuration) -- each quantity just names a
    #: distinct pattern-var file, one whole file read per step.
    _DIRECTORY_SOURCE: ClassVar[bool] = True

    #: The fixed ``TableEngine`` file format.  Overridden per subclass.
    _FORMAT: ClassVar[str] = "csv"

    #: The ``table_format`` param's default (CSV / DAT only, class
    #: docstring).  Overridden per subclass.
    _TABLE_FORMAT_DEFAULT: ClassVar[str] = "csv"

    def _quantity_fields(self) -> tuple[Parameter, ...]:
        """No per-entry override fields (class docstring): a directory-
        mode entry is a bare quantity name."""
        return ()

    # -- declaration ---------------------------------------------------------

    def declare_params(self) -> ParameterSet:
        entries = [
            *self._file_source_params(),
            Parameter(
                "frame",
                ParamKind.CHOICE,
                "rtp",
                choices=["rtp", "xyz"],
                label="Frame",
            ),
        ]
        if self._FORMAT != "hdf":
            entries.append(
                Parameter(
                    "table_format",
                    ParamKind.CHOICE,
                    self._TABLE_FORMAT_DEFAULT,
                    choices=list(TABLE_FORMATS),
                    label="Table Format",
                )
            )
        entries += [
            Parameter("c1", ParamKind.CHOICE, None, choices=[""], label="r / x"),
            Parameter("c2", ParamKind.CHOICE, None, choices=[""], label="theta / y"),
            Parameter("c3", ParamKind.CHOICE, None, choices=[""], label="phi / z"),
            Parameter(
                "time_column",
                ParamKind.CHOICE,
                None,
                choices=[""],
                label="Time Column (optional)",
            ),
            Parameter(
                "time_unit",
                ParamKind.CHOICE,
                "d",
                choices=list(TIME_UNITS),
                label="Time Unit",
            ),
            Parameter(
                "time_origin",
                ParamKind.DATETIME,
                None,
                label="Time origin (optional)",
            ),
            Parameter(
                "values",
                ParamKind.MULTICHOICE,
                None,
                choices=[""],
                label="Value Columns",
            ),
            Parameter("unit", ParamKind.STR, "", label="Value Unit"),
        ]
        if self._FORMAT != "hdf":
            entries.append(Parameter("header", ParamKind.BOOL, True, label="Has Header Row"))
        return ParameterSet(tuple(entries))

    def visible_params(self) -> tuple[str, ...]:
        names = self._file_source_visible() + ("frame",)
        if self._FORMAT != "hdf":
            names += ("table_format",)
        names += ("c1", "c2", "c3", "time_column")
        if self.params["time_column"].value:
            names += ("time_unit", "time_origin")
        names += ("values", "unit")
        if self._FORMAT != "hdf":
            names += ("header",)
        return names

    # -- engine ------------------------------------------------------------

    def _build_file_engine(self, file_ref: FileRef) -> TableEngine:
        forwarded = self.params.forwarded()
        values_param = self.params["values"]
        chosen = values_param.value or ()
        values = tuple(name for name in (values_param.choices or ()) if name in chosen)
        kwargs: dict[str, Any] = {
            "format": self._FORMAT,
            "frame": forwarded.get("frame", "rtp"),
            "coords": (forwarded.get("c1"), forwarded.get("c2"), forwarded.get("c3")),
            "values": values,
            "time": forwarded.get("time_column"),
            "time_unit": forwarded.get("time_unit", "d"),
            "t0": forwarded.get("time_origin"),
            "unit": forwarded.get("unit"),
        }
        if self._FORMAT != "hdf":
            kwargs["header"] = bool(forwarded.get("header", True))
            kwargs["table_format"] = forwarded.get("table_format", self._TABLE_FORMAT_DEFAULT)
        return TableEngine(file_ref, **kwargs)

    # -- node contract -----------------------------------------------------

    def output_kind(self) -> Kind:
        return Kind("generator", "reader")

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        """Re-derive ``c1``/``c2``/``c3``/``time_column``/``values`` from the
        resolved file's columns -- the first sequence's per-file reader
        when in directory mode (:meth:`_resolved_probe`).  Failures
        leave the domains pending — never raise."""
        if self._in_directory_mode():
            self._rescan_quantities()
        try:
            self._adopt_resolved(self.resolve_source())
            columns = list(self._resolved_probe().columns())  # type: ignore[attr-defined]
            self._refresh_step_domains()
        except Exception:  # noqa: BLE001 -- domains stay pending
            return
        for name in ("c1", "c2", "c3"):
            param = self.params[name]
            param.narrow_choices(columns)
            if param.value is not None and param.value not in columns:
                param.set(None, notify=False)
        time_param = self.params["time_column"]
        time_param.narrow_choices([""] + columns)
        if time_param.value and time_param.value not in columns:
            time_param.set(None, notify=False)
        values_param = self.params["values"]
        values_param.narrow_choices(columns)
        current = values_param.value
        if current:
            pruned = {name for name in current if name in columns}
            if pruned != current:
                values_param.set(pruned, notify=False)


@register_node(
    family="generators",
    icon="mdi.table",
    menu_path=("Generators", "Reader", "Table"),
    name="Table HDF",
)
class TableHDFNode(_TableNodeBase):
    """``[] -> generator(reader)`` -- a flat point table over an HDF
    file's 1-D datasets."""

    __slots__ = ()

    _FORMAT: ClassVar[str] = "hdf"
    _DEFAULT_PATTERN: ClassVar[str] = "{var}{seq:03d}.h5"


@register_node(
    family="generators",
    icon="mdi.file-delimited-outline",
    menu_path=("Generators", "Reader", "Table"),
    name="Table CSV",
)
class TableCSVNode(_TableNodeBase):
    """``[] -> generator(reader)`` -- a flat point table over a CSV
    file (astropy ``Table.read``, ``table_format`` default ``'csv'``)."""

    __slots__ = ()

    _FORMAT: ClassVar[str] = "csv"
    _DEFAULT_PATTERN: ClassVar[str] = "{var}{seq:03d}.csv"
    _TABLE_FORMAT_DEFAULT: ClassVar[str] = "csv"


@register_node(
    family="generators",
    icon="mdi.file-delimited-outline",
    menu_path=("Generators", "Reader", "Table"),
    name="Table DAT",
)
class TableDATNode(_TableNodeBase):
    """``[] -> generator(reader)`` -- a flat point table over a
    delimited DAT file (astropy ``Table.read``, ``table_format``
    default ``'auto'``: reads a table whose first non-blank line
    starts with ``'|'`` as fixed width and otherwise lets astropy
    guess, which never selects fixed width)."""

    __slots__ = ()

    _FORMAT: ClassVar[str] = "dat"
    _DEFAULT_PATTERN: ClassVar[str] = "{var}{seq:03d}.dat"
    _TABLE_FORMAT_DEFAULT: ClassVar[str] = "auto"


# ---------------------------------------------------------------------------
# Geometry reader (GeometryEngine)
# ---------------------------------------------------------------------------


@register_node(
    family="generators",
    icon="mdi.vector-polyline",
    menu_path=_READER_MENU,
    name="Geometry File",
)
class GeometryFileNode(_DirectoryReaderMixin):
    """``[] -> generator(reader)`` -- one or more N-D HDF datasets
    sharing a point layout (:class:`~_pva.base.engines.geometry_file.
    GeometryEngine`): ``geometry`` names the dataset holding the point
    coordinates, ``components`` orders its length-3 axis as a
    permutation of ``r,t,p`` or ``x,y,z``, and ``values`` names any
    number of matching-shape datasets to attach alongside the points."""

    __slots__ = ()

    #: See :attr:`_ReaderNodeBase.auto_param_ports`.
    auto_param_ports: ClassVar[bool] = False

    #: A geometry file carries no per-quantity override, like the Table
    #: readers (see :attr:`_TableNodeBase._DIRECTORY_SOURCE`): a
    #: directory set's configured quantities all share this node's one
    #: geometry/values/components configuration, one whole file read
    #: per step.
    _DIRECTORY_SOURCE: ClassVar[bool] = True

    def _quantity_fields(self) -> tuple[Parameter, ...]:
        """No per-entry override fields (class docstring): a directory-
        mode entry is a bare quantity name."""
        return ()

    # -- declaration ---------------------------------------------------------

    def declare_params(self) -> ParameterSet:
        entries = [
            *self._file_source_params(),
            Parameter(
                "geometry",
                ParamKind.CHOICE,
                None,
                choices=[""],
                label="Geometry Dataset",
            ),
            Parameter(
                "values",
                ParamKind.MULTICHOICE,
                None,
                choices=[""],
                label="Value Datasets",
            ),
            Parameter(
                "components",
                ParamKind.STR,
                "r,t,p",
                label="Components (r,t,p or x,y,z, any order)",
            ),
            Parameter(
                "angle_unit",
                ParamKind.CHOICE,
                "rad",
                choices=list(ANGLE_UNITS),
                label="Angle Unit",
            ),
            Parameter(
                "axis",
                ParamKind.INT,
                None,
                minimum=0,
                label="Component Axis (blank = auto)",
            ),
            Parameter(
                "unit",
                ParamKind.STR,
                "",
                label="Length Unit (blank = R_sun)",
            ),
        ]
        return ParameterSet(tuple(entries))

    def visible_params(self) -> tuple[str, ...]:
        return self._file_source_visible() + (
            "geometry",
            "values",
            "components",
            "angle_unit",
            "axis",
            "unit",
        )

    # -- engine ------------------------------------------------------------

    def _build_file_engine(self, file_ref: FileRef) -> GeometryEngine:
        forwarded = self.params.forwarded()
        values_param = self.params["values"]
        chosen = values_param.value or ()
        values = tuple(name for name in (values_param.choices or ()) if name in chosen)
        return GeometryEngine(
            file_ref,
            geometry=forwarded.get("geometry"),
            values=values,
            components=forwarded.get("components", "r,t,p"),
            angle_unit=forwarded.get("angle_unit", "rad"),
            axis=forwarded.get("axis"),
            unit=forwarded.get("unit"),
        )

    # -- node contract -----------------------------------------------------

    def output_kind(self) -> Kind:
        return Kind("generator", "reader")

    def refresh_domains(self, inputs: dict[str, object]) -> None:
        """Re-derive ``geometry``/``values`` from the resolved file's
        dataset names (any rank) -- the first sequence's per-file
        reader when in directory mode (:meth:`_resolved_probe`).
        Failures leave the domains pending — never raise."""
        if self._in_directory_mode():
            self._rescan_quantities()
        try:
            self._adopt_resolved(self.resolve_source())
            names = list(self._resolved_probe().dataset_names())  # type: ignore[attr-defined]
            self._refresh_step_domains()
        except Exception:  # noqa: BLE001 -- domains stay pending
            return
        geometry_param = self.params["geometry"]
        geometry_param.narrow_choices(names)
        if geometry_param.value is not None and geometry_param.value not in names:
            geometry_param.set(None, notify=False)
        values_param = self.params["values"]
        values_param.narrow_choices(names)
        current = values_param.value
        if current:
            pruned = {name for name in current if name in names}
            if pruned != current:
                values_param.set(pruned, notify=False)
