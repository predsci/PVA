# Building PVA (macOS + Linux)

This directory holds everything needed to package PVA: a signed
`PVA.app` bundle + DMG on macOS (this file), and a Linux AppImage
built inside Docker (`deploy/linux/README.md`).

## macOS

Build a signed `PVA.app` bundle and a drag-to-`/Applications` DMG
installer with the root-level `deploy.sh`:

```sh
./deploy.sh --clean               # native arch (arm64 on Apple Silicon)
./deploy.sh --arch x86_64 --clean # Intel, via Rosetta
```

On first run per arch this creates a conda env from
`deploy/environment.yml` (~10-15 minutes to solve/install), then
builds, signs, smoke-tests, and packages the app (a few more minutes).
Everything the build writes goes into one folder, `pva-deploy/<arch>/`,
at the repo root by default (or under `--out DIR`):
`pva-deploy/<arch>/build/` is PyInstaller's work tree,
`pva-deploy/<arch>/dist/` holds `PVA.app` and `PVA-<version>-<arch>.dmg`.
Building both arches on one Apple Silicon Mac produces two independent
output trees, `pva-deploy/arm64/` and `pva-deploy/x86_64/`. VTK and
PySide6 ship separate wheels per architecture with no universal2 build
available upstream, so each `PVA.app`/DMG only runs on the architecture
it was built for -- there is no single-binary universal build.

Building a foreign arch (`x86_64` on Apple Silicon, or vice versa) runs
`pyinstaller` and the smoke test under Rosetta (`arch -<arch>`), which
must be installed already (`softwareupdate --install-rosetta` if not).
A fresh bundle's first Rosetta launch does AOT translation plus a
matplotlib font-cache build, which alone can take minutes -- the smoke
test's hang-safety ceiling defaults to 900s under Rosetta versus 180s
on the host arch (`--smoke-timeout` overrides either).

The conda env defaults to `pyvisual-apps-deploy` when building the host
arch, or `pyvisual-apps-deploy-<arch>` for a foreign arch (`--env`
overrides this).

## Flags

```
--arch ARCH        arm64|x86_64 (default: host arch, from `uname -m`).
                    A foreign arch runs pyinstaller and the smoke test
                    under Rosetta (`arch -<arch>`) and requires it to be
                    installed (`softwareupdate --install-rosetta`).
--env NAME         conda env to build in (default pyvisual-apps-deploy
                    on the host arch, pyvisual-apps-deploy-<arch>
                    otherwise; created/updated from
                    deploy/environment.yml)
--env-only         stop after the Environment phase (create/update the
                    conda env, then exit)
--skip-env         do not create/update the env, just activate it
--identity ID      codesign identity (default "-", ad-hoc)
--version X        override version (default: _pva/__init__.py __version__)
--no-dmg           stop after signing
--no-smoke         skip the launch smoke test
--smoke-timeout N  hang-safety ceiling for the smoke test, in seconds
                    (default: 180 on the host arch, 900 under Rosetta)
--out DIR          parent of the pva-deploy/ output folder (default:
                    repo root); "desktop" is shorthand for ~/Desktop,
                    "~" is expanded
--clean            rm -rf <out>/pva-deploy/<arch> first
--dry-run          run preflight, print resolved config + phase list,
                    execute nothing else
-h, --help         show help and exit
```

Phases: Preflight, Environment, Icon, Build, Sign, Smoke test, DMG, Summary.

Example: `./deploy.sh --skip-env --out desktop` writes
`~/Desktop/pva-deploy/<arch>/build/` (PyInstaller work tree) and
`~/Desktop/pva-deploy/<arch>/dist/PVA.app` + the DMG. Each arch's folder
is a single unit: delete it, or run `--clean`, to start over. Inside
the repo, `pva-deploy/` is git-ignored.

## Gatekeeper note (ad-hoc builds)

There is no Developer ID configured, so by default the app and DMG are
signed ad-hoc (`--identity -`) with the hardened runtime. macOS
Gatekeeper will refuse to open an ad-hoc-signed app via a normal
double-click. On the machine you install it on:

1. Mount the DMG and drag `PVA.app` to `/Applications`.
2. In Finder, **right-click** (or Control-click) `PVA.app` and choose
   **Open**.
3. Confirm in the dialog that appears. This is a one-time step; after
   the first approved launch, double-clicking works normally.

`spctl --assess --type execute pva-deploy/<arch>/dist/PVA.app` will report the
app as rejected -- that is expected for an ad-hoc build and is
informational only. This applies equally to an Intel (`x86_64`) DMG
built via Rosetta: the same right-click > Open, once.

Notarization and a real Developer ID are out of scope for now; pass
`--identity "<Team ID>"` once one is available.

## File associations

Both platforms' builds register PVA as an opener for `.pyv` session
files and `.hdf`/`.h5` data files: double-clicking a `.pyv` loads it,
and opening an HDF file seeds a fresh, untitled session from the stock
**Data Products / First Axis Slice** template pointed at that file
(`_pva/views/launch.py` owns the runtime side; `_pva/run.py`'s
`PvaApplication` catches the macOS `QFileOpenEvent`/argv path and hands
it off once the window exists). On macOS this comes from
`deploy/pva.spec`'s
`CFBundleDocumentTypes`/`UTExportedTypeDeclarations` plist entries --
Launch Services caches type/handler associations per build, so a
rebuilt app with changed document types may need a Finder relaunch (or
`lsregister -f`) before Finder picks it up. On Linux it comes from
`deploy/linux/pva.desktop`'s `MimeType=` plus the shared-mime-info
definition `deploy/linux/pva.xml` (installed under
`usr/share/mime/packages/` in the AppDir by `build.sh`).

## Regenerating the icon

The committed `deploy/icon/pva.icns` is generated from the logo
`deploy/icon/pyvisual-logo.png`
(`ICON_SOURCE` in `deploy.sh`, `DEFAULT_SOURCE` in `make_icns.py`).
`deploy.sh`'s Icon phase regenerates it automatically whenever the
source is newer than the `.icns`. To do it by hand:

```sh
python deploy/icon/make_icns.py --source deploy/icon/pyvisual-logo.png --out deploy/icon/pva.icns
```

Raster sources are scaled to each iconset size and clipped to the
inscribed circle, so the logo's black square background becomes
transparent corners and the Dock shows a disc. An `.svg` source is
rasterized as-is (no mask). To swap the logo, drop the new file in
`deploy/icon/` and update the two constants above.

Requires `PySide6` (present in every PVA conda env) and macOS's
`iconutil`.

## Tests

```sh
conda run -n pyvisual-apps-dev python -m pytest deploy/tests -q
```

(`pyproject.toml`'s `testpaths` does not cover this pre-release deploy
tooling -- run the path explicitly.) This covers `deploy.sh`
(`test_deploy_sh.py`), `deploy-linux.sh` (`test_deploy_linux_sh.py`),
`deploy-all.sh` (`test_deploy_all_sh.py`), the in-container
`deploy/linux/build.sh` (`test_linux_build_sh.py`), the static Linux/
AppImage assets and `deploy/linux/extract_appimage.sh`
(`test_linux_assets.py`), and the built-bundle content checks
(`test_bundle_contents.py`) -- one `bash -n`/`--dry-run`/`--help`-style
test file per script, run without a real build, plus the ones that do
inspect an actual `pva-deploy*/` output tree when one exists locally.

One test (`test_collect_data_files_finds_stock_groups`) needs
PyInstaller and therefore skips in the dev env. To run the full set in
the deploy env, install pytest there once (it is deliberately not part
of `deploy/environment.yml`, and `pva.spec` excludes it from the bundle):

```sh
conda install -n pyvisual-apps-deploy pytest -y
conda run -n pyvisual-apps-deploy python -m pytest deploy/tests -q
```

## Smoke test

The Smoke test phase keys off a printed marker, not timing. It runs
the built binary with `PVA_SMOKE_TEST=1` and a fresh temporary
`PVA_HOME`; `deploy/pva_entry.py` builds the real main window, checks
that the stock groups and stock project templates shipped, resolves
and runs the bundled ffmpeg (see ffmpeg below), closes the window
after two seconds and exits 0 after printing `PVA_SMOKE_OK`. The
phase passes only on exit 0 plus that marker. On failure the temporary
`PVA_HOME` (with `stderr.log`) is kept and its path printed. Skip the
phase with `--no-smoke`.

`deploy/tests/test_pva_entry.py` runs the same mode from source, gated
behind `PVA_GUI_TESTS=1`. It segfaults in every local env (VTK's render
window does not survive Qt's `offscreen` platform), so the
frozen-bundle smoke phase above is the effective coverage.

## pyhdf

`pyhdf` (pulled in transitively by `psi-io[hdf4]`/`mapflpy[hdf4]`) comes
from conda-forge on every platform this project builds for --
`osx-arm64`, `osx-64`, and Linux -- so it is listed directly in
`deploy/environment.yml`'s conda dependencies, installed before the
pip step. No system HDF4 install, `INCLUDE_DIRS`/`LIBRARY_DIRS`, or
source build is needed on any of them.

## psi-data-utils sample downloads

A Reader's `psi-data-utils` source fetches PredSci's published sample
files via `psi_data`, whose bundled `registry/registry.txt` (the
catalog `base/datafiles.py` reads) is loaded at import time.
PyInstaller's default import-graph walk does not pick up non-`.py`
package data, so `psi_data` is listed in `pva.spec`'s
`_COLLECT_ALL_PACKAGES` alongside `psi_io`/`mapflpy`/etc. -- without
it a frozen build's dataset/file pickers would be permanently empty
(`base/datafiles.py`'s `catalog()` degrades to that instead of
crashing, but it is still a missing feature worth catching before
shipping).

## Keeping `deploy/environment.yml` in sync

`deploy/environment.yml` is a deliberately leaner copy of the
repo-root `environment.yml`: same runtime pins, no
docs/QA/mypy/ruff/sphinx tooling, plus `pyinstaller`. `pandas`, `h5py`,
and `pyyaml` are listed explicitly here because `_pva` imports them
directly; `pyhdf` is listed explicitly as a conda dependency (see
pyhdf above) so it installs from conda-forge before the pip step
resolves `psi-io[hdf4]`/`mapflpy[hdf4]`; `matplotlib-base` is listed
explicitly even though `_pva` never imports it, because
`pyvista.plotting.colors` does (see the
Build phase's spec notes) -- `matplotlib-base` rather than the full
`matplotlib` metapackage, since on conda-forge that metapackage pulls
in a conda-built `pyside6` as a default-backend dependency, which
fights the pip-pinned `pyside6==6.11.1` below (surfaced as a "no
RECORD file" pip uninstall error in the Linux Docker build). If the
root recipe's runtime deps or pins change, mirror the change here by
hand. This same recipe, unchanged, is baked into the Linux builder
image (see below).

## ffmpeg

Both `environment.yml` (dev) and `deploy/environment.yml` pin
`ffmpeg=*=lgpl*` alongside `imageio-ffmpeg` -- conda-forge's
`imageio-ffmpeg` build ships no ffmpeg binary of its own (its
`binaries/` directory holds only a README), so `find_ffmpeg`
(`_pva/base/animation.py`) falls through to whatever the env's own
separate `ffmpeg` conda package provides. The **LGPL** build is
required, not the GPL one: `pva.spec` reads `binaries.append((exe,
"."))` for `sys.prefix/bin/ffmpeg` and refuses to build (`SystemExit`)
unless a `conda-meta/ffmpeg-*-lgpl_*.json` record is present for that
env, so an accidental GPL install fails the build loudly rather than
shipping a license problem. The LGPL build has no libx264/libx265;
the default codec is **libopenh264** (H.264, plays everywhere,
bitrate-controlled rather than CRF -- see the Animate editor's
Encoding tab and `Animation.bitrate`). `libx264`/`libx265` stay
selectable in the codec list, labelled "(external ffmpeg)" -- they
only work when `capture.ffmpeg` points at, or `PATH` carries, a
separate ffmpeg build that has them.

PyInstaller's `binaries=` dependency walk follows the ffmpeg
launcher's `@rpath`-linked shared libraries (`libav*`, `libopenh264`,
`libsvtav1`, `libvpx`, `libaom`, `libdav1d`, plus `libopenvino`/
`librsvg`/`libplacebo`/`vulkan`/`sdl2`, pulled in by the same build
even though this app never loads them) into the bundle and rewrites
their load commands the same way it does for every other collected
binary; the closure is roughly 75 dylibs / 150 MB (~100 MB net after
overlap with the rest of the bundle). The launcher itself lands
directly under `sys._MEIPASS` (a macOS `.app`'s
`Contents/Frameworks`, a Linux onedir build's `_internal`), where
`find_ffmpeg`'s `bundled_ffmpeg()` resolves it
first, ahead of `imageio-ffmpeg` and `PATH`. The Sign phase codesigns
this nested executable (`Contents/Frameworks/ffmpeg`) with the app's
entitlements before signing the `.app` itself (hardened-runtime
library validation would otherwise reject the ad-hoc-signed libav*
libraries it loads), and the Smoke test phase (`deploy/pva_entry.py`)
resolves it through `find_ffmpeg`, asserts it lands under
`sys._MEIPASS`, and runs `ffmpeg -version`, checking the reported
build lacks `--enable-gpl` and carries `--enable-libopenh264`,
printing `PVA_SMOKE_FFMPEG <path>` on success.

## Linux

A Linux build (an AppImage) is produced by running the equivalent
pipeline inside Docker, since PyInstaller does not cross-compile. Use
the root-level `deploy-linux.sh`:

```sh
./deploy-linux.sh --arch aarch64   # or x86_64, or all
```

See `deploy/linux/README.md` for the full build, output layout, and a
"Docker on your Mac" walkthrough.

## Building everything (deploy-all.sh)

`deploy-all.sh`, at the repo root, orchestrates all four packaging
targets (`macos-arm64`, `macos-x86_64`, `linux-aarch64`, `linux-x86_64`)
in one run, calling `deploy.sh`/`deploy-linux.sh` for each:

```sh
./deploy-all.sh --out desktop
```

Targets run sequentially (Rosetta and Docker builds are both CPU-bound,
so running them in parallel would not shorten the total wall time, and
would interleave their logs), each with its own log file under
`<out>/pva-deploy-logs/<timestamp>/`. A failed target does not abort
the run -- every target is attempted and reported -- unless
`--stop-on-fail` is given. The run ends with a Summary table (one block
per target: status, elapsed time, artifact path and size, log path)
and exits 1 if any target failed.

`--targets LIST` selects a comma list of target names (or `all`, the
default); `--prepare-envs` runs `deploy.sh --env-only` for each
selected macOS target and stops, useful for warming both conda envs
ahead of a real run. `--out`, `--no-smoke`, and `--clean` forward to
every target; `--skip-env` forwards to the macOS ones only (there is no
equivalent concept for the Dockerized Linux builds). See
`./deploy-all.sh --help` for the full flag list.
