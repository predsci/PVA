# Building PVA (macOS + Linux)

This directory holds everything needed to package PVA: a signed
`PVA.app` bundle + DMG on macOS (this file), and a Linux AppImage
built inside Docker (`deploy/linux/README.md`).

## macOS

Build a signed `PVA.app` bundle and a drag-to-`/Applications` DMG
installer with the root-level `deploy.sh`:

```sh
./deploy.sh --clean                          # native arch, macos15 variant
./deploy.sh --variant macos12 --clean        # native arch, macos12 variant
./deploy.sh --arch x86_64 --clean            # Intel, via Rosetta
```

### Variants

Each arch is built in two variants, named by the macOS floor they
support. The floor is set by the Qt build: PySide6 6.9.3 is the newest
Qt whose wheels support macOS 12, while 6.10 and later need macOS 15.

| variant  | PySide6 | `LSMinimumSystemVersion` | recipe                          | default conda env (host arch)  |
|----------|---------|--------------------------|---------------------------------|--------------------------------|
| macos15  | 6.11.1  | 15.0                     | `deploy/environment.yml`        | `pyvisual-apps-deploy`         |
| macos12  | 6.9.3   | 12.0                     | `deploy/environment-macos12.yml`| `pyvisual-apps-deploy-macos12` |

A foreign arch adds its arch before the variant suffix
(`pyvisual-apps-deploy-x86_64`, `pyvisual-apps-deploy-x86_64-macos12`).
Both variants share the app name and bundle id, so a user installs one.

Known legacy limitation: on the `-macos12` build, a Plotter tab dragged
out of its tab group can leave the remaining Plotter squashed to a title
strip until the window is resized. The Qt 6.11 drag-state reset in
`_pva/views/dock_polish.py` is gated off below Qt 6.10, because it crashes
on Qt 6.9.

Which DMG to take: macOS 12 to 14 take `-macos12`; macOS 15 and later,
including Tahoe and Golden Gate (26/27), take `-macos15`. The `-macos12`
build also launches on macOS 26/27, but there Qt runs in its Liquid
Glass compatibility mode (the wheels are built against an older SDK)
and the line is frozen at Qt 6.9.3.

The newer variant's floor is 15, not 13: PySide6 6.10+ wheels carry a
`macosx_13_0` tag, but their binding libraries (`PySide6/*.abi3.so`,
`libpyside6`, `libshiboken6`) are built for macOS 15, and dyld refuses
to load an image newer than the running OS. The Audit phase is what
catches this: it reads the real stamps rather than trusting the wheel tag.

On first run per arch and variant this creates a conda env from the
variant's recipe (~10-15 minutes to solve/install), then
builds, signs, smoke-tests, and packages the app (a few more minutes).
Everything the build writes goes into one folder,
`pva-deploy/<arch>-<variant>/`, at the repo root by default (or under
`--out DIR`): `pva-deploy/<arch>-<variant>/build/` is PyInstaller's work
tree, `pva-deploy/<arch>-<variant>/dist/` holds `PVA.app` and
`PVA-<version>-<arch>-<variant>.dmg`. Building every arch and variant
on one Apple Silicon Mac produces four independent output trees, e.g.
`pva-deploy/arm64-macos15/` and `pva-deploy/x86_64-macos12/`. VTK and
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
arch, or `pyvisual-apps-deploy-<arch>` for a foreign arch, each with a
`-macos12` suffix for that variant (`--env` overrides this).

The Audit phase runs between Build and Sign: it scans every Mach-O in
the built bundle for the macOS it was stamped to need and fails the
build if any file requires a newer macOS than the bundle's
`LSMinimumSystemVersion`. The same check is available by hand, on a
bundle or a single Mach-O file (a single file needs `--floor`):

```sh
python deploy/check_min_os.py pva-deploy/arm64-macos12/dist/PVA.app
python deploy/check_min_os.py pva-deploy/arm64-macos12/dist/PVA.app --floor 11.0
```

It prints the highest stamped minimum, lists offenders, and exits 1 when
there are any.

## Flags

```
--arch ARCH        arm64|x86_64 (default: host arch, from `uname -m`).
                    A foreign arch runs pyinstaller and the smoke test
                    under Rosetta (`arch -<arch>`) and requires it to be
                    installed (`softwareupdate --install-rosetta`).
--variant NAME     macos15|macos12 (default: macos15); picks the Qt
                    build, recipe, and plist floor (see Variants)
--env NAME         conda env to build in (default pyvisual-apps-deploy
                    on the host arch, pyvisual-apps-deploy-<arch>
                    otherwise, plus a -macos12 suffix for that variant;
                    created/updated from the variant's recipe)
--env-only         stop after the Environment phase (create/update the
                    conda env, then exit)
--skip-env         do not create/update the env, just activate it
--identity ID      codesign identity (default: $PVA_SIGN_IDENTITY, else
                    "-" = ad-hoc)
--notarize PROFILE notarytool keychain profile (default:
                    $PVA_NOTARY_PROFILE); required with a Developer ID
                    identity
--version X        override version (default: _pva/__init__.py __version__)
--no-dmg           stop after notarizing the app
--no-smoke         skip the launch smoke test
--smoke-timeout N  hang-safety ceiling for the smoke test, in seconds
                    (default: 180 on the host arch, 900 under Rosetta)
--out DIR          parent of the pva-deploy/ output folder (default:
                    repo root); "desktop" is shorthand for ~/Desktop,
                    "~" is expanded
--clean            rm -rf <out>/pva-deploy/<arch>-<variant> first
--dry-run          run preflight, print resolved config + phase list,
                    execute nothing else
-h, --help         show help and exit
```

Phases: Preflight, Environment, Icon, Build, Audit, Sign, Smoke test,
Notarize, DMG, Summary.

Example: `./deploy.sh --skip-env --out desktop` writes
`~/Desktop/pva-deploy/<arch>-macos15/build/` (PyInstaller work tree) and
`~/Desktop/pva-deploy/<arch>-macos15/dist/PVA.app` + the DMG. Each
arch-variant folder is a single unit: delete it, or run `--clean`, to start over. Inside
the repo, `pva-deploy/` is git-ignored.

## Signing and notarization

A Developer ID build produces a notarized, stapled `PVA.app` and a signed,
notarized, stapled DMG that open with a plain double-click on macOS 12-15.

### One-time setup

1. Join the Apple Developer Program (an individual membership is enough).
2. Create a **Developer ID Application** certificate: Xcode > Settings >
   Accounts > select the team > Manage Certificates > `+` > Developer ID
   Application. It lands in the login keychain. Export a `.p12` backup
   (Keychain Access > right-click the certificate > Export).
3. Create an app-specific password at account.apple.com (Sign-In and
   Security > App-Specific Passwords).
4. Store the notary credentials in the keychain under a profile name:

   ```sh
   xcrun notarytool store-credentials PVA-notary \
       --apple-id <apple id> --team-id <team id> --password <app-specific password>
   ```

`security find-identity -v -p codesigning` lists the exact identity string
(`Developer ID Application: <Name> (<Team ID>)`).

### Per build

```sh
./deploy.sh --identity "Developer ID Application: <Name> (<Team ID>)" --notarize PVA-notary
```

The same two values can come from the environment, which is also how
`deploy-all.sh` (via its own `--identity`/`--notarize` flags, forwarded to
the macOS targets only) and the docs `scripts/release.py` pick them up:

```sh
PVA_SIGN_IDENTITY="Developer ID Application: <Name> (<Team ID>)" \
PVA_NOTARY_PROFILE=PVA-notary ./deploy-all.sh --out desktop
```

Flags override the environment. Nothing is Developer-ID-signed or
notarized unless it is configured explicitly.

### What the phases do

- **Preflight** checks that the identity is in the keychain, that
  `notarytool` and `stapler` exist, and that the keychain profile
  authenticates, so a typo fails in seconds rather than after the build
  (`--dry-run` skips these checks).
- **Build** exports `PVA_SIGN_IDENTITY` to `deploy/pva.spec`, which makes
  PyInstaller sign every collected binary and the bundle with the
  Developer ID, the hardened runtime, `deploy/entitlements.plist` and a
  secure timestamp (an ad-hoc signature is rejected by the notary
  service). A bundle-sign failure is fatal
  (`PYINSTALLER_STRICT_BUNDLE_CODESIGN_ERROR=1`).
- **Sign** re-signs the bundled ffmpeg and then the app with a timestamp,
  and verifies the result.
- **Smoke test** launches the signed, hardened app, so entitlement
  problems surface locally before anything is uploaded.
- **Notarize** zips the app, submits it, waits for the verdict, staples
  the ticket to the app, and requires `spctl` to report
  `source=Notarized Developer ID`. `--no-dmg` stops here.
- **DMG** is built from the stapled app, signed, submitted, and stapled
  the same way. The notary output of each submission is kept in
  `build/notary-<name>.log`.

The policy is fail-closed: a Developer ID identity without `--notarize`,
or `--notarize` with the ad-hoc identity, is an argument error before
anything is built, and a submission whose status is not `Accepted` prints
Apple's log and aborts the run.

### Verifying a build by hand

```sh
codesign --verify --deep --strict --verbose=2 pva-deploy/<arch>-<variant>/dist/PVA.app
spctl --assess --type execute --verbose=2 pva-deploy/<arch>-<variant>/dist/PVA.app
spctl --assess --type install --verbose=2 pva-deploy/<arch>-<variant>/dist/PVA-*.dmg
xcrun stapler validate pva-deploy/<arch>-<variant>/dist/PVA-*.dmg
```

Both `spctl` lines should end with `source=Notarized Developer ID`.

### Ad-hoc builds

`--identity -` (the default when nothing is configured) signs ad-hoc with
the hardened runtime and skips notarization. Gatekeeper refuses to open
such an app by double-click, and `spctl --assess` reports it as rejected
(expected). On the machine you install it on:

1. Mount the DMG and drag `PVA.app` to `/Applications`.
2. Try to open `PVA.app` once; macOS blocks it.
3. On macOS 15 and later, open System Settings > Privacy & Security,
   scroll to the message about PVA, and click **Open Anyway**. (On macOS
   12-14, right-click > Open also works.) This is a one-time step.

## File associations

Both platforms' builds register PVA as an opener for `.pyv` session
files and `.hdf`/`.h5` data files: double-clicking a `.pyv` loads it,
and opening an HDF file seeds a fresh, untitled session from the stock
**First Axis Slice** template pointed at that file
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
(`test_deploy_sh.py`), the minimum-OS checker
(`test_check_min_os.py`), `deploy-linux.sh` (`test_deploy_linux_sh.py`),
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

`deploy/environment-macos12.yml` is a hand-synced twin of
`deploy/environment.yml` that differs only in its `name:` line and the
`pyside6` pin (6.9.3 instead of 6.11.1); keep every other line identical
when editing either file. `test_env_recipes_differ_only_in_pyside6_pin`
enforces that. Linux still bakes `deploy/environment.yml`.

All three recipes (the root dev recipe and both deploy recipes) pin
`pyvista==0.48.4` and `vtk==9.6.2` right after `psi-pyvisual`, which
pulls pyvista in; the pins keep every env and bundle on the same
pyvista/VTK. `test_env_recipes_agree_on_pyvista_and_vtk_pins` checks
that they match.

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
first, ahead of `imageio-ffmpeg` and `PATH`. The Sign phase re-signs
this nested executable (`Contents/Frameworks/ffmpeg`) with the app's
entitlements and a timestamp before signing the `.app` itself
(hardened-runtime library validation would otherwise reject libav*
libraries signed with a different identity; given a Developer ID,
PyInstaller signs every collected binary with it), and the Smoke test
phase (`deploy/pva_entry.py`) resolves it through `find_ffmpeg`,
asserts it lands under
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

`deploy-all.sh`, at the repo root, orchestrates all six packaging
targets (`macos15-arm64`, `macos12-arm64`, `macos15-x86_64`,
`macos12-x86_64`, `linux-aarch64`, `linux-x86_64`) in one run, calling
`deploy.sh --variant <macosNN>`/`deploy-linux.sh` for each:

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

`--targets LIST` selects a comma list of target names (e.g.
`--targets macos12-arm64`), or `all`, the default; `--prepare-envs`
runs `deploy.sh --env-only` for each selected macOS target and stops,
useful for warming the selected macOS conda envs ahead of a real run.
`--out`, `--no-smoke`, and `--clean` forward to every target;
`--skip-env`, `--identity`, and `--notarize` forward to the macOS ones
only (there is no equivalent concept for the Dockerized Linux builds). See
`./deploy-all.sh --help` for the full flag list.
