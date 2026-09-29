# Building the PVA Linux AppImage (via Docker)

PyInstaller does not cross-compile: a Linux build has to run on Linux.
`deploy-linux.sh`, at the repo root, runs the whole build inside a
Docker container so you can produce a Linux AppImage from your Mac (or
any Linux/macOS host with Docker) without installing anything on the
host itself.

```sh
./deploy-linux.sh --arch aarch64   # native and fast on Apple Silicon
./deploy-linux.sh --arch x86_64    # emulated on Apple Silicon
./deploy-linux.sh --arch all       # both
```

## What gets built

`docker build` bakes an Ubuntu image with a conda env (from the
*unchanged* `deploy/environment.yml`) plus PyInstaller and
`appimagetool`; `docker run` starts a throwaway container from that
image, mounts the repo read-only at `/src` and an output folder at
`/out`, runs `deploy/linux/build.sh` (PyInstaller build, smoke test,
AppImage assembly), and exits. Nothing is installed on the host, and
nothing in the repo is modified. The baked env carries the LGPL
`ffmpeg` build `deploy/environment.yml` pins (see the root
`deploy/README.md`'s ffmpeg section); `pva.spec` bundles it into the
onedir build's `_internal/` the same way it does on macOS.

Output layout (arch-scoped, so `--arch all` produces both without
clobbering either):

```
pva-deploy-linux/
  x86_64/
    build/                                # PyInstaller work tree
    dist/
      PVA/                                 # onedir bundle
      PVA-<version>-x86_64.AppImage
  aarch64/
    build/
    dist/
      PVA/
      PVA-<version>-aarch64.AppImage
```

`<out>` defaults to the repo root; `--out DIR` relocates it (`desktop`
is shorthand for `~/Desktop`), same as `deploy.sh`.

## glibc floors

The base image per arch is chosen by the PySide6 wheel's glibc
requirement: `pyside6==6.11.1` is built `manylinux_2_34` on x86_64
(glibc ≥ 2.34) and `manylinux_2_39` on aarch64 (glibc ≥ 2.39). So:

- **x86_64** build uses `ubuntu:22.04` (glibc 2.35) and runs on
  glibc ≥ 2.35 distros: Ubuntu 22.04+, Debian 12+, RHEL 9+.
- **aarch64** build uses `ubuntu:24.04` (glibc 2.39) and needs
  glibc ≥ 2.39: Ubuntu 24.04+, Fedora 40+.

## appimagetool's `continuous` tag, and running it under emulation

`appimagetool` only publishes a rolling `continuous` release on GitHub
(no versioned tags), so the Dockerfile pins to
`github.com/AppImage/appimagetool/releases/download/continuous/appimagetool-<arch>.AppImage`.
This means the exact `appimagetool` build baked into the image can
change between image builds; `--rebuild-image` re-pulls both it and
the runtime file below.

An AppImage file is a runtime stub (a real ELF executable) with a
squashfs image appended; running it normally lets that stub mount and
exec the appended image. Under CPU emulation, a static-PIE runtime stub
has no `INTERP` segment and is refused outright ("Exec format error")
before it ever gets a chance to run -- and `appimagetool` itself is
distributed as exactly that shape of AppImage, so simply executing it
under `--platform linux/amd64` on an aarch64 host fails the same way.
The Dockerfile works around this instead of running the downloaded
AppImage at all: `deploy/linux/extract_appimage.sh` (bash + python3)
computes the byte offset where the appended squashfs image starts
directly from the ELF header, then `unsquashfs`'s it out into
`/opt/appimagetool/`, so `appimagetool` on `PATH` is a symlink to the
extracted `AppRun` -- the tool inside is plain static and runs fine
under emulation. Packaging (`build.sh`'s AppImage phase) then calls
`appimagetool --runtime-file /opt/appimagetool/runtime` (also baked
into the image, from the `type2-runtime` GitHub releases) so it reads
and `mksquashfs`'s the AppDir and concatenates that runtime binary in
front of the result, without ever executing the runtime itself. The
produced PVA AppImage carries the same static-PIE runtime, so its own
smoke test is extraction-based too: `build.sh` runs
`extract_appimage.sh` on the AppImage it just built and launches the
extracted `AppRun` directly, rather than the `.AppImage` file. `AppRun`
itself resolves `$APPDIR` from its own location
(`APPDIR="${APPDIR:-$(dirname "$(readlink -f "$0")")}"`) when it is
not already set, since the AppImage runtime only exports `$APPDIR`
when it mounts and execs the image normally -- a directly launched
extracted `AppRun` (this smoke test, or a user's own
`--appimage-extract`) would otherwise fail with the bundle path
unresolved.

## Retrying a flaky image build

`docker build` has no built-in retry, and a conda-forge or GitHub fetch
can fail transiently (a "Connection reset by peer" mid-solve, for
example) without anything being wrong with the recipe. `deploy-linux.sh
--build-retries N` (default 2) reruns a failed `docker build` up to N
times total, sleeping 10s between attempts, and reports which attempt
succeeded.

## conda-forge `pyhdf`

`pyhdf` (pulled in by `psi-io[hdf4]`/`mapflpy[hdf4]`) has no Linux
wheel on PyPI. The Dockerfile installs it from conda-forge *before*
the pip step (`conda create -n pyvisual-apps-deploy python=3.13.9
pyhdf`, then `conda env update ... -f environment.yml`), so pip sees
`pyhdf` already satisfied — one code path for both arches, no HDF4
source build. If conda-forge has no `pyhdf` build for the target
Python/arch combination, the fallback is to `apt install
libhdf4-alt-dev gcc` and let pip build it from source with
`INCLUDE_DIRS=/usr/include/hdf LIBRARY_DIRS=/usr/lib/<triplet>
LIBRARIES=mfhdfalt,dfalt` (the same shape as `deploy.sh`'s macOS
fallback, just against Ubuntu's HDF4 packaging).

## Docker on your Mac

1. **Install/update Docker Desktop.** Use the current release from
   docker.com (Apple-silicon build) — older releases predate GA
   Rosetta support for emulated builds.
2. **Start Docker Desktop** and wait for the whale icon in the menu
   bar to settle. Confirm it's up from a terminal:
   ```sh
   docker info
   ```
3. **Enable Rosetta emulation.** Settings ▸ General ▸ enable "Use
   Rosetta for x86_64/amd64 emulation on Apple Silicon" (requires "Use
   Virtualization framework", on by default on macOS 13+). Without
   this, x86_64 builds fall back to QEMU: they still work, just
   3-5x slower.
4. **Give it resources.** Settings ▸ Resources: ≥ 8 GB RAM and ≥ 4
   CPUs — the conda solve and PyInstaller are memory-hungry,
   especially under emulation. Disk: the builder image is ~6 GB, the
   build tree another ~3 GB per arch.
5. **Run it:**
   ```sh
   ./deploy-linux.sh                 # x86_64 (default)
   ./deploy-linux.sh --arch aarch64  # native on Apple Silicon, fast
   ./deploy-linux.sh --arch all      # both
   ```
   First run per arch: 20-40 minutes (image build, especially under
   emulation). Later runs reuse the cached image layers — only
   `deploy/environment.yml` changing (or `--rebuild-image`) triggers a
   rebuild of the conda-env layer.
6. **What's happening:** see "What gets built" above.
7. **Debugging:**
   - `./deploy-linux.sh --shell` drops you into an interactive shell
     in the builder container with the same mounts, instead of
     running `build.sh`.
   - `docker image rm pva-linux-builder:x86_64` (or `--rebuild-image`)
     to force a from-scratch image rebuild.
   - `docker system df` to see space usage; do not run `docker system
     prune` casually — it removes images/containers unrelated to this
     project too.
8. **Rosetta caveat:** Rosetta exposes no AVX. The wheels this build
   installs all runtime-dispatch on CPU features, so this only costs
   speed — but if a build crashes with "Illegal instruction" under
   Rosetta, disable Rosetta for that run (Docker falls back to QEMU,
   slower but unaffected by this).

## Running the AppImage on the target Linux machine

```sh
chmod +x PVA-<version>-<arch>.AppImage
./PVA-<version>-<arch>.AppImage
```

- Needs `libfuse2` for the normal mount-and-run path, or run with
  `--appimage-extract-and-run` if FUSE isn't available (e.g. inside
  another container).
- Needs `libGL.so.1` and the xcb Qt platform plugin's libraries:
  `apt install libgl1 libxcb-cursor0 libxkbcommon-x11-0` on Ubuntu/
  Debian, `dnf install mesa-libGL xcb-util-cursor` on Fedora.
- Wayland sessions run through XWayland via `AppRun`'s
  `QT_QPA_PLATFORM=xcb` default (override with the env var if you
  want to try Qt's native Wayland plugin).
- `PVA_HOME` defaults per `_pva/base/paths.py` (same as every other
  platform).

## Tests

```sh
conda run -n pyvisual-apps-dev python -m pytest deploy/tests -q
```

`test_linux_bundle_contains_data_payload` (in
`deploy/tests/test_bundle_contents.py`) is parametrized over every
`pva-deploy-linux/<arch>/dist/PVA` onedir that has actually been
built, and is skipped (empty parameter set) until at least one Linux
build exists locally.
