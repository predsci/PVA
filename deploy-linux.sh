#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# deploy-linux.sh — build a PVA Linux AppImage inside Docker (from macOS or Linux)
# ─────────────────────────────────────────────────────────────────────────────
#
# Usage: ./deploy-linux.sh [options]
#   --arch ARCH        x86_64|aarch64|all (default: x86_64). Docker platform
#                       and base image are chosen per arch: x86_64 ->
#                       linux/amd64 + ubuntu:22.04, aarch64 -> linux/arm64 +
#                       ubuntu:24.04 (glibc floor of the PySide6 wheel).
#   --version X         override version (default: _pva/__init__.py __version__)
#   --out DIR           parent of the pva-deploy-linux/ output folder (default:
#                        repo root); "desktop" is shorthand for ~/Desktop, "~"
#                        is expanded. Layout: <out>/pva-deploy-linux/<arch>/build
#                        (PyInstaller work tree) and
#                        <out>/pva-deploy-linux/<arch>/dist (PVA/ onedir + AppImage)
#   --clean             rm -rf <out>/pva-deploy-linux/<arch> first, for each
#                       selected arch
#   --no-smoke          skip the in-container launch smoke tests
#   --no-appimage       stop after the PyInstaller build (no AppImage)
#   --build-retries N   retry a failed `docker build` up to N times total
#                       (default 2), sleeping 10s between attempts -- covers
#                       transient network errors (e.g. a conda-forge fetch
#                       reset) with no code change
#   --rebuild-image     docker build --no-cache
#   --shell             drop into an interactive shell in the builder
#                       container (same mounts) instead of running build.sh --
#                       for debugging
#   --dry-run           run preflight, print resolved config + phases + the
#                        docker commands that would run, execute nothing else
#                        (never contacts the Docker daemon)
#   -h, --help          show this help and exit
#
# Phases: Preflight, Image, Build (per arch), Summary.
#
# See deploy/linux/README.md for a "Docker on your Mac" walkthrough.
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail
IFS=$'\n\t'

# ------------------------------------------------------------------------
# GLOBALS (resolved before argument parsing so --dry-run and --help never
# need to touch Docker)
# ------------------------------------------------------------------------

readonly APP_NAME="PVA"
readonly REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"

readonly DEPLOY_DIR="${REPO_ROOT}/deploy"
readonly LINUX_DIR="${DEPLOY_DIR}/linux"
readonly DOCKERFILE="${LINUX_DIR}/Dockerfile"
readonly BUILD_SCRIPT="${LINUX_DIR}/build.sh"

readonly OUTPUT_FOLDER="pva-deploy-linux"
readonly PHASE_NAMES=("Preflight" "Image" "Build" "Summary")

# Overridable via flags.
arch_selection="x86_64"
version_override=""
out_dir=""   # --out; empty means REPO_ROOT
clean_first=false
no_smoke=false
no_appimage=false
build_retries=2
rebuild_image=false
shell_mode=false
dry_run=false

#------------------------------------------------------------------------------
# HELPERS
#------------------------------------------------------------------------------

_die() {
    echo "ERROR: $*" >&2
    exit 1
}

_banner() {
    local msg="$1"
    echo
    echo "▶︎▶︎▶︎ [${APP_NAME}] ${msg}"
    echo
}

_usage() {
    cat <<'EOF'
Usage: ./deploy-linux.sh [options]
  --arch ARCH        x86_64|aarch64|all (default: x86_64)
  --version X        override version (default: _pva/__init__.py __version__)
  --out DIR          parent of the pva-deploy-linux/ output folder (default:
                     repo root); "desktop" is shorthand for ~/Desktop, "~" is
                     expanded. Layout: <out>/pva-deploy-linux/<arch>/build
                     (PyInstaller work tree) and
                     <out>/pva-deploy-linux/<arch>/dist (PVA/ onedir + AppImage)
  --clean            rm -rf <out>/pva-deploy-linux/<arch> first, per selected arch
  --no-smoke         skip the in-container launch smoke tests
  --no-appimage      stop after the PyInstaller build (no AppImage)
  --build-retries N  retry a failed `docker build` up to N times total
                     (default 2), sleeping 10s between attempts
  --rebuild-image    docker build --no-cache
  --shell            drop into an interactive shell in the builder container
                     (same mounts) instead of running build.sh
  --dry-run          run preflight, print resolved config + phases + the
                     docker commands that would run, execute nothing else
  -h, --help         show this help and exit

Phases: Preflight, Image, Build (per arch), Summary.
EOF
}

_resolve_version() {
    if [[ -n "${version_override}" ]]; then
        echo "${version_override}"
        return 0
    fi
    local from_init
    from_init="$(sed -nE 's/^__version__ = "([^"]+)".*/\1/p' "${REPO_ROOT}/_pva/__init__.py" 2>/dev/null || true)"
    if [[ -n "${from_init}" ]]; then
        echo "${from_init}"
        return 0
    fi
    local described
    described="$(cd "${REPO_ROOT}" && git describe --tags --always --dirty 2>/dev/null || true)"
    if [[ -n "${described}" ]]; then
        echo "${described}"
    else
        echo "0.0.0"
    fi
}

# Turn the --out value into an absolute directory. "desktop" (any case)
# means ~/Desktop; a leading "~" is expanded; relative paths are taken
# from the current working directory. Empty means the repo root.
_resolve_out_dir() {
    local raw="$1"
    if [[ -z "${raw}" ]]; then
        echo "${REPO_ROOT}"
        return
    fi
    case "${raw}" in
        [Dd][Ee][Ss][Kk][Tt][Oo][Pp]) raw="${HOME}/Desktop" ;;
        "~") raw="${HOME}" ;;
        "~/"*) raw="${HOME}/${raw#\~/}" ;;
    esac
    if [[ "${raw}" != /* ]]; then
        raw="${PWD}/${raw}"
    fi
    echo "${raw}"
}

# arch -> Docker platform (linux/amd64 | linux/arm64)
_platform_for_arch() {
    case "$1" in
        x86_64) echo "linux/amd64" ;;
        aarch64) echo "linux/arm64" ;;
        *) _die "Unknown arch: $1" ;;
    esac
}

# arch -> base image, chosen by the PySide6 glibc floor: x86_64 ->
# ubuntu:22.04 (glibc 2.35), aarch64 -> ubuntu:24.04 (glibc 2.39).
_base_image_for_arch() {
    case "$1" in
        x86_64) echo "ubuntu:22.04" ;;
        aarch64) echo "ubuntu:24.04" ;;
        *) _die "Unknown arch: $1" ;;
    esac
}

# Expand --arch's value into the list of arches to build, one per line
# (IFS is $'\n\t' globally, not the default space/tab/newline, so
# newline-separated output is what word-splits cleanly below).
_arches_for_selection() {
    case "${arch_selection}" in
        x86_64) printf '%s\n' "x86_64" ;;
        aarch64) printf '%s\n' "aarch64" ;;
        all) printf '%s\n' "x86_64" "aarch64" ;;
        *) _die "--arch must be one of: x86_64, aarch64, all (got: ${arch_selection})" ;;
    esac
}

#------------------------------------------------------------------------------
# ARGUMENT PARSING
#------------------------------------------------------------------------------

while [[ $# -gt 0 ]]; do
    case "$1" in
        --arch)
            [[ $# -ge 2 ]] || _die "--arch requires a value"
            arch_selection="$2"
            shift 2
            ;;
        --version)
            [[ $# -ge 2 ]] || _die "--version requires a value"
            version_override="$2"
            shift 2
            ;;
        --out)
            [[ $# -ge 2 ]] || _die "--out requires a value"
            out_dir="$2"
            shift 2
            ;;
        --clean)
            clean_first=true
            shift
            ;;
        --no-smoke)
            no_smoke=true
            shift
            ;;
        --no-appimage)
            no_appimage=true
            shift
            ;;
        --build-retries)
            [[ $# -ge 2 ]] || _die "--build-retries requires a value"
            build_retries="$2"
            shift 2
            ;;
        --rebuild-image)
            rebuild_image=true
            shift
            ;;
        --shell)
            shell_mode=true
            shift
            ;;
        --dry-run)
            dry_run=true
            shift
            ;;
        -h|--help)
            _usage
            exit 0
            ;;
        *)
            echo "Unknown option: $1" >&2
            _usage >&2
            exit 1
            ;;
    esac
done

# Validate --arch up front (also used by --help-adjacent error paths).
case "${arch_selection}" in
    x86_64|aarch64|all) ;;
    *) _die "--arch must be one of: x86_64, aarch64, all (got: ${arch_selection})" ;;
esac

case "${build_retries}" in
    ''|*[!0-9]*) _die "--build-retries must be a positive integer (got: ${build_retries})" ;;
esac
[[ "${build_retries}" -ge 1 ]] || _die "--build-retries must be a positive integer (got: ${build_retries})"

readonly PVA_VERSION="$(_resolve_version)"
readonly OUT_ROOT="$(_resolve_out_dir "${out_dir}")"
readonly OUT_ROOT_FOLDER="${OUT_ROOT}/${OUTPUT_FOLDER}"

#------------------------------------------------------------------------------
# PHASE: Preflight — CLI check only under --dry-run (no daemon contact).
#------------------------------------------------------------------------------

phase_preflight() {
    _banner "Preflight"

    command -v docker &>/dev/null || _die "Required tool not found on PATH: docker"
    echo "✔︎ Found docker on PATH"

    [[ -f "${DOCKERFILE}" ]] || _die "Dockerfile not found: ${DOCKERFILE}"
    [[ -f "${BUILD_SCRIPT}" ]] || _die "Build script not found: ${BUILD_SCRIPT}"
    echo "✔︎ Found ${DOCKERFILE}, ${BUILD_SCRIPT}"

    if ${dry_run}; then
        echo "✔︎ --dry-run: skipping 'docker info' and emulation probe (no daemon contact)"
        return 0
    fi

    docker info &>/dev/null \
        || _die "Docker daemon not reachable ('docker info' failed). Start Docker Desktop and try again."
    echo "✔︎ Docker daemon is reachable"

    local host_arch host_docker_arch arch platform base_image
    host_arch="$(uname -m)"
    for arch in $(_arches_for_selection); do
        [[ "${arch}" == "${host_arch}" ]] && continue
        platform="$(_platform_for_arch "${arch}")"
        base_image="$(_base_image_for_arch "${arch}")"
        echo "✔︎ Probing emulation for ${platform} (target arch ${arch} != host arch ${host_arch})..."
        host_docker_arch="$(docker run --rm --platform "${platform}" "${base_image}" uname -m 2>/dev/null || true)"
        if [[ "${host_docker_arch}" != "${arch}" ]]; then
            _die "Emulation for ${platform} is not available (docker run --platform ${platform} ${base_image} uname -m failed or returned '${host_docker_arch}'). On Apple Silicon, enable Docker Desktop Settings > General > 'Use Rosetta for x86_64/amd64 emulation on Apple Silicon', or ensure QEMU binfmt handlers are registered. See deploy/linux/README.md."
        fi
        echo "✔︎ Emulation for ${platform} works (uname -m reports ${host_docker_arch})"
    done
}

#------------------------------------------------------------------------------
# PHASE: Image
#------------------------------------------------------------------------------

phase_image() {
    local arch="$1" platform="$2" base_image="$3" tag="$4"

    _banner "Image (${arch})"

    # Build the command array incrementally (never expand a possibly-empty
    # array with "${arr[@]}" -- bash 3.2, macOS's default /bin/bash, treats
    # that as an unbound-variable error under `set -u`).
    local -a cmd=(docker build --platform "${platform}" --build-arg "BASE_IMAGE=${base_image}" -t "${tag}")
    ${rebuild_image} && cmd+=("--no-cache")
    cmd+=(-f "${DOCKERFILE}" "${DEPLOY_DIR}")
    echo "✔︎ ${cmd[*]}"

    local attempt=1
    while true; do
        if "${cmd[@]}"; then
            echo "✔︎ Built image ${tag} (attempt ${attempt}/${build_retries})"
            break
        fi
        if [[ "${attempt}" -ge "${build_retries}" ]]; then
            _die "docker build failed for ${arch} after ${attempt} attempt(s)"
        fi
        echo "⚠︎  docker build failed for ${arch} (attempt ${attempt}/${build_retries}); retrying in 10s..." >&2
        sleep 10
        attempt=$((attempt + 1))
    done
}

#------------------------------------------------------------------------------
# PHASE: Build (per arch)
#------------------------------------------------------------------------------

phase_build() {
    local arch="$1" platform="$2" tag="$3"

    _banner "Build (${arch})"

    local arch_out="${OUT_ROOT_FOLDER}/${arch}"
    if ${clean_first}; then
        echo "✔︎ --clean: removing ${arch_out}"
        rm -rf "${arch_out}"
    fi
    mkdir -p "${arch_out}"

    local -a cmd
    if ${shell_mode}; then
        cmd=(docker run --rm -it --platform "${platform}"
            -v "${REPO_ROOT}:/src:ro" -v "${arch_out}:/out"
            -e "PVA_VERSION=${PVA_VERSION}" -e "PVA_ARCH=${arch}"
            "${tag}" bash)
    else
        cmd=(docker run --rm --platform "${platform}"
            -v "${REPO_ROOT}:/src:ro" -v "${arch_out}:/out"
            -e "PVA_VERSION=${PVA_VERSION}" -e "PVA_ARCH=${arch}"
            "${tag}" bash /src/deploy/linux/build.sh)
        # Append optional flags one at a time -- see the Image phase's
        # comment on why an empty "${arr[@]}" is never expanded here.
        ${no_smoke} && cmd+=("--no-smoke")
        ${no_appimage} && cmd+=("--no-appimage")
    fi

    echo "✔︎ ${cmd[*]}"
    "${cmd[@]}" || _die "Container build failed for ${arch}"
}

#------------------------------------------------------------------------------
# PHASE: Summary
#------------------------------------------------------------------------------

phase_summary() {
    local -a arches=("$@")
    _banner "Summary"

    local arch appimage
    for arch in "${arches[@]}"; do
        appimage="${OUT_ROOT_FOLDER}/${arch}/dist/${APP_NAME}-${PVA_VERSION}-${arch}.AppImage"
        echo "Arch:            ${arch}"
        if [[ -f "${appimage}" ]]; then
            echo "  AppImage:      ${appimage}"
            echo "  size:          $(du -sh "${appimage}" 2>/dev/null | cut -f1)"
        else
            echo "  AppImage:      not built (see --no-appimage)"
        fi
    done
    echo "Version:         ${PVA_VERSION}"
}

#------------------------------------------------------------------------------
# MAIN
#------------------------------------------------------------------------------

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  PVA Linux Deployment (via Docker)"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo

phase_preflight

ARCHES=($(_arches_for_selection))

if ${dry_run}; then
    echo
    echo "Dry run — resolved configuration:"
    echo "  App name:         ${APP_NAME}"
    echo "  Version:          ${PVA_VERSION}"
    echo "  Arch selection:   ${arch_selection} ($(IFS=,; echo "${ARCHES[*]}"))"
    echo "  --clean:          ${clean_first}"
    echo "  --no-smoke:       ${no_smoke}"
    echo "  --no-appimage:    ${no_appimage}"
    echo "  Build retries:    ${build_retries}"
    echo "  --rebuild-image:  ${rebuild_image}"
    echo "  --shell:          ${shell_mode}"
    echo "  REPO_ROOT:        ${REPO_ROOT}"
    echo "  Output folder:    ${OUT_ROOT_FOLDER}"
    for arch in "${ARCHES[@]}"; do
        echo "    ${arch} build dir: ${OUT_ROOT_FOLDER}/${arch}/build"
        echo "    ${arch} dist dir:  ${OUT_ROOT_FOLDER}/${arch}/dist"
    done
    echo
    echo "Phases:"
    for phase in "${PHASE_NAMES[@]}"; do
        echo "  - ${phase}"
    done
    echo
    echo "Docker commands that would run:"
    for arch in "${ARCHES[@]}"; do
        platform="$(_platform_for_arch "${arch}")"
        base_image="$(_base_image_for_arch "${arch}")"
        tag="pva-linux-builder:${arch}"
        arch_out="${OUT_ROOT_FOLDER}/${arch}"

        cache_flags=""
        ${rebuild_image} && cache_flags=" --no-cache"
        echo "  docker build --platform ${platform} --build-arg BASE_IMAGE=${base_image} -t ${tag}${cache_flags} -f ${DOCKERFILE} ${DEPLOY_DIR}"

        build_flags=""
        ${no_smoke} && build_flags="${build_flags} --no-smoke"
        ${no_appimage} && build_flags="${build_flags} --no-appimage"
        if ${shell_mode}; then
            echo "  docker run --rm -it --platform ${platform} -v ${REPO_ROOT}:/src:ro -v ${arch_out}:/out -e PVA_VERSION=${PVA_VERSION} -e PVA_ARCH=${arch} ${tag} bash"
        else
            echo "  docker run --rm --platform ${platform} -v ${REPO_ROOT}:/src:ro -v ${arch_out}:/out -e PVA_VERSION=${PVA_VERSION} -e PVA_ARCH=${arch} ${tag} bash /src/deploy/linux/build.sh${build_flags}"
        fi
    done
    echo
    echo "Dry run complete. Nothing was built or packaged."
    exit 0
fi

for arch in "${ARCHES[@]}"; do
    platform="$(_platform_for_arch "${arch}")"
    base_image="$(_base_image_for_arch "${arch}")"
    tag="pva-linux-builder:${arch}"
    phase_image "${arch}" "${platform}" "${base_image}" "${tag}"
    phase_build "${arch}" "${platform}" "${tag}"
done

phase_summary "${ARCHES[@]}"

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  DEPLOYMENT COMPLETE: ${APP_NAME} ($(IFS=,; echo "${ARCHES[*]}"))"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo

exit 0
