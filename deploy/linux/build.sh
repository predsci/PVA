#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# build.sh — in-container build of the PVA Linux AppImage
# ─────────────────────────────────────────────────────────────────────────────
#
# Runs INSIDE the pva-linux-builder image (started by ../../deploy-linux.sh);
# not meant to be run bare on a developer's Linux box, though it will work
# there too provided pyinstaller/xvfb-run/appimagetool are on PATH and the
# pyvisual-apps-deploy conda env (deploy/environment.yml) is active.
#
# Env vars:
#   PVA_VERSION       required; app version stamped into the AppImage filename
#   PVA_ARCH          x86_64|aarch64 (default: uname -m)
#   OUT_DIR           output root (default: /out); build/ = PyInstaller work
#                     tree, dist/ = PVA/ onedir + the .AppImage
#   SRC_DIR           repo root (default: /src)
#   APPIMAGE_RUNTIME  runtime binary handed to appimagetool via
#                     --runtime-file (default: /opt/appimagetool/runtime,
#                     baked into the builder image)
#
# Flags:
#   --no-smoke      skip both smoke-test checks (onedir + AppImage)
#   --no-appimage   stop after Build (no AppImage phase)
#   --dry-run       print resolved config + phase list, execute nothing else
#   -h, --help      show this help and exit
#
# Phases: Preflight, Environment, Icon, Build, Smoke test, AppImage, Summary.
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail
IFS=$'\n\t'

readonly APP_NAME="PVA"
readonly PHASE_NAMES=("Preflight" "Environment" "Icon" "Build" "Smoke test" "AppImage" "Summary")

pva_version="${PVA_VERSION:-}"
pva_arch="${PVA_ARCH:-$(uname -m)}"
out_dir="${OUT_DIR:-/out}"
src_dir="${SRC_DIR:-/src}"
appimage_runtime="${APPIMAGE_RUNTIME:-/opt/appimagetool/runtime}"

no_smoke=false
no_appimage=false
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
Usage: build.sh [options]
  (env) PVA_VERSION   required; app version stamped into the AppImage filename
  (env) PVA_ARCH      x86_64|aarch64 (default: uname -m)
  (env) OUT_DIR       output root (default: /out)
  (env) SRC_DIR       repo root (default: /src)
  --no-smoke          skip both smoke-test checks (onedir + AppImage)
  --no-appimage       stop after Build (no AppImage phase)
  --dry-run           print resolved config + phase list, execute nothing else
  -h, --help          show this help and exit

Phases: Preflight, Environment, Icon, Build, Smoke test, AppImage, Summary.
EOF
}

#------------------------------------------------------------------------------
# ARGUMENT PARSING
#------------------------------------------------------------------------------

while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-smoke)
            no_smoke=true
            shift
            ;;
        --no-appimage)
            no_appimage=true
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

[[ -n "${pva_version}" ]] || _die "PVA_VERSION is required (export it before running build.sh)"

readonly PVA_VERSION="${pva_version}"
export PVA_VERSION   # deploy/pva.spec reads this from the environment (see phase_build)
readonly PVA_ARCH="${pva_arch}"
readonly OUT_DIR="${out_dir}"
readonly SRC_DIR="${src_dir}"
readonly APPIMAGE_RUNTIME="${appimage_runtime}"

readonly BUILD_DIR="${OUT_DIR}/build"
readonly DIST_DIR="${OUT_DIR}/dist"
readonly SPEC_FILE="${SRC_DIR}/deploy/pva.spec"
readonly ENTRY_POINT="${SRC_DIR}/deploy/pva_entry.py"
readonly MAKE_ICNS="${SRC_DIR}/deploy/icon/make_icns.py"
readonly ICON_SOURCE="${SRC_DIR}/deploy/icon/pyvisual-logo.png"
readonly APPRUN_SOURCE="${SRC_DIR}/deploy/linux/AppRun"
readonly DESKTOP_SOURCE="${SRC_DIR}/deploy/linux/pva.desktop"
readonly MIME_SOURCE="${SRC_DIR}/deploy/linux/pva.xml"
readonly METAINFO_SOURCE="${SRC_DIR}/deploy/linux/pva.appdata.xml"

readonly APP_BINARY="${DIST_DIR}/${APP_NAME}/${APP_NAME}"
readonly APPDIR="${BUILD_DIR}/${APP_NAME}.AppDir"
readonly APPIMAGE_PATH="${DIST_DIR}/${APP_NAME}-${PVA_VERSION}-${PVA_ARCH}.AppImage"

#------------------------------------------------------------------------------
# PHASE 1: Preflight
#------------------------------------------------------------------------------

phase_preflight() {
    _banner "Preflight"

    [[ -f "${ENTRY_POINT}" ]] || _die "Entry point not found: ${ENTRY_POINT}"
    [[ -f "${SPEC_FILE}" ]] || _die "PyInstaller spec not found: ${SPEC_FILE}"
    [[ -f "${ICON_SOURCE}" ]] || _die "Icon source not found: ${ICON_SOURCE}"
    echo "✔︎ Found ${ENTRY_POINT}, ${SPEC_FILE}, ${ICON_SOURCE}"

    if ${dry_run}; then
        echo "✔︎ --dry-run: skipping container-arch and PATH checks (pyinstaller/xvfb-run/appimagetool/extract_appimage.sh/unsquashfs) and the runtime-file check"
        return 0
    fi

    local host_arch
    host_arch="$(uname -m)"
    [[ "${host_arch}" == "${PVA_ARCH}" ]] \
        || _die "PVA_ARCH=${PVA_ARCH} does not match container arch ${host_arch}"
    echo "✔︎ Container arch matches PVA_ARCH (${PVA_ARCH})"

    local tool
    for tool in pyinstaller xvfb-run appimagetool extract_appimage.sh unsquashfs; do
        command -v "${tool}" &>/dev/null \
            || _die "Required tool not found on PATH: ${tool}"
    done
    echo "✔︎ Found required tools: pyinstaller, xvfb-run, appimagetool, extract_appimage.sh, unsquashfs"

    [[ -f "${APPIMAGE_RUNTIME}" ]] \
        || _die "AppImage runtime file not found: ${APPIMAGE_RUNTIME} (set APPIMAGE_RUNTIME, or check the image build baked /opt/appimagetool/runtime)"
    echo "✔︎ Found AppImage runtime file: ${APPIMAGE_RUNTIME}"
}

#------------------------------------------------------------------------------
# PHASE 2: Environment
#------------------------------------------------------------------------------

phase_environment() {
    _banner "Environment"

    PYTHONPATH="${SRC_DIR}" python -c "import PyInstaller, _pva" \
        || _die "Sanity import failed: 'import PyInstaller, _pva'"
    echo "✔︎ PyInstaller and _pva import cleanly"

    python --version
    python -c "import PyInstaller; print('PyInstaller', PyInstaller.__version__)"
}

#------------------------------------------------------------------------------
# PHASE 3: Icon
#------------------------------------------------------------------------------

phase_icon() {
    _banner "Icon"

    mkdir -p "${BUILD_DIR}"
    python "${MAKE_ICNS}" --source "${ICON_SOURCE}" --png "${BUILD_DIR}/pva.png" --size 256 \
        || _die "Icon generation failed"
    echo "✔︎ Wrote ${BUILD_DIR}/pva.png"
}

#------------------------------------------------------------------------------
# PHASE 4: Build
#------------------------------------------------------------------------------

phase_build() {
    _banner "Build"

    (
        cd "${SRC_DIR}"
        # PyInstaller's binary dependency walk resolves shared libraries
        # via the dynamic linker's normal search order, which finds the
        # base image's *system* libssl/libcrypto (Ubuntu's OpenSSL 3.0)
        # before the conda env's own copies -- but conda's libcurl (and
        # transitively h5py/libhdf5) were built against a newer OpenSSL
        # (3.2+) and need its symbols (OPENSSL_3.2.0). Putting the conda
        # env's lib dir first here, for this invocation only, makes
        # PyInstaller bundle the matching libssl/libcrypto instead; it
        # is deliberately not set in the Dockerfile's ENV, which would
        # leak it into the smoke test and mask exactly this bug.
        env_lib="$(python -c 'import sys; print(sys.prefix)')/lib"
        export LD_LIBRARY_PATH="${env_lib}:${LD_LIBRARY_PATH:-}"
        echo "✔︎ LD_LIBRARY_PATH for PyInstaller: ${LD_LIBRARY_PATH}"
        pyinstaller --noconfirm --clean \
            --distpath "${DIST_DIR}" --workpath "${BUILD_DIR}" "${SPEC_FILE}"
    ) || _die "pyinstaller failed"

    [[ -x "${APP_BINARY}" ]] \
        || _die "Expected executable not found: ${APP_BINARY}"
    echo "✔︎ Built ${DIST_DIR}/${APP_NAME}/ (version ${PVA_VERSION})"
}

#------------------------------------------------------------------------------
# Shared smoke-test runner: $1 = label, $2... = command to launch the
# binary. PVA_SMOKE_TEST=1 and a fresh PVA_HOME are exported by the
# caller-provided command.
#------------------------------------------------------------------------------

_run_smoke_test() {
    local label="$1"
    shift

    local smoke_home
    smoke_home="$(mktemp -d "${TMPDIR:-/tmp}/pva-smoke-XXXXXX")"
    # xvfb-run's own script runs the wrapped command as `"$@" 2>&1` --
    # it merges the command's stderr into its own stdout internally,
    # before we ever see it -- so a separate stderr redirect here just
    # silently captures nothing. Everything (stdout + stderr of the app)
    # lands on this one combined log instead.
    local output_log="${smoke_home}/output.log"
    local timeout_s=600

    echo "✔︎ Launching ${label} in smoke-test mode (PVA_HOME=${smoke_home}, timeout ${timeout_s}s)"

    local exit_code=0
    timeout "${timeout_s}" env PVA_HOME="${smoke_home}" PVA_SMOKE_TEST=1 \
        LIBGL_ALWAYS_SOFTWARE=1 \
        xvfb-run -a -s "-screen 0 1280x800x24" \
        "$@" >"${output_log}" 2>&1 || exit_code=$?

    if [[ "${exit_code}" -eq 0 ]] && grep -q "PVA_SMOKE_OK" "${output_log}"; then
        echo "✔︎ Smoke test passed for ${label} (exit 0, PVA_SMOKE_OK marker found)"
        rm -rf "${smoke_home}"
    else
        echo "✘  Smoke test failed for ${label} (exit ${exit_code}, PVA_SMOKE_OK marker $(grep -q "PVA_SMOKE_OK" "${output_log}" && echo found || echo missing)). Last 60 lines of output:" >&2
        tail -n 60 "${output_log}" >&2 || true

        # The container is --rm'd on exit, taking its /tmp (and
        # smoke_home) with it -- copy the log out to the bind-mounted
        # /out before dying so it survives on the host for inspection.
        local persist_dir="${OUT_DIR}/build/smoke-$(basename "${label}")"
        mkdir -p "${persist_dir}" 2>/dev/null || true
        cp "${output_log}" "${persist_dir}/output.log" 2>/dev/null || true
        echo "✘  Full smoke-test log copied to ${persist_dir}/output.log" >&2

        _die "Smoke test failed for ${label} (log copied to ${persist_dir}/output.log)"
    fi
}

#------------------------------------------------------------------------------
# PHASE 5: Smoke test (onedir)
#------------------------------------------------------------------------------

phase_smoke_test() {
    _banner "Smoke test"

    if ${no_smoke}; then
        echo "✔︎ --no-smoke: skipping launch smoke test"
        return 0
    fi

    [[ -x "${APP_BINARY}" ]] || _die "App binary not found or not executable: ${APP_BINARY}"
    _run_smoke_test "${APP_BINARY}" "${APP_BINARY}"
}

#------------------------------------------------------------------------------
# PHASE 6: AppImage
#------------------------------------------------------------------------------

phase_appimage() {
    _banner "AppImage"

    if ${no_appimage}; then
        echo "✔︎ --no-appimage: stopping after Build"
        return 0
    fi

    rm -rf "${APPDIR}"
    mkdir -p "${APPDIR}/usr/bin" "${APPDIR}/usr/share/applications" \
        "${APPDIR}/usr/share/icons/hicolor/256x256/apps" \
        "${APPDIR}/usr/share/mime/packages" "${APPDIR}/usr/share/metainfo"

    cp "${APPRUN_SOURCE}" "${APPDIR}/AppRun"
    chmod +x "${APPDIR}/AppRun"
    cp "${DESKTOP_SOURCE}" "${APPDIR}/pva.desktop"
    cp "${DESKTOP_SOURCE}" "${APPDIR}/usr/share/applications/pva.desktop"
    cp "${MIME_SOURCE}" "${APPDIR}/usr/share/mime/packages/pva.xml"
    cp "${METAINFO_SOURCE}" "${APPDIR}/usr/share/metainfo/pva.appdata.xml"
    cp "${BUILD_DIR}/pva.png" "${APPDIR}/pva.png"
    cp "${BUILD_DIR}/pva.png" "${APPDIR}/usr/share/icons/hicolor/256x256/apps/pva.png"
    ln -sf pva.png "${APPDIR}/.DirIcon"
    cp -r "${DIST_DIR}/${APP_NAME}" "${APPDIR}/usr/bin/${APP_NAME}"

    mkdir -p "${DIST_DIR}"
    rm -f "${APPIMAGE_PATH}"
    # appimagetool's own runtime stub is a static-PIE ELF with no INTERP
    # segment, which an emulator refuses to execute at all ("Exec format
    # error") -- so it is never run here. --runtime-file instead has
    # appimagetool read and mksquashfs the AppDir, then concatenate the
    # given runtime binary (baked into the image; see the Dockerfile) in
    # front of the squashfs image itself, without executing that runtime.
    # Packaging this way is identical natively and under emulation.
    ARCH="${PVA_ARCH}" appimagetool --runtime-file "${APPIMAGE_RUNTIME}" "${APPDIR}" "${APPIMAGE_PATH}" \
        || _die "appimagetool failed"
    [[ -f "${APPIMAGE_PATH}" ]] || _die "Expected AppImage not found: ${APPIMAGE_PATH}"
    chmod +x "${APPIMAGE_PATH}"
    echo "✔︎ Built ${APPIMAGE_PATH}"

    if ${no_smoke}; then
        echo "✔︎ --no-smoke: skipping AppImage smoke test"
        return 0
    fi

    # The produced AppImage carries the same static-PIE runtime stub, so
    # launching it directly would hit the same emulation failure appimagetool
    # itself avoided above. Extract its payload with extract_appimage.sh
    # instead (the same extraction its own self-extracting launch mode
    # performs internally, without ever executing the runtime stub) and
    # launch the extracted AppRun directly.
    local appimage_smoke_dir="${BUILD_DIR}/appimage-smoke"
    extract_appimage.sh "${APPIMAGE_PATH}" "${appimage_smoke_dir}" \
        || _die "extract_appimage.sh failed for ${APPIMAGE_PATH}"
    _run_smoke_test "${APPIMAGE_PATH}" "${appimage_smoke_dir}/AppRun"
    rm -rf "${appimage_smoke_dir}"
}

#------------------------------------------------------------------------------
# PHASE 7: Summary
#------------------------------------------------------------------------------

phase_summary() {
    _banner "Summary"

    echo "Onedir:          ${DIST_DIR}/${APP_NAME}"
    if [[ -d "${DIST_DIR}/${APP_NAME}" ]]; then
        echo "  size:          $(du -sh "${DIST_DIR}/${APP_NAME}" 2>/dev/null | cut -f1)"
    fi
    if ! ${no_appimage} && [[ -f "${APPIMAGE_PATH}" ]]; then
        echo "AppImage:        ${APPIMAGE_PATH}"
        echo "  size:          $(du -sh "${APPIMAGE_PATH}" 2>/dev/null | cut -f1)"
    fi
    echo "Version:         ${PVA_VERSION}"
    echo "Arch:            ${PVA_ARCH}"
}

#------------------------------------------------------------------------------
# MAIN
#------------------------------------------------------------------------------

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  PVA Linux Deployment (${PVA_ARCH})"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo

phase_preflight

if ${dry_run}; then
    echo
    echo "Dry run — resolved configuration:"
    echo "  App name:         ${APP_NAME}"
    echo "  Version:          ${PVA_VERSION}"
    echo "  Arch:             ${PVA_ARCH}"
    echo "  SRC_DIR:          ${SRC_DIR}"
    echo "  OUT_DIR:          ${OUT_DIR}"
    echo "    build dir:      ${BUILD_DIR}"
    echo "    dist dir:       ${DIST_DIR}"
    echo "  --no-smoke:       ${no_smoke}"
    echo "  --no-appimage:    ${no_appimage}"
    echo "  Runtime file:     ${APPIMAGE_RUNTIME}"
    echo "  Would produce:    ${APPIMAGE_PATH}"
    echo
    echo "Phases:"
    for phase in "${PHASE_NAMES[@]}"; do
        echo "  - ${phase}"
    done
    echo
    echo "Dry run complete. Nothing was built or packaged."
    exit 0
fi

phase_environment
phase_icon
phase_build
phase_smoke_test
phase_appimage
phase_summary

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  DEPLOYMENT COMPLETE: ${APP_NAME} (${PVA_ARCH})"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo

exit 0
