#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# deploy.sh — build, sign, and package PVA.app + a DMG installer (macOS)
# ─────────────────────────────────────────────────────────────────────────────
#
# Usage: ./deploy.sh [options]
#   --arch ARCH        arm64|x86_64 (default: host arch, from `uname -m`).
#                       A foreign arch runs pyinstaller and the smoke test
#                       under Rosetta (`arch -<arch>`) and requires it to be
#                       installed (`softwareupdate --install-rosetta`).
#   --variant NAME     macos15|macos12 (default: macos15). Names the macOS
#                       floor the bundle is built for: macos15 = PySide6
#                       6.11.1, LSMinimumSystemVersion 15.0
#                       (deploy/environment.yml); macos12 = PySide6 6.9.3,
#                       LSMinimumSystemVersion 12.0
#                       (deploy/environment-macos12.yml).
#   --env NAME         conda env to build in (default pyvisual-apps-deploy
#                       on the host arch, pyvisual-apps-deploy-<arch>
#                       otherwise, plus a -macos12 suffix for that variant;
#                       created/updated from the variant's recipe)
#   --env-only         stop after the Environment phase (create/update the
#                       conda env, then exit)
#   --skip-env         do not create/update the env, just activate it
#   --identity ID      codesign identity (default: $PVA_SIGN_IDENTITY, else
#                      "-" = ad-hoc)
#   --notarize PROFILE notarytool keychain profile (default:
#                      $PVA_NOTARY_PROFILE); required with a Developer ID
#                      identity
#   --version X        override version (default: _pva/__init__.py __version__)
#   --no-dmg           stop after notarizing the app
#   --no-smoke         skip the launch smoke test
#   --smoke-timeout N  hang-safety ceiling for the smoke test, in seconds
#                      (default: 180 on the host arch, 900 under Rosetta --
#                      a fresh bundle's first Rosetta launch does AOT
#                      translation plus matplotlib font-cache building,
#                      which alone can take minutes)
#   --out DIR          parent of the pva-deploy/ output folder (default:
#                      repo root); "desktop" is shorthand for ~/Desktop,
#                      "~" is expanded. Layout:
#                      <out>/pva-deploy/<arch>-<variant>/build
#                      (PyInstaller work tree) and
#                      <out>/pva-deploy/<arch>-<variant>/dist (PVA.app +
#                      PVA-<version>-<arch>-<variant>.dmg)
#   --clean            rm -rf <out>/pva-deploy/<arch>-<variant> first
#   --dry-run          run preflight, print resolved config + phase list,
#                      execute nothing else (no conda activation required)
#   -h, --help         show this help and exit
#
# Phases: Preflight, Environment, Icon, Build, Audit, Sign, Smoke test,
# Notarize, DMG, Summary. Audit fails the run when any Mach-O in the built
# bundle is stamped for a newer macOS than the bundle's
# LSMinimumSystemVersion (deploy/check_min_os.py).
#
# See deploy/README.md for details (signing and notarization, per-arch
# output layout, how to regenerate the icon).
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail
IFS=$'\n\t'

# ------------------------------------------------------------------------
# GLOBALS (resolved before argument parsing so --dry-run and --help never
# need to touch conda)
# ------------------------------------------------------------------------

readonly APP_NAME="PVA"
readonly BUNDLE_ID="com.predsci.pva"
readonly REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
readonly HOST_ARCH="$(uname -m)"

readonly DEPLOY_DIR="${REPO_ROOT}/deploy"
readonly ICON_DIR="${DEPLOY_DIR}/icon"
# Must match DEFAULT_SOURCE in deploy/icon/make_icns.py.
readonly ICON_SOURCE="${ICON_DIR}/pyvisual-logo.png"
readonly ICON_ICNS="${ICON_DIR}/pva.icns"
readonly SPEC_FILE="${DEPLOY_DIR}/pva.spec"
readonly ENTITLEMENTS_FILE="${DEPLOY_DIR}/entitlements.plist"
readonly CHECK_MIN_OS="${DEPLOY_DIR}/check_min_os.py"
readonly ENTRY_POINT="${REPO_ROOT}/_pva/run.py"


# Everything the build writes goes under one folder,
# <out>/pva-deploy/<arch>-<variant>/ (build/ = PyInstaller work tree,
# dist/ = PVA.app + DMG) -- per-arch and per-variant so builds can coexist
# without clobbering each other. OUT_DIR, DIST_DIR, BUILD_DIR and
# DMG_STAGING_DIR are set after argument parsing because --out, --arch and
# --variant all move them.
readonly OUTPUT_FOLDER="pva-deploy"

readonly PHASE_NAMES=("Preflight" "Environment" "Icon" "Build" "Audit" "Sign" "Smoke test" "Notarize" "DMG" "Summary")

# macOS-floor variants: the name is the floor, and everything else (recipe,
# plist LSMinimumSystemVersion, default env suffix) is looked up from it.
readonly VARIANT_NAMES=("macos15" "macos12")

_variant_recipe() {
    case "$1" in
        macos15) echo "environment.yml" ;;
        macos12) echo "environment-macos12.yml" ;;
        *) _die "Unknown variant: $1" ;;
    esac
}

_variant_floor() {
    case "$1" in
        macos15) echo "15.0" ;;
        macos12) echo "12.0" ;;
        *) _die "Unknown variant: $1" ;;
    esac
}

_variant_env_suffix() {
    case "$1" in
        macos15) echo "" ;;
        macos12) echo "-macos12" ;;
        *) _die "Unknown variant: $1" ;;
    esac
}

# Overridable via flags.
arch_selection="${HOST_ARCH}"
variant_selection="macos15"
env_name=""   # --env; empty means the arch-appropriate default (see below)
env_only=false
skip_env=false
sign_identity="${PVA_SIGN_IDENTITY:--}"
notary_profile="${PVA_NOTARY_PROFILE:-}"
version_override=""
no_dmg=false
no_smoke=false
smoke_timeout=""   # --smoke-timeout; empty means the arch-appropriate default
clean_first=false
out_dir=""   # --out; empty means REPO_ROOT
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
Usage: ./deploy.sh [options]
  --arch ARCH        arm64|x86_64 (default: host arch, from `uname -m`).
                     A foreign arch runs pyinstaller and the smoke test
                     under Rosetta (`arch -<arch>`) and requires it to be
                     installed (`softwareupdate --install-rosetta`).
  --variant NAME     macos15|macos12 (default: macos15). Names the macOS
                     floor the bundle is built for: macos15 = PySide6
                     6.11.1, LSMinimumSystemVersion 15.0
                     (deploy/environment.yml); macos12 = PySide6 6.9.3,
                     LSMinimumSystemVersion 12.0
                     (deploy/environment-macos12.yml).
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
                     "~" is expanded. Layout:
                     <out>/pva-deploy/<arch>-<variant>/build
                     (PyInstaller work tree) and
                     <out>/pva-deploy/<arch>-<variant>/dist (PVA.app +
                     PVA-<version>-<arch>-<variant>.dmg)
  --clean            rm -rf <out>/pva-deploy/<arch>-<variant> first
  --dry-run          run preflight, print resolved config + phase list,
                     execute nothing else
  -h, --help         show this help and exit

Phases: Preflight, Environment, Icon, Build, Audit, Sign, Smoke test,
Notarize, DMG, Summary.
EOF
}

# Submits SUBMIT_PATH to the Apple notary service, waits for the verdict, and
# staples the ticket to STAPLE_PATH (the same path for a DMG; for the app the
# submission is a zip of it). A verdict other than Accepted prints Apple's
# log and aborts.
_notarize_and_staple() {
    local submit_path="$1" staple_path="$2"
    local log_file="${BUILD_DIR}/notary-$(basename "${submit_path}").log"
    mkdir -p "${BUILD_DIR}"

    echo "✔︎ Submitting ${submit_path} to the notary service (this can take several minutes)"
    local rc=0
    xcrun notarytool submit "${submit_path}" \
        --keychain-profile "${notary_profile}" --wait --timeout 30m 2>&1 \
        | tee "${log_file}" || rc=$?

    local submission_id status
    submission_id="$(sed -nE 's/^[[:space:]]*id:[[:space:]]*([^[:space:]]+).*/\1/p' "${log_file}" | head -n 1)"
    status="$(sed -nE 's/^[[:space:]]*status:[[:space:]]*(.*[^[:space:]])[[:space:]]*$/\1/p' "${log_file}" | tail -n 1)"

    if [[ "${rc}" -ne 0 || "${status}" != "Accepted" ]]; then
        if [[ -n "${submission_id}" ]]; then
            xcrun notarytool log "${submission_id}" \
                --keychain-profile "${notary_profile}" || true
        fi
        _die "Notarization of ${submit_path} failed (status: ${status:-unknown}); log: ${log_file}"
    fi
    echo "✔︎ Notarization accepted for ${submit_path} (id ${submission_id})"

    xcrun stapler staple "${staple_path}" \
        || _die "stapler staple failed for ${staple_path}"
    xcrun stapler validate "${staple_path}" \
        || _die "stapler validate failed for ${staple_path}"
    echo "✔︎ Stapled and validated ${staple_path}"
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

# arch -> conda subdir (CONDA_SUBDIR / `conda config --set subdir`).
_conda_subdir_for_arch() {
    case "$1" in
        arm64) echo "osx-arm64" ;;
        x86_64) echo "osx-64" ;;
        *) _die "Unknown arch: $1" ;;
    esac
}

# (target arch, host arch, variant) -> default conda env name: the plain
# name on the host arch (matches every existing env/build folder), an
# arch-suffixed name otherwise so a native and a foreign-arch env can
# coexist, then the variant's suffix so each variant gets its own env.
_default_env_for_arch() {
    local target="$1" host="$2" variant="$3" suffix
    suffix="$(_variant_env_suffix "${variant}")"
    if [[ "${target}" == "${host}" ]]; then
        echo "pyvisual-apps-deploy${suffix}"
    else
        echo "pyvisual-apps-deploy-${target}${suffix}"
    fi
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
        --variant)
            [[ $# -ge 2 ]] || _die "--variant requires a value"
            variant_selection="$2"
            shift 2
            ;;
        --env)
            [[ $# -ge 2 ]] || _die "--env requires a value"
            env_name="$2"
            shift 2
            ;;
        --env-only)
            env_only=true
            shift
            ;;
        --skip-env)
            skip_env=true
            shift
            ;;
        --identity)
            [[ $# -ge 2 ]] || _die "--identity requires a value"
            sign_identity="$2"
            shift 2
            ;;
        --notarize)
            [[ $# -ge 2 ]] || _die "--notarize requires a value"
            notary_profile="$2"
            shift 2
            ;;
        --version)
            [[ $# -ge 2 ]] || _die "--version requires a value"
            version_override="$2"
            shift 2
            ;;
        --no-dmg)
            no_dmg=true
            shift
            ;;
        --no-smoke)
            no_smoke=true
            shift
            ;;
        --smoke-timeout)
            [[ $# -ge 2 ]] || _die "--smoke-timeout requires a value"
            smoke_timeout="$2"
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
    arm64|x86_64) ;;
    *) _die "--arch must be one of: arm64, x86_64 (got: ${arch_selection})" ;;
esac
readonly TARGET_ARCH="${arch_selection}"

case "${variant_selection}" in
    macos15|macos12) ;;
    *) _die "--variant must be one of: $(IFS=,; echo "${VARIANT_NAMES[*]}") (got: ${variant_selection})" ;;
esac
readonly TARGET_VARIANT="${variant_selection}"
readonly ENV_RECIPE="${DEPLOY_DIR}/$(_variant_recipe "${TARGET_VARIANT}")"

if [[ -z "${env_name}" ]]; then
    env_name="$(_default_env_for_arch "${TARGET_ARCH}" "${HOST_ARCH}" "${TARGET_VARIANT}")"
fi

if [[ -z "${smoke_timeout}" ]]; then
    if [[ "${TARGET_ARCH}" == "${HOST_ARCH}" ]]; then
        smoke_timeout=180
    else
        smoke_timeout=900
    fi
fi
case "${smoke_timeout}" in
    ''|*[!0-9]*) _die "--smoke-timeout must be a positive integer (got: ${smoke_timeout})" ;;
esac
[[ "${smoke_timeout}" -ge 1 ]] || _die "--smoke-timeout must be a positive integer (got: ${smoke_timeout})"

# Fail closed: a Developer ID build is always notarized, and notarization
# needs a Developer ID identity. Quick unsigned builds use --identity -.
if [[ "${sign_identity}" != "-" && -z "${notary_profile}" ]]; then
    _die "A Developer ID build must be notarized: pass --notarize PROFILE (or PVA_NOTARY_PROFILE), or --identity - for an ad-hoc build"
fi
if [[ "${sign_identity}" == "-" && -n "${notary_profile}" ]]; then
    _die "--notarize requires a Developer ID identity (--identity or PVA_SIGN_IDENTITY)"
fi
if [[ -n "${notary_profile}" ]]; then
    readonly NOTARIZE=true
else
    readonly NOTARIZE=false
fi

# Runs its argument command natively when TARGET_ARCH == HOST_ARCH, or
# under Rosetta (arch -<TARGET_ARCH>) otherwise. A function rather than a
# prefix array, because bash 3.2 + `set -u` rejects expanding a possibly-
# empty array (see deploy-linux.sh's phase_image comment).
_run_native() {
    if [[ "${TARGET_ARCH}" == "${HOST_ARCH}" ]]; then
        "$@"
    else
        arch -"${TARGET_ARCH}" "$@"
    fi
}

export PVA_VERSION="$(_resolve_version)"
export PVA_MIN_MACOS="$(_variant_floor "${TARGET_VARIANT}")"

readonly OUT_ROOT="$(_resolve_out_dir "${out_dir}")"
readonly OUT_DIR="${OUT_ROOT}/${OUTPUT_FOLDER}/${TARGET_ARCH}-${TARGET_VARIANT}"
readonly DIST_DIR="${OUT_DIR}/dist"
readonly BUILD_DIR="${OUT_DIR}/build"
readonly DMG_STAGING_DIR="${BUILD_DIR}/dmg"
readonly DMG_PATH="${DIST_DIR}/${APP_NAME}-${PVA_VERSION}-${TARGET_ARCH}-${TARGET_VARIANT}.dmg"

#------------------------------------------------------------------------------
# PHASE 1: Preflight — tool presence only; no conda activation, no env
# requirement. Safe to run under --dry-run.
#------------------------------------------------------------------------------

phase_preflight() {
    _banner "Preflight"

    [[ "$(uname)" == "Darwin" ]] \
        || _die "This script only supports macOS (uname reported: $(uname))"

    local tool
    for tool in conda codesign hdiutil iconutil lipo; do
        command -v "${tool}" &>/dev/null \
            || _die "Required tool not found on PATH: ${tool}"
    done
    echo "✔︎ Found required tools: conda, codesign, hdiutil, iconutil, lipo"

    [[ -f "${ENTRY_POINT}" ]] || _die "Entry point not found: ${ENTRY_POINT}"
    [[ -f "${SPEC_FILE}" ]] || _die "PyInstaller spec not found: ${SPEC_FILE}"
    [[ -f "${CHECK_MIN_OS}" ]] || _die "Minimum-OS checker not found: ${CHECK_MIN_OS}"
    [[ -f "${ICON_ICNS}" ]] || _die "Icon not found: ${ICON_ICNS} (run deploy/icon/make_icns.py)"
    echo "✔︎ Found ${ENTRY_POINT}, ${SPEC_FILE}, ${ICON_ICNS}, ${CHECK_MIN_OS}"

    if [[ "${TARGET_ARCH}" != "${HOST_ARCH}" ]]; then
        if ${dry_run}; then
            echo "⚠︎  Building ${TARGET_ARCH} on ${HOST_ARCH}: --dry-run skips the Rosetta check" >&2
        else
            /usr/bin/arch -"${TARGET_ARCH}" /usr/bin/true &>/dev/null \
                || _die "Rosetta is required to build ${TARGET_ARCH} on ${HOST_ARCH}. Install it with: softwareupdate --install-rosetta"
            echo "✔︎ Building ${TARGET_ARCH} on ${HOST_ARCH} via Rosetta"
        fi
    fi

    if [[ "${sign_identity}" != "-" ]]; then
        if ${dry_run}; then
            echo "⚠︎  Signing as '${sign_identity}': --dry-run skips the keychain and notarytool checks" >&2
        else
            local identities
            identities="$(security find-identity -v -p codesigning)"
            grep -qF -- "${sign_identity}" <<<"${identities}" \
                || _die "Signing identity not found in the keychain: ${sign_identity}"
            echo "✔︎ Found signing identity: ${sign_identity}"

            xcrun --find notarytool &>/dev/null \
                || _die "notarytool not found (install Xcode or the Command Line Tools)"
            xcrun --find stapler &>/dev/null \
                || _die "stapler not found (install Xcode or the Command Line Tools)"
            xcrun notarytool history --keychain-profile "${notary_profile}" >/dev/null 2>&1 \
                || _die "notarytool cannot authenticate with keychain profile '${notary_profile}' (xcrun notarytool store-credentials ${notary_profile} --apple-id ... --team-id ... --password ...)"
            echo "✔︎ notarytool authenticates with keychain profile '${notary_profile}'"
        fi
    fi
}

#------------------------------------------------------------------------------
# PHASE 2: Environment
#------------------------------------------------------------------------------

phase_environment() {
    _banner "Environment"

    local conda_exec conda_base
    conda_exec="$(command -v conda)" || _die "Cannot locate 'conda' executable"
    conda_base="$(dirname "${conda_exec}")/.."
    # shellcheck disable=SC1091
    source "${conda_base}/etc/profile.d/conda.sh"

    conda deactivate 2>/dev/null || true

    local conda_subdir
    conda_subdir="$(_conda_subdir_for_arch "${TARGET_ARCH}")"

    if ${skip_env}; then
        echo "✔︎ --skip-env: not creating/updating '${env_name}'"
    else
        [[ -f "${ENV_RECIPE}" ]] || _die "Env recipe not found: ${ENV_RECIPE}"

        export CONDA_SUBDIR="${conda_subdir}"
        echo "✔︎ CONDA_SUBDIR=${CONDA_SUBDIR}"

        if conda env list 2>/dev/null | grep -qE "^\s*${env_name}\s"; then
            # Transition guard for envs built before pyhdf moved to the
            # conda-forge recipe below: a leftover pip-built pyhdf
            # conflicts with the conda-forge package, so remove it once.
            if conda list -n "${env_name}" pyhdf 2>/dev/null | grep -qi 'pypi'; then
                echo "✔︎ Removing pip-built pyhdf from '${env_name}' (superseded by the conda-forge package)"
                conda run -n "${env_name}" pip uninstall -y pyhdf \
                    || _die "Failed to uninstall the old pip-built pyhdf from '${env_name}'"
            fi
            echo "✔︎ Conda environment '${env_name}' exists. Updating..."
            conda env update -n "${env_name}" -f "${ENV_RECIPE}" --prune
        else
            echo "✘  Environment '${env_name}' not found. Creating from ${ENV_RECIPE}..."
            conda env create -n "${env_name}" -f "${ENV_RECIPE}"
        fi
    fi

    conda activate "${env_name}" \
        || _die "Could not activate conda env '${env_name}' (use --skip-env only if it already exists)"
    echo "✔︎ Activated '${env_name}'"

    conda config --env --set subdir "${conda_subdir}"
    echo "✔︎ Env subdir pinned to ${conda_subdir} (keeps later manual 'conda install's on the right platform)"

    export PYTHONPATH="${REPO_ROOT}"
    PVA_EXPECTED_ARCH="${TARGET_ARCH}" _run_native python -c '
import os
import platform
import PyInstaller
import _pva

expected = os.environ["PVA_EXPECTED_ARCH"]
actual = platform.machine()
assert actual == expected, f"platform.machine() reported {actual!r}, expected {expected!r}"
' || _die "Sanity import failed in '${env_name}': 'import PyInstaller, _pva' or arch mismatch (expected ${TARGET_ARCH})"
    echo "✔︎ PyInstaller and _pva import cleanly in '${env_name}' (arch: ${TARGET_ARCH})"
}

#------------------------------------------------------------------------------
# PHASE 3: Icon
#------------------------------------------------------------------------------

phase_icon() {
    _banner "Icon"

    if [[ ! -f "${ICON_ICNS}" ]] || [[ "${ICON_SOURCE}" -nt "${ICON_ICNS}" ]]; then
        echo "✘  ${ICON_ICNS} missing or older than ${ICON_SOURCE}. Regenerating..."
        python "${ICON_DIR}/make_icns.py" --source "${ICON_SOURCE}" --out "${ICON_ICNS}" \
            || _die "Icon generation failed"
        echo "✔︎ Wrote ${ICON_ICNS}"
    else
        echo "✔︎ ${ICON_ICNS} is up to date"
    fi
}

#------------------------------------------------------------------------------
# PHASE 4: Build
#------------------------------------------------------------------------------

phase_build() {
    _banner "Build"

    (
        cd "${REPO_ROOT}"
        # A Developer ID makes pva.spec sign every collected binary with it
        # (never export the ad-hoc "-"); a bundle-sign failure is fatal.
        if [[ "${sign_identity}" != "-" ]]; then
            export PVA_SIGN_IDENTITY="${sign_identity}"
        else
            unset PVA_SIGN_IDENTITY
        fi
        PYINSTALLER_STRICT_BUNDLE_CODESIGN_ERROR=1 PVA_VERSION="${PVA_VERSION}" PVA_MIN_MACOS="${PVA_MIN_MACOS}" _run_native pyinstaller --noconfirm --clean \
            --distpath "${DIST_DIR}" --workpath "${BUILD_DIR}" "${SPEC_FILE}"
    ) || _die "pyinstaller failed"

    [[ -d "${DIST_DIR}/${APP_NAME}.app" ]] \
        || _die "Expected bundle not found: ${DIST_DIR}/${APP_NAME}.app"

    local built_binary="${DIST_DIR}/${APP_NAME}.app/Contents/MacOS/${APP_NAME}"
    lipo -archs "${built_binary}" 2>/dev/null | grep -qw "${TARGET_ARCH}" \
        || _die "Built binary ${built_binary} does not report arch ${TARGET_ARCH} (lipo -archs: $(lipo -archs "${built_binary}" 2>/dev/null || echo unknown))"
    echo "✔︎ Built ${DIST_DIR}/${APP_NAME}.app (version ${PVA_VERSION}, arch ${TARGET_ARCH}, variant ${TARGET_VARIANT})"
}

#------------------------------------------------------------------------------
# PHASE 5: Audit — every Mach-O in the bundle must load on the bundle's
# declared minimum macOS (the plist's LSMinimumSystemVersion is the
# authority). Runs before Sign so a failure wastes no signing time.
#------------------------------------------------------------------------------

phase_audit() {
    _banner "Audit"

    local app_path="${DIST_DIR}/${APP_NAME}.app"
    [[ -d "${app_path}" ]] || _die "Cannot find .app bundle at: ${app_path}"

    _run_native python "${CHECK_MIN_OS}" "${app_path}" \
        || _die "Minimum-OS audit failed: ${app_path} contains files stamped newer than its LSMinimumSystemVersion (${PVA_MIN_MACOS})"
    echo "✔︎ Minimum-OS audit passed (floor ${PVA_MIN_MACOS})"
}

#------------------------------------------------------------------------------
# PHASE 6: Sign
#------------------------------------------------------------------------------

phase_sign() {
    _banner "Sign"

    local app_path="${DIST_DIR}/${APP_NAME}.app"
    [[ -d "${app_path}" ]] || _die "Cannot find .app bundle at: ${app_path}"

    local ffmpeg_path="${app_path}/Contents/Frameworks/ffmpeg"
    [[ -f "${ffmpeg_path}" ]] \
        || _die "Bundled ffmpeg not found at ${ffmpeg_path} (deploy/pva.spec should have refused to build without it)"
    # The nested executable carries the app's entitlements: with the
    # hardened runtime on, library validation would otherwise reject the
    # ad-hoc-signed libav* dylibs it loads ("different Team IDs").
    echo "✔︎ Codesigning nested executable: ${ffmpeg_path}"
    codesign --force --options runtime --timestamp \
        --entitlements "${ENTITLEMENTS_FILE}" \
        --sign "${sign_identity}" \
        "${ffmpeg_path}" \
        || _die "codesign failed for ${ffmpeg_path}"

    echo "✔︎ Codesigning: ${app_path} (identity: ${sign_identity})"
    codesign --force --options runtime --timestamp \
        --entitlements "${ENTITLEMENTS_FILE}" \
        --sign "${sign_identity}" \
        "${app_path}" \
        || _die "codesign failed for ${app_path}"

    echo "✔︎ Verifying signature..."
    codesign --verify --deep --strict --verbose=2 "${app_path}" \
        || _die "Signature verification failed for ${app_path}"
    echo "✔︎ Codesign and verification succeeded"
}

#------------------------------------------------------------------------------
# PHASE 7: Smoke test
#------------------------------------------------------------------------------

phase_smoke_test() {
    _banner "Smoke test"

    if ${no_smoke}; then
        echo "✔︎ --no-smoke: skipping launch smoke test"
        return 0
    fi

    local app_binary="${DIST_DIR}/${APP_NAME}.app/Contents/MacOS/${APP_NAME}"
    [[ -x "${app_binary}" ]] || _die "App binary not found or not executable: ${app_binary}"

    # A fresh PVA_HOME so the smoke test never touches (or is affected by)
    # the user's real ~/Library/Application Support/pva.
    local smoke_home
    smoke_home="$(mktemp -d "${TMPDIR:-/tmp}/pva-smoke-XXXXXX")"
    local stdout_log="${smoke_home}/stdout.log"
    local stderr_log="${smoke_home}/stderr.log"
    local timeout_s="${smoke_timeout}"

    # PVA_SMOKE_TEST=1 makes pva_entry.py build the real main window,
    # assert stock_groups() and stock_project_templates() are non-empty,
    # then exit itself after 2s and print PVA_SMOKE_OK -- a
    # deterministic pass/fail signal. No time-based heuristic is used;
    # timeout_s below is only a hang-safety ceiling (a foreign-arch
    # launch runs under Rosetta, whose AOT translation plus a first-run
    # matplotlib font-cache build can alone take minutes, hence the
    # longer default ceiling for that case).
    local -a launch_cmd
    if [[ "${TARGET_ARCH}" == "${HOST_ARCH}" ]]; then
        launch_cmd=("${app_binary}")
    else
        launch_cmd=(arch -"${TARGET_ARCH}" "${app_binary}")
    fi

    echo "✔︎ Launching ${app_binary} in smoke-test mode (PVA_HOME=${smoke_home}, timeout ${timeout_s}s)"
    PVA_HOME="${smoke_home}" PVA_SMOKE_TEST=1 "${launch_cmd[@]}" >"${stdout_log}" 2>"${stderr_log}" &
    local pid=$!

    local waited=0
    while kill -0 "${pid}" 2>/dev/null; do
        if (( waited >= timeout_s )); then
            kill -9 "${pid}" 2>/dev/null || true
            wait "${pid}" 2>/dev/null || true
            echo "✘  Smoke test timed out after ${timeout_s}s. Last 60 lines of stderr:" >&2
            tail -n 60 "${stderr_log}" >&2 || true
            _die "Smoke test failed: ${app_binary} did not exit within ${timeout_s}s (logs kept in ${smoke_home})"
        fi
        sleep 1
        waited=$((waited + 1))
    done

    local exit_code=0
    wait "${pid}" || exit_code=$?

    if [[ "${exit_code}" -eq 0 ]] && grep -q "PVA_SMOKE_OK" "${stdout_log}"; then
        echo "✔︎ Smoke test passed in ${waited}s (exit 0, PVA_SMOKE_OK marker found)"
        rm -rf "${smoke_home}"
    else
        echo "✘  Smoke test failed (exit ${exit_code}, PVA_SMOKE_OK marker $(grep -q "PVA_SMOKE_OK" "${stdout_log}" && echo found || echo missing)). Last 60 lines of stderr:" >&2
        tail -n 60 "${stderr_log}" >&2 || true
        _die "Smoke test failed: ${app_binary} exited ${exit_code} or missing PVA_SMOKE_OK marker (logs kept in ${smoke_home})"
    fi
}

#------------------------------------------------------------------------------
# PHASE 8: Notarize — submit a zip of the signed app, staple the app
#------------------------------------------------------------------------------

phase_notarize() {
    _banner "Notarize"

    if ! ${NOTARIZE}; then
        echo "✔︎ no --notarize: skipping"
        return 0
    fi

    local app_path="${DIST_DIR}/${APP_NAME}.app"
    [[ -d "${app_path}" ]] || _die "Cannot find .app bundle at: ${app_path}"

    local zip="${BUILD_DIR}/${APP_NAME}.zip"
    rm -f "${zip}"
    ditto -c -k --keepParent "${app_path}" "${zip}" \
        || _die "ditto failed zipping ${app_path}"

    _notarize_and_staple "${zip}" "${app_path}"
    rm -f "${zip}"

    local assessment
    assessment="$(spctl --assess --type execute --verbose=2 "${app_path}" 2>&1)" \
        || _die "Gatekeeper rejected ${app_path}: ${assessment}"
    echo "${assessment}"
    grep -qF "source=Notarized Developer ID" <<<"${assessment}" \
        || _die "Gatekeeper did not report a notarized Developer ID app: ${assessment}"
    echo "✔︎ Gatekeeper accepts ${app_path} (Notarized Developer ID)"
}

#------------------------------------------------------------------------------
# PHASE 9: DMG
#------------------------------------------------------------------------------

phase_dmg() {
    _banner "DMG"

    if ${no_dmg}; then
        echo "✔︎ --no-dmg: stopping after notarizing the app"
        return 0
    fi

    local app_path="${DIST_DIR}/${APP_NAME}.app"

    rm -rf "${DMG_STAGING_DIR}"
    mkdir -p "${DMG_STAGING_DIR}"
    ditto "${app_path}" "${DMG_STAGING_DIR}/${APP_NAME}.app" \
        || _die "ditto failed copying ${app_path}"
    ln -s /Applications "${DMG_STAGING_DIR}/Applications"

    rm -f "${DMG_PATH}"
    hdiutil create -volname "${APP_NAME}" -srcfolder "${DMG_STAGING_DIR}" \
        -ov -format UDZO "${DMG_PATH}" \
        || _die "hdiutil create failed"

    hdiutil verify "${DMG_PATH}" \
        || _die "hdiutil verify failed for ${DMG_PATH}"
    echo "✔︎ Created and verified ${DMG_PATH}"

    if ${NOTARIZE}; then
        codesign --force --timestamp --sign "${sign_identity}" "${DMG_PATH}" \
            || _die "codesign failed for ${DMG_PATH}"
        codesign --verify --verbose=2 "${DMG_PATH}" \
            || _die "Signature verification failed for ${DMG_PATH}"
        echo "✔︎ Signed ${DMG_PATH}"

        # The DMG holds the already-stapled app from dist, so its copy of
        # the app carries its own ticket.
        _notarize_and_staple "${DMG_PATH}" "${DMG_PATH}"

        local assessment
        assessment="$(spctl --assess --type install --verbose=2 "${DMG_PATH}" 2>&1)" \
            || _die "Gatekeeper rejected ${DMG_PATH}: ${assessment}"
        echo "${assessment}"
        grep -qF "source=Notarized Developer ID" <<<"${assessment}" \
            || _die "Gatekeeper did not report a notarized Developer ID DMG: ${assessment}"
        echo "✔︎ Gatekeeper accepts ${DMG_PATH} (Notarized Developer ID)"
    fi

    # The staging copy of PVA.app (~1GB+) is only needed to build the
    # DMG; remove it now that hdiutil has succeeded.
    rm -rf "${DMG_STAGING_DIR}"
}

#------------------------------------------------------------------------------
# PHASE 10: Summary
#------------------------------------------------------------------------------

phase_summary() {
    _banner "Summary"

    local app_path="${DIST_DIR}/${APP_NAME}.app"

    echo "App bundle:      ${app_path}"
    if [[ -d "${app_path}" ]]; then
        echo "  size:          $(du -sh "${app_path}" 2>/dev/null | cut -f1)"
    fi
    if ! ${no_dmg} && [[ -f "${DMG_PATH}" ]]; then
        echo "DMG:             ${DMG_PATH}"
        echo "  size:          $(du -sh "${DMG_PATH}" 2>/dev/null | cut -f1)"
    fi
    echo "Version:         ${PVA_VERSION}"
    echo "Arch:            ${TARGET_ARCH}"
    echo "Variant:         ${TARGET_VARIANT}"
    echo "Min macOS:       ${PVA_MIN_MACOS}"
    echo "Signing identity: ${sign_identity}"
    if ${NOTARIZE}; then
        echo "Notarized:       yes (profile ${notary_profile})"
    else
        echo "Notarized:       no"
    fi
    if [[ "${sign_identity}" == "-" ]]; then
        echo
        echo "Note: this is an ad-hoc (unsigned, no Developer ID) build."
        echo "Gatekeeper will refuse to open it via double-click. On macOS"
        echo "15 and later, right-click > Open no longer bypasses this: on"
        echo "the target Mac, try to open the app once, then use System"
        echo "Settings > Privacy & Security > Open Anyway. This is expected"
        echo "and one-time."
    fi
}

#------------------------------------------------------------------------------
# MAIN
#------------------------------------------------------------------------------

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  PVA macOS Deployment"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo

if ${clean_first} && ! ${dry_run}; then
    echo "✔︎ --clean: removing ${OUT_DIR}"
    rm -rf "${OUT_DIR}"
fi

phase_preflight

if ${dry_run}; then
    echo
    echo "Dry run — resolved configuration:"
    echo "  App name:         ${APP_NAME}"
    echo "  Bundle id:        ${BUNDLE_ID}"
    echo "  Version:          ${PVA_VERSION}"
    echo "  Arch:             ${TARGET_ARCH}"
    echo "  Variant:          ${TARGET_VARIANT}"
    echo "  Min macOS:        ${PVA_MIN_MACOS}"
    echo "  Host arch:        ${HOST_ARCH}"
    echo "  Conda subdir:     $(_conda_subdir_for_arch "${TARGET_ARCH}")"
    echo "  Env recipe:       ${ENV_RECIPE}"
    echo "  Conda env:        ${env_name} (skip-env: ${skip_env})"
    echo "  Env only:         ${env_only}"
    echo "  Signing identity: ${sign_identity}"
    echo "  Notary profile:   ${notary_profile:-<none>}"
    echo "  Smoke timeout:    ${smoke_timeout}"
    echo "  --no-dmg:         ${no_dmg}"
    echo "  --no-smoke:       ${no_smoke}"
    echo "  --clean:          ${clean_first}"
    echo "  REPO_ROOT:        ${REPO_ROOT}"
    echo "  Output folder:    ${OUT_DIR}"
    echo "    build dir:      ${BUILD_DIR}"
    echo "    dist dir:       ${DIST_DIR}"
    echo "  DMG:              ${DMG_PATH}"
    echo
    echo "Phases:"
    for phase in "${PHASE_NAMES[@]}"; do
        echo "  - ${phase}"
    done
    echo
    echo "Dry run complete. Nothing was built, signed, or packaged."
    exit 0
fi

phase_environment

if ${env_only}; then
    echo
    echo "✔︎ --env-only: stopping after Environment phase"
    exit 0
fi

phase_icon
phase_build
phase_audit
phase_sign
phase_smoke_test
phase_notarize
phase_dmg
phase_summary

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  DEPLOYMENT COMPLETE: ${APP_NAME}.app"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo

exit 0
