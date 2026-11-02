#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# deploy-all.sh — build every PVA packaging target (macOS arm64/x86_64 in
# the macos15 and macos12 variants, Linux aarch64/x86_64) in one run
# ─────────────────────────────────────────────────────────────────────────────
#
# Usage: ./deploy-all.sh [options]
#   --targets LIST     comma list from macos15-arm64, macos12-arm64,
#                       macos15-x86_64, macos12-x86_64, linux-aarch64,
#                       linux-x86_64, all (default: all). The macosNN
#                       prefix is the deploy.sh --variant: four macOS
#                       builds, two per arch.
#   --out DIR           forwarded to both scripts (default: repo root);
#                       "desktop" is shorthand for ~/Desktop, "~" is expanded
#   --version X         override version (default: _pva/__init__.py
#                       __version__); forwarded to both scripts
#   --skip-env          forwarded to deploy.sh (macOS targets only)
#   --no-smoke          forwarded to both scripts
#   --identity ID       codesign identity; forwarded to deploy.sh (macOS
#                       targets only). Without it deploy.sh falls back to
#                       $PVA_SIGN_IDENTITY, then ad-hoc.
#   --notarize PROFILE  notarytool keychain profile; forwarded to
#                       deploy.sh (macOS targets only). Without it
#                       deploy.sh falls back to $PVA_NOTARY_PROFILE.
#   --clean             forwarded to both scripts
#   --prepare-envs      run `deploy.sh --env-only` for each selected macOS
#                       target, then stop (no Linux targets, no builds)
#   --stop-on-fail      abort at the first failed target (default: continue
#                       and report every target's outcome in the Summary)
#   --logs DIR          per-target log directory (default:
#                       <out>/pva-deploy-logs/<YYYYmmdd-HHMMSS>)
#   --dry-run           print resolved targets, commands, and log paths;
#                       run nothing
#   -h, --help          show this help and exit
#
# Targets run sequentially, in the order listed (Rosetta and Docker builds
# are both CPU-bound; running them in parallel would not shorten the total
# wall time, and would interleave their logs). Each target's stdout+stderr
# goes to its own log file under the logs directory; a failed target does
# not abort the run unless --stop-on-fail is given. Exits 1 if any target
# failed.
#
# See deploy/README.md and deploy/linux/README.md for the per-script
# details this orchestrates.
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail
IFS=$'\n\t'

# ------------------------------------------------------------------------
# GLOBALS (resolved before argument parsing so --dry-run and --help never
# need to touch conda or Docker)
# ------------------------------------------------------------------------

readonly APP_NAME="PVA"
readonly REPO_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" &>/dev/null && pwd)"
readonly DEPLOY_SH="${REPO_ROOT}/deploy.sh"
readonly DEPLOY_LINUX_SH="${REPO_ROOT}/deploy-linux.sh"

readonly PHASE_NAMES=("Preflight" "Targets" "Summary")

# Overridable via flags.
targets_selection="all"
out_dir=""   # --out; empty means REPO_ROOT
version_override=""
skip_env=false
no_smoke=false
sign_identity=""      # --identity; empty means deploy.sh decides
notary_profile=""     # --notarize; empty means deploy.sh decides
clean_first=false
prepare_envs=false
stop_on_fail=false
logs_dir_override=""   # --logs; empty means the timestamped default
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
Usage: ./deploy-all.sh [options]
  --targets LIST     comma list from macos15-arm64, macos12-arm64,
                     macos15-x86_64, macos12-x86_64, linux-aarch64,
                     linux-x86_64, all (default: all). The macosNN
                     prefix is the deploy.sh --variant: four macOS
                     builds, two per arch.
  --out DIR          forwarded to both scripts (default: repo root);
                     "desktop" is shorthand for ~/Desktop, "~" is expanded
  --version X        override version (default: _pva/__init__.py
                     __version__); forwarded to both scripts
  --skip-env         forwarded to deploy.sh (macOS targets only)
  --no-smoke         forwarded to both scripts
  --identity ID      codesign identity; forwarded to deploy.sh (macOS
                     targets only; default: deploy.sh's own default)
  --notarize PROFILE notarytool keychain profile; forwarded to deploy.sh
                     (macOS targets only; default: deploy.sh's own default)
  --clean            forwarded to both scripts
  --prepare-envs     run `deploy.sh --env-only` for each selected macOS
                     target, then stop (no Linux targets, no builds)
  --stop-on-fail     abort at the first failed target (default: continue)
  --logs DIR         per-target log directory (default:
                     <out>/pva-deploy-logs/<YYYYmmdd-HHMMSS>)
  --dry-run          print resolved targets, commands, and log paths; run
                     nothing
  -h, --help         show this help and exit

Phases: Preflight, Targets, Summary.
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

# Turn a directory value into an absolute path. "desktop" (any case)
# means ~/Desktop; a leading "~" is expanded; relative paths are taken
# from the current working directory. Shared by _resolve_out_dir (--out)
# and --logs, which only differ in what an empty value means.
_resolve_dir() {
    local raw="$1"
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

# --out's own resolution: empty means the repo root; anything else is
# _resolve_dir's usual shorthand/expansion rules.
_resolve_out_dir() {
    local raw="$1"
    if [[ -z "${raw}" ]]; then
        echo "${REPO_ROOT}"
    else
        _resolve_dir "${raw}"
    fi
}

_all_targets() {
    printf '%s\n' "macos15-arm64" "macos12-arm64" "macos15-x86_64" "macos12-x86_64" \
        "linux-aarch64" "linux-x86_64"
}

_valid_target() {
    case "$1" in
        macos15-arm64|macos12-arm64|macos15-x86_64|macos12-x86_64|linux-aarch64|linux-x86_64) return 0 ;;
        *) return 1 ;;
    esac
}

# Expands --targets's value into the list of targets to run, one per line
# (IFS is $'\n\t' globally, not the default space/tab/newline, so
# newline-separated output is what word-splits cleanly into an array --
# see deploy-linux.sh's _arches_for_selection comment).
_targets_for_selection() {
    if [[ "${targets_selection}" == "all" ]]; then
        _all_targets
    else
        echo "${targets_selection}" | tr ',' '\n'
    fi
}

_arch_for_target() {
    case "$1" in
        macos15-arm64|macos12-arm64) echo "arm64" ;;
        macos15-x86_64|macos12-x86_64) echo "x86_64" ;;
        linux-aarch64) echo "aarch64" ;;
        linux-x86_64) echo "x86_64" ;;
        *) _die "Unknown target: $1" ;;
    esac
}

# deploy.sh --variant for a macOS target.
_variant_for_target() {
    case "$1" in
        macos15-*) echo "macos15" ;;
        macos12-*) echo "macos12" ;;
        *) _die "Not a macOS target: $1" ;;
    esac
}

_is_macos_target() {
    case "$1" in
        macos15-arm64|macos12-arm64|macos15-x86_64|macos12-x86_64) return 0 ;;
        *) return 1 ;;
    esac
}

_log_path_for_target() {
    echo "${LOGS_DIR}/$1.log"
}

# <out>/pva-deploy/<arch>-<variant>/dist/PVA-<ver>-<arch>-<variant>.dmg or
# <out>/pva-deploy-linux/<arch>/dist/PVA-<ver>-<arch>.AppImage -- the same
# naming rules deploy.sh/deploy-linux.sh use for their own output.
_artifact_path_for_target() {
    local target="$1" arch variant
    arch="$(_arch_for_target "${target}")"
    if _is_macos_target "${target}"; then
        variant="$(_variant_for_target "${target}")"
        echo "${OUT_ROOT}/pva-deploy/${arch}-${variant}/dist/${APP_NAME}-${PVA_VERSION}-${arch}-${variant}.dmg"
    else
        echo "${OUT_ROOT}/pva-deploy-linux/${arch}/dist/${APP_NAME}-${PVA_VERSION}-${arch}.AppImage"
    fi
}

# Populates the global TARGET_CMD array with the deploy.sh/deploy-linux.sh
# invocation for a full build of $1 (a validated target name). A global
# rather than a function return value -- bash 3.2 has no clean way to
# return an array from a function.
_build_target_cmd() {
    local target="$1" arch variant
    arch="$(_arch_for_target "${target}")"

    if _is_macos_target "${target}"; then
        variant="$(_variant_for_target "${target}")"
        TARGET_CMD=(bash "${DEPLOY_SH}" --arch "${arch}" --variant "${variant}" --out "${OUT_ROOT}")
        [[ -n "${version_override}" ]] && TARGET_CMD+=(--version "${version_override}")
        ${skip_env} && TARGET_CMD+=(--skip-env)
        ${no_smoke} && TARGET_CMD+=(--no-smoke)
        [[ -n "${sign_identity}" ]] && TARGET_CMD+=(--identity "${sign_identity}")
        [[ -n "${notary_profile}" ]] && TARGET_CMD+=(--notarize "${notary_profile}")
        ${clean_first} && TARGET_CMD+=(--clean)
    else
        TARGET_CMD=(bash "${DEPLOY_LINUX_SH}" --arch "${arch}" --out "${OUT_ROOT}")
        [[ -n "${version_override}" ]] && TARGET_CMD+=(--version "${version_override}")
        ${no_smoke} && TARGET_CMD+=(--no-smoke)
        ${clean_first} && TARGET_CMD+=(--clean)
    fi
    # A bare `${flag} && arr+=(...)` as the *last* statement of a function
    # makes the function itself return non-zero whenever flag is false --
    # harmless where that idiom is used mid-body elsewhere in these
    # scripts, but fatal under `set -e` here, where the function is called
    # as a plain statement. An explicit return avoids that.
    return 0
}

# Populates TARGET_CMD with a `deploy.sh --env-only` invocation for $1 (a
# validated macOS target name) -- used by --prepare-envs.
_build_prepare_env_cmd() {
    local target="$1" arch variant
    arch="$(_arch_for_target "${target}")"
    variant="$(_variant_for_target "${target}")"
    TARGET_CMD=(bash "${DEPLOY_SH}" --arch "${arch}" --variant "${variant}" --env-only --out "${OUT_ROOT}")
}

#------------------------------------------------------------------------------
# ARGUMENT PARSING
#------------------------------------------------------------------------------

while [[ $# -gt 0 ]]; do
    case "$1" in
        --targets)
            [[ $# -ge 2 ]] || _die "--targets requires a value"
            targets_selection="$2"
            shift 2
            ;;
        --out)
            [[ $# -ge 2 ]] || _die "--out requires a value"
            out_dir="$2"
            shift 2
            ;;
        --version)
            [[ $# -ge 2 ]] || _die "--version requires a value"
            version_override="$2"
            shift 2
            ;;
        --skip-env)
            skip_env=true
            shift
            ;;
        --no-smoke)
            no_smoke=true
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
        --clean)
            clean_first=true
            shift
            ;;
        --prepare-envs)
            prepare_envs=true
            shift
            ;;
        --stop-on-fail)
            stop_on_fail=true
            shift
            ;;
        --logs)
            [[ $# -ge 2 ]] || _die "--logs requires a value"
            logs_dir_override="$2"
            shift 2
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

# Validate --targets up front (also used by --help-adjacent error paths).
# An empty value must be rejected before the `read -a` below: on bash 3.2,
# splitting an empty string yields a zero-element array, and expanding
# "${requested_targets[@]}" on that under `set -u` is itself an unbound-
# variable error, not the friendly message this validation exists to give.
if [[ "${targets_selection}" != "all" ]]; then
    [[ -n "${targets_selection}" ]] \
        || _die "--targets must be a comma list from: macos15-arm64, macos12-arm64, macos15-x86_64, macos12-x86_64, linux-aarch64, linux-x86_64, or 'all' (got: \"\")"
    IFS=',' read -r -a requested_targets <<< "${targets_selection}"
    for target_name in "${requested_targets[@]}"; do
        _valid_target "${target_name}" \
            || _die "--targets must be a comma list from: macos15-arm64, macos12-arm64, macos15-x86_64, macos12-x86_64, linux-aarch64, linux-x86_64, or 'all' (got: ${target_name})"
    done
fi

readonly PVA_VERSION="$(_resolve_version)"
readonly OUT_ROOT="$(_resolve_out_dir "${out_dir}")"
if [[ -n "${logs_dir_override}" ]]; then
    readonly LOGS_DIR="$(_resolve_dir "${logs_dir_override}")"
else
    readonly LOGS_DIR="${OUT_ROOT}/pva-deploy-logs/$(date +%Y%m%d-%H%M%S)"
fi

SELECTED_TARGETS=($(_targets_for_selection))
readonly SELECTED_TARGETS

#------------------------------------------------------------------------------
# PHASE: Preflight — CLI check only under --dry-run (no daemon contact).
#------------------------------------------------------------------------------

phase_preflight() {
    _banner "Preflight"

    [[ -f "${DEPLOY_SH}" ]] || _die "Not found: ${DEPLOY_SH}"
    [[ -f "${DEPLOY_LINUX_SH}" ]] || _die "Not found: ${DEPLOY_LINUX_SH}"
    echo "✔︎ Found ${DEPLOY_SH}, ${DEPLOY_LINUX_SH}"

    if ${dry_run}; then
        echo "✔︎ --dry-run: skipping the docker CLI check (no daemon contact)"
        return 0
    fi

    local needs_docker=false target
    for target in "${SELECTED_TARGETS[@]}"; do
        _is_macos_target "${target}" || needs_docker=true
    done
    if ${needs_docker} && ! ${prepare_envs}; then
        command -v docker &>/dev/null \
            || _die "Required tool not found on PATH: docker (a linux-* target was selected)"
        echo "✔︎ Found docker on PATH"
    fi
}

#------------------------------------------------------------------------------
# PHASE: Targets — runs TARGET_CMD (already built by the caller) for one
# target, logs it, and records its outcome in the RESULT_* parallel arrays.
#------------------------------------------------------------------------------

_execute_target() {
    local target="$1"
    local log_path
    log_path="$(_log_path_for_target "${target}")"
    mkdir -p "$(dirname "${log_path}")"

    echo "▶︎ ${target}: $(IFS=' '; echo "${TARGET_CMD[*]}")"
    echo "  log: ${log_path}"
    local start_ts=${SECONDS}
    local status="ok"
    if ! "${TARGET_CMD[@]}" >"${log_path}" 2>&1; then
        status="FAILED"
    fi
    local elapsed=$((SECONDS - start_ts))
    echo "◀︎ ${target}: ${status} (${elapsed}s)"

    RESULT_TARGETS+=("${target}")
    RESULT_STATUS+=("${status}")
    RESULT_ELAPSED+=("${elapsed}")
    RESULT_LOG+=("${log_path}")

    if [[ "${status}" == "FAILED" ]]; then
        any_failed=true
        if ${stop_on_fail}; then
            _die "Target ${target} failed (--stop-on-fail); see ${log_path}"
        fi
    fi
}

#------------------------------------------------------------------------------
# PHASE: Summary
#------------------------------------------------------------------------------

phase_summary() {
    _banner "Summary"

    local i target status elapsed log_path artifact_path
    for (( i = 0; i < ${#RESULT_TARGETS[@]}; i++ )); do
        target="${RESULT_TARGETS[$i]}"
        status="${RESULT_STATUS[$i]}"
        elapsed="${RESULT_ELAPSED[$i]}"
        log_path="${RESULT_LOG[$i]}"
        artifact_path="$(_artifact_path_for_target "${target}")"

        echo "Target:          ${target}"
        echo "  status:        ${status}"
        echo "  elapsed:       ${elapsed}s"
        if [[ -f "${artifact_path}" ]]; then
            echo "  artifact:      ${artifact_path}"
            echo "  size:          $(du -sh "${artifact_path}" 2>/dev/null | cut -f1)"
        else
            echo "  artifact:      not found"
        fi
        if [[ -n "${log_path}" ]]; then
            echo "  log:           ${log_path}"
        fi
    done
    echo "Version:         ${PVA_VERSION}"
}

#------------------------------------------------------------------------------
# MAIN
#------------------------------------------------------------------------------

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "  PVA Deploy All"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo

phase_preflight

if ${dry_run}; then
    echo
    echo "Dry run — resolved configuration:"
    echo "  Targets:          $(IFS=,; echo "${SELECTED_TARGETS[*]}")"
    echo "  Version:          ${PVA_VERSION}"
    echo "  Out root:         ${OUT_ROOT}"
    echo "  Logs dir:         ${LOGS_DIR}"
    echo "  --skip-env:       ${skip_env}"
    echo "  --no-smoke:       ${no_smoke}"
    echo "  --identity:       ${sign_identity:-<deploy.sh default>}"
    echo "  --notarize:       ${notary_profile:-<deploy.sh default>}"
    echo "  --clean:          ${clean_first}"
    echo "  --prepare-envs:   ${prepare_envs}"
    echo "  --stop-on-fail:   ${stop_on_fail}"
    echo
    echo "Phases:"
    for phase in "${PHASE_NAMES[@]}"; do
        echo "  - ${phase}"
    done
    echo
    echo "Commands that would run:"
    for target in "${SELECTED_TARGETS[@]}"; do
        if ${prepare_envs}; then
            if ! _is_macos_target "${target}"; then
                echo "  ${target}: skipped (--prepare-envs only runs macOS targets)"
                continue
            fi
            _build_prepare_env_cmd "${target}"
        else
            _build_target_cmd "${target}"
        fi
        echo "  ${target}: $(IFS=' '; echo "${TARGET_CMD[*]}")"
        echo "    log: $(_log_path_for_target "${target}")"
    done
    echo
    echo "Dry run complete. Nothing was built or packaged."
    exit 0
fi

mkdir -p "${LOGS_DIR}"

RESULT_TARGETS=()
RESULT_STATUS=()
RESULT_ELAPSED=()
RESULT_LOG=()
any_failed=false

if ${prepare_envs}; then
    for target in "${SELECTED_TARGETS[@]}"; do
        if ! _is_macos_target "${target}"; then
            echo "✔︎ ${target}: skipped (--prepare-envs only runs macOS targets)"
            RESULT_TARGETS+=("${target}")
            RESULT_STATUS+=("skipped")
            RESULT_ELAPSED+=("0")
            RESULT_LOG+=("")
            continue
        fi
        _build_prepare_env_cmd "${target}"
        _execute_target "${target}"
    done
else
    for target in "${SELECTED_TARGETS[@]}"; do
        _build_target_cmd "${target}"
        _execute_target "${target}"
    done
fi

phase_summary

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
if ${any_failed}; then
    echo "  DEPLOY ALL: one or more targets FAILED"
else
    echo "  DEPLOY ALL COMPLETE"
fi
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo

${any_failed} && exit 1
exit 0
