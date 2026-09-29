#!/usr/bin/env bash
# ─────────────────────────────────────────────────────────────────────────────
# extract_appimage.sh — extract an AppImage's payload without running it
# ─────────────────────────────────────────────────────────────────────────────
#
# An AppImage file is a runtime stub (a real ELF executable) with a squashfs
# image appended to it; running the file normally lets that stub mount and
# exec the appended image. Under CPU emulation, a static-PIE runtime stub has
# no INTERP segment and is refused outright ("Exec format error") before it
# ever gets a chance to mount anything. This script extracts the appended
# squashfs payload directly with unsquashfs instead, which needs only the
# byte offset where it starts -- never running the AppImage file at all.
#
# Usage:
#   extract_appimage.sh FILE DEST_DIR    extract FILE's payload into DEST_DIR
#   extract_appimage.sh --offset FILE    print the byte offset where FILE's
#                                         squashfs payload starts, then exit
#   -h, --help                           show this help and exit
#
# The offset is computed from FILE's ELF64 header (e_shoff + e_shentsize *
# e_shnum -- the byte just past the section header table, which is where an
# appended payload starts) without executing FILE.
# ─────────────────────────────────────────────────────────────────────────────

set -euo pipefail

_die() {
    echo "ERROR: $*" >&2
    exit 1
}

_usage() {
    cat <<'EOF'
Usage:
  extract_appimage.sh FILE DEST_DIR    extract FILE's payload into DEST_DIR
  extract_appimage.sh --offset FILE    print FILE's squashfs payload offset
  -h, --help                           show this help and exit
EOF
}

# Reads FILE's ELF64 header and prints e_shoff + e_shentsize * e_shnum --
# the offset of the first byte past the section header table.
_elf_end_offset() {
    local file="$1"
    python3 - "${file}" <<'PYEOF'
import struct
import sys

path = sys.argv[1]
with open(path, "rb") as f:
    header = f.read(64)
if len(header) < 64 or header[:4] != b"\x7fELF":
    sys.exit("not an ELF64 file: " + path)
(e_shoff,) = struct.unpack_from("<Q", header, 0x28)
(e_shentsize,) = struct.unpack_from("<H", header, 0x3A)
(e_shnum,) = struct.unpack_from("<H", header, 0x3C)
print(e_shoff + e_shentsize * e_shnum)
PYEOF
}

case "${1:-}" in
    -h|--help)
        _usage
        exit 0
        ;;
    --offset)
        [[ $# -eq 2 ]] || { _usage >&2; exit 1; }
        [[ -f "$2" ]] || _die "File not found: $2"
        _elf_end_offset "$2"
        exit 0
        ;;
esac

[[ $# -eq 2 ]] || { _usage >&2; exit 1; }
file="$1"
dest_dir="$2"

[[ -f "${file}" ]] || _die "File not found: ${file}"
command -v unsquashfs &>/dev/null || _die "Required tool not found on PATH: unsquashfs"

offset="$(_elf_end_offset "${file}")"
rm -rf "${dest_dir}"
unsquashfs -q -o "${offset}" -d "${dest_dir}" "${file}" \
    || _die "unsquashfs failed extracting ${file} at offset ${offset}"
