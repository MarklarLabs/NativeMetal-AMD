#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Generic public-repository hygiene and architectural guardrail gate for NativeMetal-AMD (amd/).
set -euo pipefail

TARGET=${1:-$(git rev-parse --show-toplevel)}
SCRIPT_REL="amd/tools/check-hygiene.sh"
MAX_CPP_LINES=3500

echo "=== 1. Local home-directory path scan (amd/ & governance) ==="
home_hits=$(git -C "$TARGET" grep -nE '(/home/[A-Za-z0-9._-]+/|/Users/[A-Za-z0-9._-]+/)' \
  -- 'amd/' 'AGENTS.md' 'README.md' 'CONTRIBUTING.md' 'SECURITY.md' '.github/workflows/ci-amd.yml' \
  '.github/CODEOWNERS' '.github/PULL_REQUEST_TEMPLATE.md' '.github/ISSUE_TEMPLATE/' \
  ':!*.patch' ':!amd/tests/*' ":!$SCRIPT_REL" 2>/dev/null \
  | grep -Ev '/Users/Shared/|/Users/runner/|/home/runner/' || true)
if [ -n "$home_hits" ]; then
  printf '%s\n' "$home_hits"
  echo "FAIL: hardcoded personal home-directory path found in tracked amd/ or governance files" >&2
  exit 1
fi
echo "PASS: no personal home-directory paths (0 hits)"

echo "=== 2. RFC 1918 private IPv4 address scan (amd/ & governance) ==="
rfc1918_re='(^|[^0-9.])(10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}|172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}|192\.168\.[0-9]{1,3}\.[0-9]{1,3})([^0-9.]|$)'
if git -C "$TARGET" grep -nE "$rfc1918_re" \
  -- 'amd/' 'AGENTS.md' 'README.md' 'CONTRIBUTING.md' 'SECURITY.md' '.github/workflows/ci-amd.yml' \
  '.github/ISSUE_TEMPLATE/' ':!*.patch' ":!$SCRIPT_REL"; then
  echo "FAIL: RFC 1918 private IPv4 literal found in tracked amd/ or governance files" >&2
  exit 1
fi
echo "PASS: no RFC 1918 private IPv4 literals (0 hits)"

echo "=== 3. Hardcoded Homebrew prefix scan (amd/ & governance) ==="
if git -C "$TARGET" grep -nE '/[o]pt/homebrew' \
  -- 'amd/' 'AGENTS.md' 'README.md' 'CONTRIBUTING.md' 'SECURITY.md' '.github/workflows/ci-amd.yml' \
  '.github/PULL_REQUEST_TEMPLATE.md' '.github/ISSUE_TEMPLATE/' ':!*.patch' ":!$SCRIPT_REL"; then
  echo "FAIL: hardcoded Homebrew prefix found in tracked amd/ or governance files" >&2
  exit 1
fi
echo "PASS: no hardcoded Homebrew prefixes (0 hits)"

echo "=== 4. Zero-SPIR-V / zero-libvtn / zero-libLLVM compiler boundary scan ==="
forbidden_hits=$(git -C "$TARGET" grep -nE '(0x07230203|0x03022307|spirv_to_nir|libvtn|llvm/IR/|libLLVM)' \
  -- 'amd/compiler/' ':!*.md' ":!$SCRIPT_REL" 2>/dev/null \
  | grep -Ev '^[^:]+:[0-9]+:[[:space:]]*(//|/\*|\*)' || true)
if [ -n "$forbidden_hits" ]; then
  printf '%s\n' "$forbidden_hits"
  echo "FAIL: forbidden SPIR-V / libvtn / libLLVM reference found in amd/compiler/" >&2
  exit 1
fi
echo "PASS: amd/compiler/ has zero SPIR-V, libvtn, or libLLVM references"

echo "=== 5. Modular file-size ceiling scan (<= ${MAX_CPP_LINES} lines per amd/compiler/*.cpp) ==="
oversized=0
while IFS= read -r rel; do
  [ -n "$rel" ] && [ -f "$TARGET/$rel" ] || continue
  lines=$(wc -l < "$TARGET/$rel")
  if [ "$lines" -gt "$MAX_CPP_LINES" ]; then
    echo "FAIL: $rel has $lines lines (limit: $MAX_CPP_LINES)" >&2
    oversized=1
  fi
done < <(git -C "$TARGET" ls-files -- 'amd/compiler/*.cpp' 'amd/compiler/**/*.cpp')
if [ "$oversized" -ne 0 ]; then
  exit 1
fi
echo "PASS: every tracked amd/compiler/ .cpp unit is <= ${MAX_CPP_LINES} lines"

echo "=== 6. amd/compiler/sources.mk parity scan ==="
python3 - "$TARGET" <<'PY'
import pathlib, re, subprocess, sys

root = pathlib.Path(sys.argv[1])
mk_path = root / "amd" / "compiler" / "sources.mk"
text = re.sub(r"\\\r?\n", " ", mk_path.read_text(encoding="utf-8"))
mk_entries = sorted(re.findall(r"\$\(COMPILER_DIR\)/([A-Za-z0-9_./-]+\.cpp)\b", text))
if len(mk_entries) != len(set(mk_entries)):
    print("FAIL: duplicate entries in amd/compiler/sources.mk", file=sys.stderr)
    sys.exit(1)

tracked = sorted(
    p[len("amd/compiler/"):]
    for p in subprocess.check_output(
        ["git", "-C", str(root), "ls-files", "--", "amd/compiler/*.cpp", "amd/compiler/**/*.cpp"],
        text=True,
    ).splitlines()
    if p.strip()
)
missing = sorted(set(tracked) - set(mk_entries))
extra = sorted(set(mk_entries) - set(tracked))
if missing or extra:
    if missing:
        print(f"FAIL: amd/compiler/*.cpp missing from sources.mk: {missing}", file=sys.stderr)
    if extra:
        print(f"FAIL: dead entries in amd/compiler/sources.mk: {extra}", file=sys.stderr)
    sys.exit(1)
print(f"PASS: amd/compiler/sources.mk matches all {len(tracked)} tracked AMD compiler .cpp units")
PY

echo "=== 7. Shell syntax validation (bash -n) ==="
sh_checked=0
while IFS= read -r rel; do
  [ -n "$rel" ] && [ -f "$TARGET/$rel" ] || continue
  bash -n "$TARGET/$rel"
  sh_checked=$((sh_checked + 1))
done < <(git -C "$TARGET" ls-files -- 'amd/*.sh' 'amd/**/*.sh')
echo "PASS: bash -n clean across $sh_checked tracked shell script(s)"
