#!/usr/bin/env bash
# De-networked gitleaks pre-commit hook (petrosa_k8s#1043 §3 / #1052 epic step 0.2 / #180).
#
# The upstream `repo: https://github.com/gitleaks/gitleaks` pre-commit hook form
# is `language: golang`, which makes pre-commit run `go install ./...` on a cold
# cache. That build fetches Go module dependencies from proxy.golang.org, and a
# transient network flake there (observed in petrosa-data-manager CI runs
# 34619481365 / 34624977944) fails the entire blocking pre-commit gate even
# though there is no secret-scanning defect. This script fetches the official
# prebuilt gitleaks binary (the same release asset this repo's own CI
# "Run Gitleaks" security-scan step in .github/workflows/ci-checks.yml already
# uses) instead of building from source, removing the go-module-proxy
# dependency from the blocking PR-path gate entirely.
#
# PetroSa2/petrosa holds the original of this script and its tests; service
# repositories carry copies. The canonical hook wiring for new repos is
# templates/.pre-commit-config-v3.0.yaml in PetroSa2/petrosa_k8s.
set -euo pipefail

GITLEAKS_VERSION="8.18.4"
# Older copies of this script leave an unchecked scanner in the folder without "-checked".
CACHE_DIR="${HOME}/.cache/petrosa-gitleaks/${GITLEAKS_VERSION}-checked"
BIN_PATH="${CACHE_DIR}/gitleaks"

fail() {
  echo "run-gitleaks-precommit.sh: $*" >&2
  exit 1
}

if [ ! -x "${BIN_PATH}" ]; then
  # Pinned from gitleaks_8.18.4_checksums.txt of the release; change them with the version.
  case "$(uname -s)_$(uname -m)" in
    Linux_x86_64|Linux_amd64)
      PLATFORM="linux_x64"
      SHA256="ba6dbb656933921c775ee5a2d1c13a91046e7952e9d919f9bac4cec61d628e7d" ;;
    Linux_aarch64|Linux_arm64)
      PLATFORM="linux_arm64"
      SHA256="bf5f7f466ebfade1296c8bd32cf7d3f592c2aa78836aa9980ffbe2cadca7a861" ;;
    Darwin_x86_64)
      PLATFORM="darwin_x64"
      SHA256="1a69e5666b13cd374889cbcb1939ed1573b63b551251283d5d2329a53cf58e2f" ;;
    Darwin_arm64)
      PLATFORM="darwin_arm64"
      SHA256="a480d8593acd8215b22402cf0f3f88b01dcd3610c63b5391db640f7767e62104" ;;
    *) fail "unsupported system '$(uname -s) $(uname -m)'" ;;
  esac

  if command -v sha256sum >/dev/null; then
    SUM=(sha256sum)
  elif command -v shasum >/dev/null; then
    SUM=(shasum -a 256)
  else
    fail "cannot check the download: neither sha256sum nor shasum is installed"
  fi

  # Work in a folder of this run only, and move the checked scanner into place in one step:
  # a stopped run or a second commit at the same time never sees half a scanner.
  mkdir -p "${CACHE_DIR}"
  WORK_DIR="$(mktemp -d "${CACHE_DIR}/download.XXXXXX")"
  trap 'rm -rf "${WORK_DIR}"' EXIT
  ARCHIVE="${WORK_DIR}/archive.tar.gz"
  ASSET="gitleaks_${GITLEAKS_VERSION}_${PLATFORM}.tar.gz"
  URL="https://github.com/gitleaks/gitleaks/releases/download/v${GITLEAKS_VERSION}/${ASSET}"
  curl -fsSL -o "${ARCHIVE}" "${URL}" || fail "download failed: ${URL}"

  ACTUAL="$("${SUM[@]}" < "${ARCHIVE}")"
  ACTUAL="${ACTUAL%% *}"
  if [ "${ACTUAL}" != "${SHA256}" ]; then
    fail "checksum mismatch for ${ASSET}: expected ${SHA256}, got ${ACTUAL}"
  fi

  tar -xzf "${ARCHIVE}" -C "${WORK_DIR}" gitleaks
  chmod +x "${WORK_DIR}/gitleaks"
  mv -f "${WORK_DIR}/gitleaks" "${BIN_PATH}"
  rm -rf "${WORK_DIR}"
  trap - EXIT
fi

exec "${BIN_PATH}" protect --verbose --redact --staged "$@"
