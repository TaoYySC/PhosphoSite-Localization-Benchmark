#!/usr/bin/env bash
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CODE="$SCRIPT_DIR"
while [[ "$CODE" != "/" && ! ( -d "$CODE/src/phosloc" && -d "$CODE/adapters" ) ]]; do
  CODE="$(dirname "$CODE")"
done
if [[ -n "${PHOSLOC_DATA:-}" ]]; then
  DATA="$PHOSLOC_DATA"
elif [[ -d "$(dirname "$CODE")/results" ]]; then
  DATA="$(cd "$(dirname "$CODE")" && pwd)"
else
  DATA=""
  for candidate in "$(dirname "$CODE")"/*; do
    if [[ -d "$candidate/results" && ( -d "$candidate/tools" || -d "$candidate/Figure1_Individual_Plots" ) ]]; then
      DATA="$candidate"
      break
    fi
  done
fi
if [[ -z "$DATA" ]]; then
  printf 'Set PHOSLOC_DATA to the data project root\n' >&2
  exit 2
fi
set -euo pipefail

TOOL_REPO="$DATA/tools/MPToolkit"
TOOL_COMMIT="d0991bc8837485500126ad963c61f868e180820d"
PATCH_FILE="$CODE/adapters/ascorepro/benchmark_patch/ascorepro-benchmark-v1.patch"
PATCH_SHA256="dd4a4d401f29822117dd3bb5689d817fddff60fdcf8cd33598ba2a76a5f0bc71"
RUN_ROOT="${1:-$DATA/results/AScorePro/benchmark_patched}"
IMAGE="${DOTNET_IMAGE:-mcr.microsoft.com/dotnet/sdk:8.0}"
UID_GID="$(id -u):$(id -g)"

if [[ ! -d "$TOOL_REPO" ]]; then
  printf 'Missing %s; run scripts/download_tools.py --download --only code\n' "$TOOL_REPO" >&2
  exit 2
fi
if [[ ! -s "$PATCH_FILE" ]]; then
  printf 'Missing %s\n' "$PATCH_FILE" >&2
  exit 2
fi
echo "$PATCH_SHA256  $PATCH_FILE" | sha256sum --check --status

if [[ -n "${DOTNET_BIN:-}" && -x "$DOTNET_BIN" ]]; then
  RUNNER=local
elif command -v "${DOTNET_BIN:-dotnet}" >/dev/null 2>&1; then
  DOTNET_BIN="${DOTNET_BIN:-dotnet}"
  RUNNER=local
else
  RUNNER=docker
fi

mkdir -p "$RUN_ROOT"
RUN_ROOT="$(cd "$RUN_ROOT" && pwd)"
BUILD_DIR="$RUN_ROOT/build"
SOURCE_DIR="$(mktemp -d "$RUN_ROOT/source.XXXXXX")"
trap 'rm -rf "$SOURCE_DIR"' EXIT
mkdir -p "$BUILD_DIR" "$RUN_ROOT/nuget" "$RUN_ROOT/dotnet-home"

if [[ -d "$TOOL_REPO/.git" ]]; then
  git -C "$TOOL_REPO" archive "$TOOL_COMMIT" | tar -x -C "$SOURCE_DIR"
else
  cp -a "$TOOL_REPO"/. "$SOURCE_DIR"/
fi
git -C "$SOURCE_DIR" apply --check "$PATCH_FILE"
git -C "$SOURCE_DIR" apply "$PATCH_FILE"

if [[ "$RUNNER" == local ]]; then
  DOTNET_CLI_HOME="$RUN_ROOT/dotnet-home" \
  NUGET_PACKAGES="$RUN_ROOT/nuget" \
  "$DOTNET_BIN" restore "$SOURCE_DIR/tests/AScorePro.Tests/AScorePro.Test.csproj" \
    --source https://api.nuget.org/v3/index.json \
    --source "$SOURCE_DIR/src/packages/Thermo/ThermoRawFileReader_Version_5_0_7/NetStandard20"
  DOTNET_CLI_HOME="$RUN_ROOT/dotnet-home" \
  NUGET_PACKAGES="$RUN_ROOT/nuget" \
  "$DOTNET_BIN" publish "$SOURCE_DIR/src/AScorePro/AScorePro.csproj" \
    -c Release \
    -o "$BUILD_DIR" \
    --no-restore
else
  docker run --rm \
    -u "$UID_GID" \
    -e DOTNET_CLI_HOME=/tmp/dotnet \
    -e NUGET_PACKAGES=/nuget \
    -v "$SOURCE_DIR:/source" \
    -v "$RUN_ROOT/nuget:/nuget" \
    -v "$BUILD_DIR:/build" \
    -w /source \
    "$IMAGE" \
    dotnet restore tests/AScorePro.Tests/AScorePro.Test.csproj \
      --source https://api.nuget.org/v3/index.json \
      --source /source/src/packages/Thermo/ThermoRawFileReader_Version_5_0_7/NetStandard20
  docker run --rm \
    -u "$UID_GID" \
    -e DOTNET_CLI_HOME=/tmp/dotnet \
    -e NUGET_PACKAGES=/nuget \
    -v "$SOURCE_DIR:/source" \
    -v "$RUN_ROOT/nuget:/nuget" \
    -v "$BUILD_DIR:/build" \
    -w /source \
    "$IMAGE" \
    dotnet publish src/AScorePro/AScorePro.csproj \
      -c Release \
      -o /build \
      --no-restore
fi

test -s "$BUILD_DIR/AScorePro.dll"
printf 'AScorePro build completed: %s\n' "$BUILD_DIR/AScorePro.dll"
