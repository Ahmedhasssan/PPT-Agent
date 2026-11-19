#!/usr/bin/env bash
# Install the drawing tools into tools/ (nothing is installed system-wide).
#
#   ./install-tools.sh          # D2 (diagrams) and mflux + Z-Image-Turbo (AI illustrations)
#
# D2 is checked against the checksum it publishes with each release. mflux gets its own
# Python environment in tools/mflux; the image model (Apache-2.0, ~11 GB) goes to the
# Hugging Face cache, like the MLX language models.
set -euo pipefail
cd "$(dirname "$0")"

VERSION="v0.9.0"
case "$(uname -m)" in
  arm64) ARCH="arm64" ;;
  x86_64) ARCH="amd64" ;;
  *) echo "unsupported processor: $(uname -m)" >&2; exit 1 ;;
esac
NAME="d2-${VERSION}-macos-${ARCH}.tar.gz"
BASE="https://github.com/d2lang/d2/releases/download/${VERSION}"

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
echo "downloading $NAME"
curl -sSfL -o "$work/$NAME" "$BASE/$NAME"
curl -sSfL -o "$work/checksums.txt" "$BASE/SHA256SUMS"

expected="$(grep "$NAME" "$work/checksums.txt" | awk '{print $1}')"
actual="$(shasum -a 256 "$work/$NAME" | cut -d' ' -f1)"
if [[ -z "$expected" || "$expected" != "$actual" ]]; then
  echo "checksum mismatch for $NAME; not installing" >&2
  exit 1
fi

tar -xzf "$work/$NAME" -C "$work"
mkdir -p tools
cp "$(find "$work" -type f -name d2 -perm -u+x | head -1)" tools/d2
chmod +x tools/d2
echo "installed: $(tools/d2 --version) at tools/d2"

MFLUX_VERSION="0.24.0"
IMAGE_MODEL="mflux-community/z-image-turbo-mflux-q8"
echo "installing mflux $MFLUX_VERSION into tools/mflux"
uv venv --quiet --python 3.12 tools/mflux
uv pip install --quiet --python tools/mflux/bin/python "mflux==$MFLUX_VERSION"
echo "downloading $IMAGE_MODEL (about 11 GB, once)"
tools/mflux/bin/hf download "$IMAGE_MODEL" >/dev/null
echo "installed: mflux $MFLUX_VERSION at tools/mflux, image model $IMAGE_MODEL"
