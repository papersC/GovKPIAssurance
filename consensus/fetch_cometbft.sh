#!/usr/bin/env bash
# Download the CometBFT v0.38.17 release binary (linux/amd64) into consensus/bin/.
set -euo pipefail
cd "$(dirname "$0")"
VER=0.38.17
TGZ=cometbft_${VER}_linux_amd64.tar.gz
SHA=ca4d7ca0df296e092462edc92a3f07a4cd1e6c0366516e382a0726b522806f38
mkdir -p bin
if [ ! -x bin/cometbft ]; then
  curl -sSL -o "bin/$TGZ" "https://github.com/cometbft/cometbft/releases/download/v${VER}/${TGZ}"
  echo "${SHA}  bin/${TGZ}" | sha256sum -c -
  tar -xzf "bin/$TGZ" -C bin cometbft
  rm "bin/$TGZ"
fi
bin/cometbft version
