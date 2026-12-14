#!/usr/bin/env bash
# CI only: clippy and a build of every target with the `cuda` feature, inside
# NVIDIA's CUDA devel image (see the cuda job of the CI configuration in
# .github). Runs as root in the container with the checkout at /src
# (read-only) and the cargo cache at /cargo; hands /cargo back to $OWNER
# (uid:gid) when done.
#
# Environment: RUSTUP_TOOLCHAIN, CARGO_HOME, CARGO_TARGET_DIR, OWNER,
# TRANSCRIBE_CMAKE_ARGS (the CUDA architectures to compile for) and
# GITHUB_ACTIONS (log groups in GitHub's syntax when "true").

set -euo pipefail

trap 'chown -R "$OWNER" /cargo' EXIT
stamp() { echo "$(date -u +%T) $*"; }
if [ "${GITHUB_ACTIONS:-}" = true ]; then
    group() { echo "::group::$*"; }
    endgroup() { echo "::endgroup::"; }
else
    group() { echo "##[group]$*"; }
    endgroup() { echo "##[endgroup]"; }
fi

stamp "installing the build tools"
# Ubuntu from the Azure mirror the hosted CI machines use, and not the NVIDIA
# repository of the image, which nothing here needs.
rm -f /etc/apt/sources.list.d/cuda*
sed -i 's|http://archive.ubuntu.com|http://azure.archive.ubuntu.com|; s|http://security.ubuntu.com|http://azure.archive.ubuntu.com|' \
    /etc/apt/sources.list.d/ubuntu.sources
apt-get update -qq
apt-get install -y -qq --no-install-recommends \
    build-essential ca-certificates curl cmake pkg-config libasound2-dev >/dev/null

stamp "installing the Rust toolchain"
# A fixed rustup-init, checked against its SHA-256, rather than whatever the
# install script is today. To update: the version from
# https://static.rust-lang.org/rustup/release-stable.toml and the checksum
# from rustup-init.sha256 next to the file.
rustup_version=1.29.3
rustup_sha256=b1c8cb14e30889e7e2999e6b69e62d9e9b9ffc0f4df8180564d306d9680e6c55
curl -sSfo /tmp/rustup-init \
    "https://static.rust-lang.org/rustup/archive/$rustup_version/x86_64-unknown-linux-gnu/rustup-init"
echo "$rustup_sha256  /tmp/rustup-init" | sha256sum --check --quiet
chmod +x /tmp/rustup-init
/tmp/rustup-init -y -q --profile minimal \
    --default-toolchain "$RUSTUP_TOOLCHAIN" --component clippy --no-modify-path
export PATH=$CARGO_HOME/bin:$PATH
rustc --version
nvcc --version | tail -n 2
cmake --version | sed -n 1p
nproc

stamp "cargo clippy --all-targets --features cuda"
group "cargo clippy --features cuda -D warnings"
cargo clippy --all-targets --locked --features cuda -- -D warnings
endgroup

stamp "cargo build --all-targets --features cuda"
group "cargo build --all-targets --features cuda"
cargo build --all-targets --locked --features cuda
endgroup
stamp "done"
