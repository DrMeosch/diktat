#!/usr/bin/env bash
# Speech-to-text on the Vulkan backend, checked against the CPU backend of the
# same binary.
#
#   scripts/vulkan-e2e.sh [path/to/diktat]   default: target/release/diktat
#
# Build the binary with `--features vulkan`. For each model, the script runs
# `diktat transcribe` on tests/fixtures/jfk.wav under these conditions:
#
#   cpu        models.backend: cpu, the reference text
#   vulkan     models.backend: vulkan; diktat's log must show the model loaded
#              on a Vulkan device, and the text must match the reference
#   auto       models.backend: auto must pick the Vulkan device too
#   no driver  the Vulkan loader is pointed at no driver at all: auto falls
#              back to the CPU with the same text, and vulkan stops with an
#              error that says no Vulkan device was found
#
# Without a GPU (a CI agent), Mesa's software driver lavapipe
# (mesa-vulkan-drivers) is the Vulkan device: the GPU code path runs, on the
# CPU. The speech engine skips Vulkan devices of the CPU type unless they are
# named, so name it: GGML_VK_VISIBLE_DEVICES=0 (indices as in `vulkaninfo
# --summary`). On a machine with a GPU, leave the variable unset.
#
# lavapipe computes like the CPU backend only with 256-bit vectors, which it
# uses on x86_64 with AVX2 (its device name says so: "llvmpipe (LLVM 20.1.2,
# 256 bits)"). With 128-bit vectors, as on arm64, its results drift and the
# texts differ: with Mesa 25.2.8, moonshine-tiny mishears the recording.
#
# Needs network access to Hugging Face for the models.

set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bin=$(realpath "${1:-$repo/target/release/diktat}")
wav=$repo/tests/fixtures/jfk.wav
phrase="ask not what your country can do for you" # spoken in the recording
models=(whisper-tiny moonshine-tiny) # catalog ids

[ -x "$bin" ] || { echo "no diktat binary at $bin (build it with: cargo build --release --features vulkan)" >&2; exit 2; }

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# A private HOME keeps the user's configuration and models out of the test.
export HOME=$work/home
export XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share
unset JOURNAL_STREAM
mkdir -p "$XDG_CONFIG_HOME" "$XDG_DATA_HOME"
failures=0

step() { printf '\n=== %s\n' "$*"; }
# The command line goes to stderr, so `run ... | tee file` keeps only the output.
run() { printf '$ %s\n' "$*" >&2; "$@"; }
fail() { printf 'FAIL: %s\n' "$*"; failures=$((failures + 1)); }
pass() { printf 'ok: %s\n' "$*"; }

# Lowercase without punctuation, so "Ask not, what" and "ask not what" compare equal.
normalize() { tr '[:upper:]' '[:lower:]' | tr -d '[:punct:]' | tr -s '[:space:]' ' ' | sed 's/^ //; s/ $//'; }

# The `loaded ... (arch variant, backend X on device)` line diktat logs for the speech model.
loaded_line() { grep -F 'loaded ' "$1" | grep -F ', backend ' | tail -n 1; }

# Transcribe the recording with one model and backend: writes $work/<name>.txt
# (the text) and $work/<name>.log (diktat's log); returns diktat's exit status.
transcribe() {
    local name=$1 model=$2 backend=$3 config=$work/$1.yml
    cat >"$config" <<EOF
models:
  backend: $backend
profiles:
  test:
    model: $model
    language: en
EOF
    printf '$ diktat -c %s transcribe %s  (models.backend: %s)\n' "$config" "$wav" "$backend" >&2
    local status=0
    "$bin" -c "$config" transcribe --no-post-process "$wav" >"$work/$name.txt" 2>"$work/$name.log" || status=$?
    sed 's/^/  log: /' "$work/$name.log"
    sed 's/^/  text: /' "$work/$name.txt"
    return "$status"
}

# ---------------------------------------------------------------------------
step "binary and compute devices"
# ---------------------------------------------------------------------------
run "$bin" --version
run "$bin" devices | sed -n '/^Compute devices/,$p' | tee "$work/devices.txt"
vulkan_devices=$(sed -nE 's/^  ([^[]+) \[vulkan\] /\1 on /p' "$work/devices.txt" | sed -E 's/, [0-9]+\.[0-9] GB$//')
if [[ -n $vulkan_devices ]]; then
    pass "the speech engine sees a Vulkan device"
else
    fail "the speech engine sees no Vulkan device (build with --features vulkan; without a GPU: install lavapipe and set GGML_VK_VISIBLE_DEVICES=0)"
    exit 1
fi

for model in "${models[@]}"; do
    # -----------------------------------------------------------------------
    step "$model: model download"
    # -----------------------------------------------------------------------
    run "$bin" models download "$model"

    # -----------------------------------------------------------------------
    step "$model: CPU backend (reference)"
    # -----------------------------------------------------------------------
    if ! transcribe "$model-cpu" "$model" cpu; then
        fail "$model: the CPU backend failed"
        continue
    fi
    reference=$(normalize <"$work/$model-cpu.txt")
    if grep -F "$phrase" <<<"$reference" >/dev/null; then
        pass "$model: the CPU backend heard the recording"
    else
        fail "$model: the CPU text lacks \"$phrase\""
    fi
    if loaded_line "$work/$model-cpu.log" | grep -F 'backend CPU' >/dev/null; then
        pass "$model: models.backend cpu loaded the model on the CPU"
    else
        fail "$model: models.backend cpu did not load the model on the CPU"
    fi

    for backend in vulkan auto; do
        # -------------------------------------------------------------------
        step "$model: models.backend $backend with a Vulkan device"
        # -------------------------------------------------------------------
        if ! transcribe "$model-$backend" "$model" "$backend"; then
            fail "$model: models.backend $backend failed"
            continue
        fi
        if device=$(loaded_line "$work/$model-$backend.log" | sed -nE 's/^.*, backend (.+)\) in [0-9]+\.[0-9]s$/\1/p') &&
            [[ -n $device ]] && grep -Fxq -- "$device" <<<"$vulkan_devices"; then
            pass "$model: models.backend $backend loaded the model on Vulkan: $device"
        else
            fail "$model: models.backend $backend did not log a listed Vulkan device"
        fi
        text=$(normalize <"$work/$model-$backend.txt")
        if [ "$text" = "$reference" ]; then
            pass "$model: Vulkan text = CPU text"
        else
            fail "$model: Vulkan text differs from the CPU text"
            printf '  cpu:    %s\n  vulkan: %s\n' "$reference" "$text"
        fi
    done

    # -----------------------------------------------------------------------
    step "$model: no Vulkan driver"
    # -----------------------------------------------------------------------
    # The loader finds no driver: like a machine whose GPU driver is missing.
    (
        failures=0
        unset GGML_VK_VISIBLE_DEVICES
        export VK_DRIVER_FILES=$work/no-driver.json VK_ICD_FILENAMES=$work/no-driver.json
        if transcribe "$model-auto-nodriver" "$model" auto; then
            if loaded_line "$work/$model-auto-nodriver.log" | grep -F 'backend CPU' >/dev/null; then
                pass "$model: without a driver, models.backend auto falls back to the CPU"
            else
                fail "$model: without a driver, models.backend auto did not fall back to the CPU"
            fi
            if [ "$(normalize <"$work/$model-auto-nodriver.txt")" = "$reference" ]; then
                pass "$model: CPU fallback text = CPU text"
            else
                fail "$model: CPU fallback text differs from the CPU text"
            fi
        else
            fail "$model: without a driver, models.backend auto failed instead of falling back to the CPU"
        fi
        if transcribe "$model-vulkan-nodriver" "$model" vulkan; then
            fail "$model: without a driver, models.backend vulkan did not fail"
        elif grep -F 'found no vulkan device' "$work/$model-vulkan-nodriver.log" >/dev/null; then
            pass "$model: without a driver, models.backend vulkan stops with a clear error"
        else
            fail "$model: without a driver, models.backend vulkan failed without saying that no Vulkan device was found"
        fi
        exit "$failures"
    ) || failures=$((failures + $?))
done

step "result"
if [ "$failures" -ne 0 ]; then
    echo "$failures check(s) failed"
    exit 1
fi
echo "all checks passed"
