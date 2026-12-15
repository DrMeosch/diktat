#!/usr/bin/env bash
# End-to-end test of the microphone path of a built diktat binary on PipeWire,
# the sound server of most Linux desktops, on a machine without a sound card,
# keyboard or X server (a CI runner, a container, a server).
#
#   scripts/pipewire-e2e.sh [path/to/diktat]        default: target/release/diktat
#
# What is real: the binary, PipeWire with WirePlumber and pipewire-pulse in a
# private session, the ALSA default device of pipewire-alsa and of the ALSA
# PulseAudio plugin (the two ways the ALSA default reaches PipeWire), the mute
# switch and volume of the default source as wpctl sets them, the ALSA JACK
# plugin that `diktat devices` loads, `diktat record`, `diktat check`, and
# dictation through the daemon with the external-script output.
#
# What is simulated: the microphone is a PipeWire source that records what is
# played into a null sink, and tests/fixtures/jfk.wav is played into it in
# real time. A microphone that delivers digital silence is the monitor of a
# second null sink that nothing plays into. The status bar is the status file.
#
# Needs: pipewire, wireplumber, pipewire-pulse, pipewire-alsa, wpctl,
# pulseaudio-utils (pactl, paplay), dbus-daemon, the ALSA PulseAudio and JACK
# plugins (libasound2-plugins on Debian/Ubuntu), libjack (libjack-jackd2-0),
# python3 and network access to Hugging Face. Everything the test writes stays
# in one temporary directory, which is also HOME for the run.
#
# Environment:
#   DIKTAT_E2E_MODEL  catalog id of the model for the dictation (default whisper-tiny)
#   DIKTAT_E2E_DIR    keep logs, recordings and transcripts here instead of
#                     deleting them

set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bin=$(realpath "${1:-$repo/target/release/diktat}")
wav=$repo/tests/fixtures/jfk.wav
phrase="ask not what your country can do for you" # spoken in the recording
model=${DIKTAT_E2E_MODEL:-whisper-tiny}
mic="Default Audio Device" # what cpal calls the ALSA default device

[ -x "$bin" ] || { echo "no diktat binary at $bin (build it with: cargo build --release)" >&2; exit 2; }
for tool in pipewire wireplumber pipewire-pulse wpctl pactl paplay dbus-daemon python3; do
    command -v "$tool" >/dev/null || { echo "missing tool: $tool" >&2; exit 2; }
done
# Without them `diktat devices` has no JACK messages to keep off the terminal.
[ -n "$(find /usr/lib /usr/lib64 -name libjack.so.0 2>/dev/null)" ] ||
    { echo "missing libjack.so.0 (libjack-jackd2-0)" >&2; exit 2; }
grep -rlF 'type jack' /etc/alsa/conf.d /usr/share/alsa/alsa.conf.d >/dev/null 2>&1 ||
    { echo "missing the ALSA JACK plugin configuration (libasound2-plugins)" >&2; exit 2; }

if [ -n "${DIKTAT_E2E_DIR:-}" ]; then
    mkdir -p "$DIKTAT_E2E_DIR"
    work=$(realpath "$DIKTAT_E2E_DIR")
    keep=1
else
    work=$(mktemp -d)
    keep=0
fi

# A private HOME and session keep the user's configuration, models, sound
# server and its saved mute and volume state out of the test.
export HOME=$work/home
export XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share XDG_STATE_HOME=$HOME/.local/state
export XDG_RUNTIME_DIR=$work/run
# JOURNAL_STREAM: under systemd diktat leaves timestamps to journald; here they belong in the log.
unset DISPLAY WAYLAND_DISPLAY PULSE_SERVER PIPEWIRE_REMOTE JOURNAL_STREAM DBUS_SESSION_BUS_ADDRESS
out=$work/typed.tsv
rm -rf "$HOME" "$XDG_RUNTIME_DIR" "$out"
mkdir -p "$XDG_CONFIG_HOME/diktat" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"

daemon_log=$work/daemon.log
daemon_pid=
dbus_pid=
server_pids=()
failures=0

step() { printf '\n=== %s\n' "$*"; }
# The command line goes to stderr, so `run ... | tee file` keeps only the output.
run() { printf '$ %s\n' "$*" >&2; "$@"; }
fail() { printf 'FAIL: %s\n' "$*"; failures=$((failures + 1)); }
pass() { printf 'ok: %s\n' "$*"; }

cleanup() {
    status=$?
    if [ -n "$daemon_pid" ] && kill -0 "$daemon_pid" 2>/dev/null; then
        kill -TERM "$daemon_pid" 2>/dev/null || true
        wait "$daemon_pid" 2>/dev/null || true
    fi
    for pid in "${server_pids[@]}"; do
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    [ -z "$dbus_pid" ] || kill "$dbus_pid" 2>/dev/null || true
    if [ "$status" -ne 0 ] || [ "$failures" -ne 0 ]; then
        for log in daemon pipewire wireplumber pipewire-pulse; do
            step "$log log"
            cat "$work/$log.log" 2>/dev/null || true
        done
    fi
    [ "$keep" -eq 1 ] || rm -rf "$work"
}
trap cleanup EXIT

# Lowercase without punctuation, so "Ask not, what" and "ask not what" compare equal.
normalize() { tr '[:upper:]' '[:lower:]' | tr -d '[:punct:]' | tr -s '[:space:]' ' '; }

# Wait up to 10 s for the command "$@" to succeed.
await() {
    local deadline=$((SECONDS + 10))
    until "$@" >/dev/null 2>&1; do
        [ "$SECONDS" -lt "$deadline" ] || return 1
        sleep 0.2
    done
}

# Play the recording into the virtual microphone, in real time.
speak() { paplay --device=diktat_room "$wav"; }

# Field of `diktat status --json`.
status_field() {
    "$bin" status --json | python3 -c 'import json, sys; print(json.load(sys.stdin)[sys.argv[1]])' "$1"
}

bar_text() { cat "$XDG_RUNTIME_DIR/diktat/status" 2>/dev/null || echo "(no file)"; }
bar_is() { [ "$(bar_text)" = "$1" ]; }
# Wait up to 10 s for the status bar to show $1.
bar_awaits() { await bar_is "$1"; }
typed_lines() { [ -f "$out" ] && wc -l <"$out" || echo 0; }

# Wait until no recording is queued or being transcribed.
wait_idle() {
    local deadline=$((SECONDS + 300))
    while [ "$(status_field pending_jobs)" != 0 ]; do
        kill -0 "$daemon_pid" 2>/dev/null || { fail "the daemon died"; return 1; }
        [ "$SECONDS" -lt "$deadline" ] || { fail "transcription did not finish in 300 s"; return 1; }
        sleep 0.5
    done
}

# ---------------------------------------------------------------------------
step "PipeWire session"
# ---------------------------------------------------------------------------
dbus_pid=$(dbus-daemon --session --address="unix:path=$XDG_RUNTIME_DIR/bus" --fork --print-pid)
export DBUS_SESSION_BUS_ADDRESS=unix:path=$XDG_RUNTIME_DIR/bus
pipewire >"$work/pipewire.log" 2>&1 &
server_pids+=($!)
await test -S "$XDG_RUNTIME_DIR/pipewire-0" || { fail "PipeWire did not start"; exit 1; }
wireplumber >"$work/wireplumber.log" 2>&1 &
server_pids+=($!)
pipewire-pulse >"$work/pipewire-pulse.log" 2>&1 &
server_pids+=($!)
await pactl info || { fail "pipewire-pulse did not start"; exit 1; }
# Tones go to diktat_out. What is played into diktat_room, diktat_mic records;
# the monitor of diktat_quiet, which nothing plays into, is digital silence.
run pactl load-module module-null-sink sink_name=diktat_out >/dev/null
run pactl load-module module-null-sink sink_name=diktat_room >/dev/null
run pactl load-module module-null-sink sink_name=diktat_quiet >/dev/null
run pactl load-module module-remap-source master=diktat_room.monitor source_name=diktat_mic \
    source_properties=device.description=diktat-mic >/dev/null
run pactl set-default-sink diktat_out
run pactl set-default-source diktat_mic
default_source_is() { [ "$(pactl get-default-source)" = "$1" ]; }
await default_source_is diktat_mic || { fail "diktat_mic is not the default source"; exit 1; }
await wpctl get-volume @DEFAULT_AUDIO_SOURCE@ || { fail "WirePlumber has no default source"; exit 1; }
run pactl info | grep -E '^(Server Name|Default (Sink|Source))' || true
run wpctl get-volume @DEFAULT_AUDIO_SOURCE@

cat >"$work/typed.sh" <<'EOF'
#!/bin/sh
# diktat's external_script: the text on stdin, the profile name as $1.
printf '%s\t%s\n' "$1" "$(cat)" >>"$DIKTAT_E2E_OUT"
EOF
chmod +x "$work/typed.sh"
export DIKTAT_E2E_OUT=$out
cat >"$XDG_CONFIG_HOME/diktat/config.yml" <<EOF
output:
  method: external_script
  script: $work/typed.sh
profiles:
  dictate:
    model: $model
    language: en
status:
  icons: {recording: REC, transcribing: BUSY, error: ERR, idle: IDLE}
  signal: null
  error_secs: 1
EOF

# The microphone checks for one way of reaching PipeWire through the ALSA
# default device; $1 names it, $2 is the server diktat names in its messages.
microphone_checks() {
    local how=$1 server=$2 log=$work/$1
    mkdir -p "$log"

    step "$how: diktat devices"
    run "$bin" devices >"$log/devices.txt" 2>"$log/devices.err" || fail "devices failed"
    cat "$log/devices.txt" "$log/devices.err"
    if grep -iE 'jack|cannot connect' "$log/devices.err" >/dev/null; then
        fail "devices printed JACK messages"
    else
        pass "devices printed no JACK messages"
    fi
    microphones=$(sed -n '/^Microphones:/,/^$/p' "$log/devices.txt")
    defaults=$(grep -cF '(default)' <<<"$microphones" || true)
    listed=$(grep -cF "$mic" <<<"$microphones" || true)
    if [ "$defaults" -eq 1 ] && [ "$listed" -eq 1 ]; then
        pass "the default microphone is listed once"
    else
        fail "the default microphone is listed $listed times, $defaults marked as default"
    fi

    step "$how: diktat record through the default device"
    speak &
    player=$!
    run "$bin" record "$log/record.wav" --secs 3 >"$log/record.txt" 2>&1 || fail "record failed"
    wait "$player"
    cat "$log/record.txt"
    if grep -F 'warning' "$log/record.txt" >/dev/null || ! grep -F 'wrote' "$log/record.txt" >/dev/null; then
        fail "record did not capture the recording through the default device"
    else
        pass "record captured the recording through the default device"
    fi

    step "$how: the default source muted"
    run wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 1
    run wpctl get-volume @DEFAULT_AUDIO_SOURCE@
    if run "$bin" record "$log/muted.wav" --secs 1 >"$log/muted.txt" 2>&1; then
        fail "record recorded from a muted source"
    elif grep -F "microphone \`$mic\`: the default source of $server is muted; unmute it with \`wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0\` or \`pactl set-source-mute @DEFAULT_SOURCE@ 0\`" "$log/muted.txt" >/dev/null; then
        pass "record refused the muted source and named the command that unmutes it"
    else
        fail "record did not say that the source is muted"
    fi
    cat "$log/muted.txt"
    run "$bin" check >"$log/check-muted.txt" 2>&1 || true
    cat "$log/check-muted.txt"
    if grep -F "warning: microphone \`$mic\`: the default source of $server is muted" "$log/check-muted.txt" >/dev/null; then
        pass "check warned that the source is muted"
    else
        fail "check did not warn that the source is muted"
    fi
    run wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0

    step "$how: the default source at volume 0"
    run wpctl set-volume @DEFAULT_AUDIO_SOURCE@ 0
    if run "$bin" record "$log/zero.wav" --secs 1 >"$log/zero.txt" 2>&1; then
        fail "record recorded from a source at volume 0"
    elif grep -F "the volume of the default source of $server is 0; raise it with \`wpctl set-volume @DEFAULT_AUDIO_SOURCE@ 100%\`" "$log/zero.txt" >/dev/null; then
        pass "record refused the source at volume 0 and named the command that raises it"
    else
        fail "record did not say that the volume of the source is 0"
    fi
    cat "$log/zero.txt"
    run wpctl set-volume @DEFAULT_AUDIO_SOURCE@ 1

    step "$how: a default source that delivers digital silence"
    run pactl set-default-source diktat_quiet.monitor
    run "$bin" record "$log/quiet.wav" --secs 1 >"$log/quiet.txt" 2>&1 || fail "record failed"
    cat "$log/quiet.txt"
    if grep -F "warning: the microphone \`$mic\` delivered only digital silence" "$log/quiet.txt" >/dev/null; then
        pass "record warned that the microphone delivered only digital silence"
    else
        fail "record did not warn about the digital silence"
    fi
    run "$bin" check >"$log/check-quiet.txt" 2>&1 || true
    cat "$log/check-quiet.txt"
    if grep -F "warning: the microphone \`$mic\` delivered only digital silence" "$log/check-quiet.txt" >/dev/null; then
        pass "check warned that the microphone delivers only digital silence"
    else
        fail "check did not warn about the digital silence"
    fi
    run pactl set-default-source diktat_mic
}

# ---------------------------------------------------------------------------
# The ALSA default device of pipewire-alsa (no ~/.asoundrc).
microphone_checks pipewire-alsa PipeWire
# The ALSA PulseAudio plugin as the default device, served by pipewire-pulse.
cat >"$HOME/.asoundrc" <<'EOF'
pcm.!default { type pulse }
ctl.!default { type pulse }
EOF
microphone_checks pulse-plugin 'the sound server'
rm "$HOME/.asoundrc"

# ---------------------------------------------------------------------------
step "daemon, started while the default source is muted"
# ---------------------------------------------------------------------------
run "$bin" models download
run wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 1
printf '$ %s\n' "$bin run --debug &"
"$bin" run --debug >"$work/daemon.out" 2>"$daemon_log" &
daemon_pid=$!
deadline=$((SECONDS + 60))
until "$bin" status >/dev/null 2>&1; do
    kill -0 "$daemon_pid" 2>/dev/null || { fail "the daemon exited during startup"; exit 1; }
    [ "$SECONDS" -lt "$deadline" ] || { fail "the daemon did not answer within 60 s"; exit 1; }
    sleep 0.2
done
if grep -F "microphone \`$mic\`: the default source of PipeWire is muted; unmute it with \`wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0\`" "$daemon_log" >/dev/null; then
    pass "the daemon warned at the start that the source is muted"
else
    fail "the daemon did not warn at the start that the source is muted"
fi
run "$bin" start dictate || true
if [ "$(status_field state)" = idle ] &&
    grep -F "[dictate] cannot record: microphone \`$mic\`: the default source of PipeWire is muted" "$daemon_log" >/dev/null &&
    bar_awaits ERR; then
    pass "a recording from the muted source was refused, and the status bar shows the error"
else
    fail "a recording from the muted source was not refused with an error (bar: $(bar_text))"
fi
run wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0
bar_awaits IDLE ||
    fail "the status bar still shows '$(bar_text)' after status.error_secs"

step "dictation through the default device"
run "$bin" start dictate
[ "$(status_field state)" = recording ] || fail "state is not recording after start"
speak
sleep 0.5
run "$bin" stop
wait_idle
run cat "$out"
if [ "$(typed_lines)" -eq 1 ] && normalize <"$out" | grep -F "$phrase" >/dev/null; then
    pass "the script received the transcript of the dictation"
else
    fail "the script did not receive the transcript of the dictation"
fi

step "dictation from a default source that delivers digital silence"
run pactl set-default-source diktat_quiet.monitor
run "$bin" start dictate
sleep 2
run "$bin" stop
if grep -F "[dictate] the microphone \`$mic\` delivered only digital silence" "$daemon_log" >/dev/null &&
    bar_awaits ERR && [ "$(status_field pending_jobs)" = 0 ] && [ "$(typed_lines)" -eq 1 ]; then
    pass "digital silence was reported as a microphone problem, not transcribed"
else
    fail "digital silence was not reported as a microphone problem (bar: $(bar_text))"
fi
run pactl set-default-source diktat_mic
if grep -iE 'jack|cannot connect' "$daemon_log" >/dev/null; then
    fail "the daemon log holds JACK messages"
else
    pass "the daemon log holds no JACK messages"
fi

step "shutdown"
run kill -TERM "$daemon_pid"
wait "$daemon_pid" || fail "the daemon exited with status $?"
daemon_pid=

step "daemon log"
cat "$daemon_log"

step "result"
if [ "$failures" -ne 0 ]; then
    echo "$failures check(s) failed"
    exit 1
fi
echo "all checks passed"
