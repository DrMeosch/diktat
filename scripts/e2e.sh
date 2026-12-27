#!/usr/bin/env bash
# End-to-end test of a built diktat binary on a machine without a sound card,
# keyboard or X server (a CI agent, a container, a server).
#
#   scripts/e2e.sh [path/to/diktat]        default: target/release/diktat
#
# What is real: the binary, the model download from Hugging Face with its
# checksum, the ALSA capture and playback path (cpal), resampling, Silero VAD,
# the speech engine, the control socket, SIGUSR2, a reload on SIGUSR1, the
# external-script output, the text filter that rewrites one profile's text
# before that output,
# the status file and signal for status bars, the transcript history listed
# and delivered again after a restart of the daemon (`diktat history`,
# `diktat last`, `diktat last 2`), the warnings for a
# microphone that delivers only digital silence or whose source is muted, the
# answer of `diktat start` when the recording cannot start, the speaker muted
# with pactl while recording (`audio.mute_output`), a daemon without a
# desktop notification service, and the shutdown.
#
# What is simulated: the microphone is a PulseAudio null sink whose monitor is
# the default recording device, and tests/fixtures/jfk.wav is played into it
# in real time. A microphone that delivers digital silence is a recording of
# zeros played into it, and a quiet room is low noise. scripts/pipewire-e2e.sh runs the microphone part on
# PipeWire. Shortcuts are replaced by the control socket and SIGUSR2,
# because they need an X server (`cargo test --test x11` covers them on Xvfb).
# There is no session bus, so no notification service: scripts/pipewire-e2e.sh
# runs one.
# The status bar is a script that counts the signals it gets.
#
# Needs: pulseaudio, pulseaudio-utils (pactl, paplay), the ALSA PulseAudio
# plugin (libasound2-plugins on Debian/Ubuntu, pulseaudio-alsa on Arch),
# python3 and network access to Hugging Face. Everything the test writes
# stays in one temporary directory, which is also HOME for the run.
#
# Environment:
#   DIKTAT_E2E_MODELS  two catalog ids: the profile driven through the control
#                      socket and the default profile driven by SIGUSR2
#   DIKTAT_E2E_DIR     keep logs, recordings and transcripts here instead of
#                      deleting them

set -euo pipefail

repo=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
bin=$(realpath "${1:-$repo/target/release/diktat}")
wav=$repo/tests/fixtures/jfk.wav
phrase="ask not what your country can do for you" # spoken in the recording
# The text filter of profile signal writes "land" for "country".
filtered_phrase="ask not what your land can do for you"
read -r model_socket model_signal <<<"${DIKTAT_E2E_MODELS:-whisper-tiny moonshine-tiny}"

[ -x "$bin" ] || { echo "no diktat binary at $bin (build it with: cargo build --release)" >&2; exit 2; }
[ -n "${model_signal:-}" ] || { echo "DIKTAT_E2E_MODELS must name two models" >&2; exit 2; }
for tool in pulseaudio pactl paplay python3; do
    command -v "$tool" >/dev/null || { echo "missing tool: $tool" >&2; exit 2; }
done

if [ -n "${DIKTAT_E2E_DIR:-}" ]; then
    mkdir -p "$DIKTAT_E2E_DIR"
    work=$(realpath "$DIKTAT_E2E_DIR")
    keep=1
else
    work=$(mktemp -d)
    keep=0
fi

# A private HOME keeps the user's configuration, models and PulseAudio out of the test.
export HOME=$work/home
export XDG_CONFIG_HOME=$HOME/.config XDG_DATA_HOME=$HOME/.local/share XDG_RUNTIME_DIR=$work/run
# JOURNAL_STREAM: under systemd diktat leaves timestamps to journald; here they belong in the log.
unset DISPLAY WAYLAND_DISPLAY PULSE_SERVER JOURNAL_STREAM
# Desktop notifications must not reach the desktop of whoever runs the test.
export DBUS_SESSION_BUS_ADDRESS=unix:path=$work/run/no-bus
out=$work/typed.tsv
# A directory kept from an earlier run must not add to this run's results.
rm -rf "$work/audio" "$out" "$XDG_RUNTIME_DIR/diktat"
mkdir -p "$XDG_CONFIG_HOME/diktat" "$XDG_DATA_HOME" "$XDG_RUNTIME_DIR" "$work/audio"
# --save-audio refuses a directory other users can write to, whatever the umask.
chmod 700 "$XDG_RUNTIME_DIR" "$work/audio"

daemon_log=$work/daemon.log
daemon_pid=
bar_pid=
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
    if [ -n "$bar_pid" ]; then
        kill "$bar_pid" 2>/dev/null || true
        wait "$bar_pid" 2>/dev/null || true
    fi
    pulseaudio --kill 2>/dev/null || true
    if [ "$status" -ne 0 ] || [ "$failures" -ne 0 ]; then
        step "daemon log"
        cat "$daemon_log" 2>/dev/null || true
        step "pulseaudio log"
        cat "$work/pulse.log" 2>/dev/null || true
    fi
    [ "$keep" -eq 1 ] || rm -rf "$work"
}
trap cleanup EXIT

# Lowercase without punctuation, so "Ask not, what" and "ask not what" compare equal.
normalize() { tr '[:upper:]' '[:lower:]' | tr -d '[:punct:]' | tr -s '[:space:]' ' '; }

# Reads a transcript on stdin and looks for $1 (default $phrase). No `grep -q`:
# with pipefail an early exit would look like a failure.
contains_phrase() { normalize | grep -F "${1:-$phrase}" >/dev/null; }

# Field of `diktat status --json`.
status_field() {
    "$bin" status --json | python3 -c 'import json, sys; print(json.load(sys.stdin)[sys.argv[1]])' "$1"
}

# Wait up to 10 s for the command "$@" to succeed.
await() {
    local deadline=$((SECONDS + 10))
    until "$@" >/dev/null 2>&1; do
        [ "$SECONDS" -lt "$deadline" ] || return 1
        sleep 0.2
    done
}

# Wait until no recording is queued or being transcribed.
wait_idle() {
    local deadline=$((SECONDS + 300))
    while [ "$(status_field pending_jobs)" != 0 ]; do
        kill -0 "$daemon_pid" 2>/dev/null || { fail "the daemon died"; return 1; }
        [ "$SECONDS" -lt "$deadline" ] || { fail "transcription did not finish in 300 s"; return 1; }
        sleep 0.5
    done
}

# Play the recording into the virtual microphone, in real time.
speak() {
    paplay --device=diktat_mic "$wav"
    # Let the last samples travel through the monitor source before the recording stops.
    sleep 0.5
}

typed_lines() { [ -f "$out" ] && wc -l <"$out" || echo 0; }

# What the status bar shows, and how many signals it got.
status_file=$XDG_RUNTIME_DIR/diktat/status
bar_text() { cat "$status_file" 2>/dev/null || echo "(no file)"; }
bar_signals() { [ -f "$work/bar-signals" ] && wc -l <"$work/bar-signals" || echo 0; }

# Does the status file hold $1, and did the bar get a signal since it had $2?
bar_shows() {
    local deadline=$((SECONDS + 5))
    [ "$(bar_text)" = "$1" ] || { fail "the status file holds '$(bar_text)', expected '$1'"; return; }
    until [ "$(bar_signals)" -gt "$2" ]; do
        [ "$SECONDS" -lt "$deadline" ] || { fail "the bar got no signal for '$1'"; return; }
        sleep 0.1
    done
    pass "the status bar shows '$1' and got a signal"
}

# Did line $2 of the script's output come from profile $1 and hold the
# recording's words ($3, default $phrase)?
typed_by() {
    local line
    line=$(sed -n "${2}p" "$out")
    [ "${line%%$'\t'*}" = "$1" ] && contains_phrase "${3:-$phrase}" <<<"${line#*$'\t'}"
}

# How often the text filter ran.
filter_runs() { [ -f "$work/filter-runs" ] && wc -l <"$work/filter-runs" || echo 0; }

# ---------------------------------------------------------------------------
step "virtual sound card (PulseAudio null sinks)"
# ---------------------------------------------------------------------------
cat >"$HOME/.asoundrc" <<'EOF'
pcm.!default { type pulse }
ctl.!default { type pulse }
EOF
run pulseaudio -n --daemonize=yes --exit-idle-time=-1 --log-target="file:$work/pulse.log" \
    --load=module-native-protocol-unix \
    --load="module-null-sink sink_name=diktat_speaker" \
    --load="module-null-sink sink_name=diktat_mic"
run pactl set-default-sink diktat_speaker
run pactl set-default-source diktat_mic.monitor
run pactl info | grep -E '^Default (Sink|Source)' || true

# ---------------------------------------------------------------------------
step "configuration"
# ---------------------------------------------------------------------------
cat >"$work/typed.sh" <<'EOF'
#!/bin/sh
# diktat's external_script: the text on stdin, the profile name as $1.
text=$(cat)
# Typing takes as long as the hold file exists.
while [ -e "$DIKTAT_E2E_HOLD" ]; do sleep 0.1; done
printf '%s\t%s\n' "$1" "$text" >>"$DIKTAT_E2E_OUT"
EOF
chmod +x "$work/typed.sh"
cat >"$work/filter.sh" <<'EOF'
#!/bin/sh
# diktat's text filter: the text on stdin, the rewritten text on stdout.
echo "$DIKTAT_PROFILE" >>"$DIKTAT_E2E_FILTER_RUNS"
sed -e 's/country/land/gI'
EOF
chmod +x "$work/filter.sh"
export DIKTAT_E2E_OUT=$out DIKTAT_E2E_HOLD=$work/hold DIKTAT_E2E_FILTER_RUNS=$work/filter-runs
rm -f "$DIKTAT_E2E_FILTER_RUNS"
rm -f "$DIKTAT_E2E_HOLD"

# The status bar: a process named diktat-e2e-bar that notes every
# SIGRTMIN+19, on which dwmblocks would read the status file again. The
# kernel names a script's process after the script when its #! line names
# the interpreter itself (not `env`).
mkdir -p "$work/bin"
cat >"$work/bin/diktat-e2e-bar" <<EOF
#!$(command -v bash)
trap 'echo >>"$work/bar-signals"' RTMIN+19
echo ready >"$work/bar-ready"
while :; do sleep 1 & wait \$!; done
EOF
chmod +x "$work/bin/diktat-e2e-bar"

cat >"$XDG_CONFIG_HOME/diktat/config.yml" <<EOF
default_profile: signal
output:
  method: external_script
  script: $work/typed.sh
profiles:
  socket:
    # Without an X server the shortcut cannot be registered; the daemon says so
    # and keeps working through the control socket.
    shortcut: f13
    model: $model_socket
  signal:
    model: $model_signal
    language: en
    output:
      filter: {command: [$work/filter.sh]}
status:
  icons: {recording: REC, transcribing: BUSY, error: ERR, idle: IDLE}
  signal_process: diktat-e2e-bar
audio:
  mute_output: true
EOF
run cat "$XDG_CONFIG_HOME/diktat/config.yml"
# Digital silence, as a muted microphone delivers it.
python3 -c '
import sys, wave
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(16000)
    w.writeframes(bytes(2 * 16000 * int(sys.argv[2])))
' "$work/zeros.wav" 4
run "$bin" --version
paplay --device=diktat_mic "$work/zeros.wav" &
player=$!
sleep 0.5
run "$bin" check | tee "$work/check.txt"
wait "$player"
if grep -F "profile signal filters the text with \`$work/filter.sh\`" "$work/check.txt" >/dev/null &&
    ! grep -F 'profile socket filters' "$work/check.txt" >/dev/null &&
    ! grep -F 'cannot run' "$work/check.txt" >/dev/null; then
    pass "check reports the text filter of profile signal only"
else
    fail "check does not report the text filter of profile signal alone"
fi
# The virtual microphone plays zeros: check records digital silence.
if grep -F 'microphone: Default Audio Device (the system default)' "$work/check.txt" >/dev/null &&
    grep -F 'delivered only digital silence' "$work/check.txt" >/dev/null; then
    pass "check names the microphone and warns that it records digital silence"
else
    fail "check does not name the microphone or warn about its digital silence"
fi

# ---------------------------------------------------------------------------
step "model download"
# ---------------------------------------------------------------------------
run "$bin" models download
run "$bin" models download
"$bin" models list --all >"$work/models.txt"
downloaded=$(awk -v a="$model_socket" -v b="$model_signal" \
    '$1 == "*" && ($2 == a || $2 == b)' "$work/models.txt" | wc -l)
if [ "$downloaded" -eq 2 ]; then
    pass "models list --all marks both models as downloaded"
else
    cat "$work/models.txt"
    fail "models list --all marks $downloaded of the two models as downloaded"
fi
run "$bin" check | tee "$work/check.txt"
if grep -F 'not downloaded' "$work/check.txt" >/dev/null; then
    fail "check still reports a missing model"
else
    pass "check reports no missing model"
fi

# ---------------------------------------------------------------------------
step "devices"
# ---------------------------------------------------------------------------
run "$bin" devices | tee "$work/devices.txt"
if sed -n '/^Microphones:/,/^$/p' "$work/devices.txt" | grep -F '(default)' >/dev/null; then
    pass "a default microphone is listed"
else
    fail "no default microphone is listed"
fi

# ---------------------------------------------------------------------------
step "diktat transcribe (file in, text out)"
# ---------------------------------------------------------------------------
for profile in socket signal; do
    run "$bin" transcribe "$wav" -p "$profile" | tee "$work/transcribe-$profile.txt"
    expected=$phrase
    [ "$profile" = socket ] || expected=$filtered_phrase
    if contains_phrase "$expected" <"$work/transcribe-$profile.txt"; then
        pass "transcribe -p $profile recognized the recording"
    else
        fail "transcribe -p $profile did not contain: $expected"
    fi
done
run "$bin" transcribe "$wav" -p signal --no-filter | tee "$work/transcribe-unfiltered.txt"
if contains_phrase <"$work/transcribe-unfiltered.txt"; then
    pass "transcribe --no-filter left the text of profile signal unfiltered"
else
    fail "transcribe --no-filter did not contain: $phrase"
fi

python3 -c '
import sys, wave
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(16000)
    w.writeframes(bytes(2 * 16000 * 3))
' "$work/silence.wav"
# A quiet room: noise about 66 dB below full scale, no speech.
python3 -c '
import random, struct, sys, wave
random.seed(7)
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(16000)
    w.writeframes(b"".join(struct.pack("<h", random.randint(-16, 16)) for _ in range(16000 * 3)))
' "$work/room.wav"
run "$bin" transcribe "$work/silence.wav" -p socket | tee "$work/transcribe-silence.txt"
if [ -s "$work/transcribe-silence.txt" ]; then
    fail "transcribe printed text for three seconds of silence"
else
    pass "transcribe prints nothing for silence"
fi

# ---------------------------------------------------------------------------
step "diktat record (microphone test)"
# ---------------------------------------------------------------------------
paplay --device=diktat_mic "$wav" &
player=$!
run "$bin" record "$work/record.wav" --secs 3 | tee "$work/record.txt"
wait "$player"
if grep -E 'nearly silent|digital silence' "$work/record.txt" >/dev/null; then
    fail "record captured silence although the recording was playing"
else
    pass "record captured audio from the virtual microphone"
fi

# ---------------------------------------------------------------------------
step "daemon"
# ---------------------------------------------------------------------------
rm -f "$work/bar-signals" "$work/bar-ready"
"$work/bin/diktat-e2e-bar" &
bar_pid=$!
until [ -f "$work/bar-ready" ]; do sleep 0.1; done
# An icon left by a daemon that did not stop cleanly, in the directory it
# created; the file has the mode of this shell's umask, not diktat's.
install -d -m 700 "$(dirname "$status_file")"
echo REC >"$status_file"
chmod 644 "$status_file"
printf '$ %s\n' "$bin run --debug --save-audio $work/audio &"
"$bin" run --debug --save-audio "$work/audio" >"$work/daemon.out" 2>"$daemon_log" &
daemon_pid=$!
deadline=$((SECONDS + 60))
until "$bin" status >/dev/null 2>&1; do
    kill -0 "$daemon_pid" 2>/dev/null || { fail "the daemon exited during startup"; exit 1; }
    [ "$SECONDS" -lt "$deadline" ] || { fail "the daemon did not answer within 60 s"; exit 1; }
    sleep 0.2
done
run "$bin" status
[ "$(status_field shortcuts)" = "unavailable: DISPLAY is not set" ] ||
    fail "status says the shortcuts are '$(status_field shortcuts)' without an X server"
bar_shows IDLE 0
modes=$(stat -c '%a' "$(dirname "$status_file")" "$status_file" | tr '\n' ' ')
[ "$modes" = "700 600 " ] || fail "the status directory and file have modes $modes, expected 700 600"

step "dictation through the control socket (profile socket)"
signals=$(bar_signals)
run "$bin" start socket
[ "$(status_field state)" = recording ] || fail "state is not recording after start"
bar_shows REC "$signals"
speak
signals=$(bar_signals)
touch "$DIKTAT_E2E_HOLD"
stop_started=$(date +%s%N)
run "$bin" stop
stop_ms=$((($(date +%s%N) - stop_started) / 1000000))
# Stopping waits for audio.extra_recording_ms (120 ms) and converts the
# recording to 16 kHz. More than that delays the stop tone and the next
# shortcut, because the daemon handles nothing else meanwhile.
if [ "$stop_ms" -le 400 ]; then
    pass "stop answered after $stop_ms ms"
else
    fail "stop took $stop_ms ms to answer, more than 400 ms"
fi
bar_shows BUSY "$signals"
signals=$(bar_signals)
rm "$DIKTAT_E2E_HOLD"
wait_idle
bar_shows IDLE "$signals"
run cat "$out"
if [ "$(typed_lines)" -eq 1 ] && typed_by socket 1; then
    pass "the script received the transcript of profile socket"
else
    fail "the script did not receive the expected transcript of profile socket"
fi

step "dictation through SIGUSR2 (default profile signal)"
run kill -USR2 "$daemon_pid"
deadline=$((SECONDS + 10))
until [ "$(status_field state)" = recording ]; do
    [ "$SECONDS" -lt "$deadline" ] || { fail "SIGUSR2 did not start a recording"; break; }
    sleep 0.1
done
[ "$(status_field recording_profile)" = signal ] || fail "SIGUSR2 did not use the default profile"
speak
run kill -USR2 "$daemon_pid"
sleep 0.5
wait_idle
run cat "$out"
if [ "$(typed_lines)" -eq 2 ] && typed_by signal 2 "$filtered_phrase"; then
    pass "the script received the filtered transcript of profile signal"
else
    fail "the script did not receive the filtered transcript of profile signal"
fi
# `transcribe -p signal` ran the filter once before; profile socket has none.
if [ "$(filter_runs)" -eq 2 ] && [ "$(sed -n 2p "$work/filter-runs")" = signal ]; then
    pass "the text filter ran once for the dictation, with DIKTAT_PROFILE=signal"
else
    fail "the text filter ran $(filter_runs) times, expected 2 (transcribe and the dictation)"
fi

step "toggle, with a recording of a quiet room"
run "$bin" toggle socket
paplay --device=diktat_mic "$work/room.wav" &
player=$!
sleep 2
run "$bin" toggle
wait "$player"
wait_idle
if grep -F '[socket] no speech detected' "$daemon_log" >/dev/null &&
    ! grep -F 'digital silence' "$daemon_log" >/dev/null && [ "$(typed_lines)" -eq 2 ]; then
    pass "a quiet room was transcribed to no speech and nothing was typed"
else
    fail "a recording of a quiet room was not dropped as no speech"
fi

step "cancel"
speaker_mute() { LC_ALL=C pactl get-sink-mute diktat_speaker; }
speaker_muted() { [ "$(speaker_mute)" = "Mute: $1" ]; }
run speaker_mute
run "$bin" start signal
paplay --device=diktat_mic "$wav" &
player=$!
sleep 2
if speaker_muted yes; then
    pass "the speaker is muted while recording"
else
    fail "the speaker is not muted while recording: $(speaker_mute)"
fi
run "$bin" cancel
[ "$(bar_text)" = IDLE ] || fail "the status file holds '$(bar_text)' after the cancel"
if await speaker_muted no; then
    pass "the speaker is unmuted after the cancel"
else
    fail "the speaker is still muted after the cancel"
fi
if grep -F "muted the sound output \`diktat_speaker\` (pactl) while recording" "$daemon_log" >/dev/null; then
    pass "the daemon muted the speaker with pactl"
else
    fail "the daemon did not mute the speaker with pactl"
fi
wait "$player"
wait_idle
if [ "$(status_field state)" = idle ] && [ "$(typed_lines)" -eq 2 ]; then
    pass "the cancelled recording was discarded"
else
    fail "cancel left state $(status_field state) and $(typed_lines) typed lines"
fi

step "toggle, with a microphone that delivers digital silence"
paplay --device=diktat_mic "$work/zeros.wav" &
player=$!
sleep 0.5
run "$bin" toggle socket
sleep 2
signals=$(bar_signals)
if run "$bin" toggle 2>"$work/toggle-silence.txt"; then
    fail "the toggle that stopped a recording of digital silence succeeded"
elif grep -F "error: the microphone \`Default Audio Device\` delivered only digital silence: " "$work/toggle-silence.txt" >/dev/null; then
    pass "the toggle that stopped a recording of digital silence failed with what to check"
else
    fail "the toggle that stopped a recording of digital silence failed without saying why: $(cat "$work/toggle-silence.txt")"
fi
wait "$player"
if grep -F "[socket] the microphone \`Default Audio Device\` delivered only digital silence" "$daemon_log" >/dev/null &&
    [ "$(status_field pending_jobs)" = 0 ] && [ "$(typed_lines)" -eq 2 ]; then
    pass "digital silence was reported as a microphone problem, not transcribed"
else
    fail "digital silence was not reported as a microphone problem"
fi
bar_shows ERR "$signals"
# The error icon stays for status.error_secs (3 s); the next error must show anew.
deadline=$((SECONDS + 10))
until [ "$(bar_text)" = IDLE ]; do
    [ "$SECONDS" -lt "$deadline" ] || { fail "the error icon stayed for more than 10 s"; break; }
    sleep 0.2
done

step "start, with the default source muted"
run pactl set-source-mute diktat_mic.monitor 1
signals=$(bar_signals)
if run "$bin" start socket 2>"$work/start-muted.txt"; then
    fail "start succeeded with the source muted"
elif grep -Fx "error: cannot record: microphone \`Default Audio Device\`: the default source of the sound server is muted; unmute it with \`wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0\` or \`pactl set-source-mute @DEFAULT_SOURCE@ 0\`" "$work/start-muted.txt" >/dev/null; then
    pass "start failed and said why the recording cannot start"
else
    fail "start did not say why the recording cannot start"
fi
cat "$work/start-muted.txt"
run pactl set-source-mute diktat_mic.monitor 0
if [ "$(status_field state)" = idle ] &&
    grep -F "[socket] cannot record: microphone \`Default Audio Device\`: the default source of the sound server is muted; unmute it with \`wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0\` or \`pactl set-source-mute @DEFAULT_SOURCE@ 0\`" "$daemon_log" >/dev/null; then
    pass "a muted source was refused at the start, with the command that unmutes it"
else
    fail "a muted source was not refused at the start with the command that unmutes it"
fi
bar_shows ERR "$signals"

step "status and saved recordings"
run "$bin" status
[ "$(status_field completed)" = 2 ] || fail "status counts $(status_field completed) completed dictations, expected 2"
[ "$(status_field failed)" = 0 ] || fail "status counts $(status_field failed) failed dictations"
run ls -l "$work/audio"
saved=$(find "$work/audio" -name '*.wav' | wc -l)
[ "$saved" -eq 4 ] ||
    fail "--save-audio kept $saved recordings, expected 4 (two dictations, the quiet room and the digital silence)"
shared=$(find "$work/audio" -name '*.wav' -perm /077 | wc -l)
[ "$shared" -eq 0 ] || fail "$shared saved recordings can be read by other users"

step "unknown profile and second instance"
if "$bin" start nope 2>"$work/unknown.txt"; then
    fail "start with an unknown profile succeeded"
else
    run cat "$work/unknown.txt"
    pass "an unknown profile is refused"
fi
if "$bin" run 2>"$work/second.txt"; then
    fail "a second daemon started on the same socket"
else
    run cat "$work/second.txt"
    pass "a second daemon is refused"
fi

step "shutdown"
signals=$(bar_signals)
run kill -TERM "$daemon_pid"
if wait "$daemon_pid"; then
    pass "the daemon exited with status 0"
else
    fail "the daemon exited with status $?"
fi
daemon_pid=
[ ! -e "$XDG_RUNTIME_DIR/diktat.sock" ] || fail "the control socket was left behind"
bar_shows "(no file)" "$signals"

step "the transcript history again, after a restart of the daemon"
history_file=$XDG_RUNTIME_DIR/diktat/history
if [ -f "$history_file" ] && [ "$(stat -c '%a' "$history_file")" = 600 ]; then
    pass "the transcripts are kept in a private file"
else
    fail "no private file holds the transcripts ($(stat -c '%a' "$history_file" 2>&1))"
fi
printf '$ %s\n' "$bin run --debug &"
"$bin" run --debug >>"$work/daemon.out" 2>>"$daemon_log" &
daemon_pid=$!
deadline=$((SECONDS + 60))
until "$bin" status >/dev/null 2>&1; do
    kill -0 "$daemon_pid" 2>/dev/null || { fail "the daemon exited during startup"; exit 1; }
    [ "$SECONDS" -lt "$deadline" ] || { fail "the daemon did not answer within 60 s"; exit 1; }
    sleep 0.2
done
[ "$(status_field last_transcript)" = kept ] ||
    fail "status says the last transcript is '$(status_field last_transcript)' after the restart"
run "$bin" last
run cat "$out"
# The script gets the last dictation (profile signal) once more, as it got it
# then: filtered, without running the filter again.
if [ "$(typed_lines)" -eq 3 ] && [ "$(sed -n 3p "$out")" = "$(sed -n 2p "$out")" ]; then
    pass "diktat last handed the same transcript to the script again"
else
    fail "diktat last did not hand the last transcript to the script again"
fi
[ "$(filter_runs)" -eq 2 ] || fail "diktat last ran the text filter again ($(filter_runs) runs)"
run "$bin" last --print | tee "$work/last.txt"
if [ "$(cat "$work/last.txt")" = "$(sed -n 2p "$out" | cut -f2-)" ]; then
    pass "diktat last --print printed the last transcript"
else
    fail "diktat last --print printed something else"
fi
# Both dictations are listed, the newest first, as they were delivered.
run "$bin" history
run "$bin" history --json | tee "$work/history.json"
listed=$(python3 -c '
import json, sys
for e in json.load(open(sys.argv[1])):
    print(e["number"], e["profile"], e["text"], sep="\t")
' "$work/history.json")
expected=$(printf '1\t%s\n2\t%s' "$(sed -n 2p "$out")" "$(sed -n 1p "$out")")
if [ "$listed" = "$expected" ]; then
    pass "diktat history lists both dictations, the newest first"
else
    fail "diktat history listed $(printf '%q' "$listed")"
fi
# The older one goes to the script once more, from its own profile.
run "$bin" last 2
run cat "$out"
if [ "$(typed_lines)" -eq 4 ] && [ "$(sed -n 4p "$out")" = "$(sed -n 1p "$out")" ]; then
    pass "diktat last 2 handed the older transcript to the script again"
else
    fail "diktat last 2 did not hand the older transcript to the script again"
fi
run "$bin" history clear
run "$bin" history --json | tee "$work/history.json"
if [ "$(tr -d '[:space:]' <"$work/history.json")" = "[]" ] && [ ! -e "$history_file" ]; then
    pass "diktat history clear forgot the transcripts"
else
    fail "diktat history clear left transcripts behind"
fi

step "a changed configuration, read again on SIGUSR1"
# How often a speech model was loaded, by either daemon.
loads() { grep -cE ' loaded [^ ]+\.gguf \(' "$daemon_log" || true; }
dictate_socket() {
    run "$bin" start socket
    speak
    run "$bin" stop
    wait_idle
    run cat "$out"
}
before=$(loads)
dictate_socket
# Profile socket gets the text filter too.
sed -i "s|^    model: $model_socket\$|&\n    output:\n      filter: {command: [$work/filter.sh]}|" \
    "$XDG_CONFIG_HOME/diktat/config.yml"
run kill -USR1 "$daemon_pid"
await grep -F 'configuration reloaded' "$daemon_log" || fail "SIGUSR1 did not reload the configuration"
dictate_socket
if [ "$(typed_lines)" -eq 6 ] && typed_by socket 5 && typed_by socket 6 "$filtered_phrase"; then
    pass "the dictation after the reload went through the new text filter"
else
    fail "the reload did not take the new text filter into use"
fi
if [ "$(loads)" -eq $((before + 1)) ]; then
    pass "the model stayed loaded across the reload"
else
    fail "the model was loaded $(($(loads) - before)) times, expected once"
fi
run kill -TERM "$daemon_pid"
wait "$daemon_pid" || fail "the restarted daemon exited with status $?"
daemon_pid=

step "without a desktop notification service"
# The errors above were for the desktop too; each daemon said once that it
# cannot show them, and went on.
missing=$(grep -cF "desktop notifications cannot be shown" "$daemon_log" || true)
if [ "$missing" -le 2 ] && [ "$missing" -ge 1 ]; then
    pass "each daemon logged the missing notification service at most once"
else
    fail "the missing notification service was logged $missing times"
fi

step "daemon log"
cat "$daemon_log"

step "result"
if [ "$failures" -ne 0 ]; then
    echo "$failures check(s) failed"
    exit 1
fi
echo "all checks passed"
