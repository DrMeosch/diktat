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
# switch and volume of the default source as wpctl sets them, a sound server
# without a default source (its session manager stopped) and one that is
# gone, the ALSA JACK plugin that `diktat devices` loads, `diktat record`,
# `diktat check`, dictation through the daemon with the external-script
# output, the answer of `diktat start` when the recording cannot start, the desktop
# notifications on the session bus, the fallback to the default microphone
# while the configured one is not plugged in and its use once it is, and the
# sound output muted while recording (`audio.mute_output`) as wpctl reports
# it and as it sounds: the tones diktat plays and a tone played during the
# recording are captured from the default sink with pw-record.
#
# What is simulated: the microphone is a PipeWire source that records what is
# played into a null sink, and tests/fixtures/jfk.wav is played into it in
# real time. A microphone that delivers digital silence is the monitor of a
# second null sink that nothing plays into. The configured microphone plugged
# in while the daemon runs is an ALSA device of the PulseAudio plugin that
# ~/.asoundrc defines. The status bar is the status file.
# The desktop's notification service is a small Python one on the private
# session bus that writes down what it is asked to show.
#
# Needs: pipewire, wireplumber, pipewire-pulse, pipewire-alsa, wpctl,
# pw-record (pipewire-bin), pulseaudio-utils (pactl, paplay), dbus-daemon, the ALSA PulseAudio and JACK
# plugins (libasound2-plugins on Debian/Ubuntu), libjack (libjack-jackd2-0),
# python3 with PyGObject (python3-gi) and network access to Hugging Face. Everything the test writes stays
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
for tool in pipewire wireplumber pipewire-pulse wpctl pw-record pactl paplay dbus-daemon python3; do
    command -v "$tool" >/dev/null || { echo "missing tool: $tool" >&2; exit 2; }
done
# Without them `diktat devices` has no JACK messages to keep off the terminal.
[ -n "$(find /usr/lib /usr/lib64 -name libjack.so.0 2>/dev/null)" ] ||
    { echo "missing libjack.so.0 (libjack-jackd2-0)" >&2; exit 2; }
grep -rlF 'type jack' /etc/alsa/conf.d /usr/share/alsa/alsa.conf.d >/dev/null 2>&1 ||
    { echo "missing the ALSA JACK plugin configuration (libasound2-plugins)" >&2; exit 2; }
python3 -c 'from gi.repository import Gio' 2>/dev/null ||
    { echo "missing PyGObject (python3-gi) for the notification service" >&2; exit 2; }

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
daemon_log=$work/daemon.log
notified=$work/notifications.jsonl
# With DIKTAT_E2E_DIR a rerun starts afresh too.
rm -rf "$HOME" "$XDG_RUNTIME_DIR" "$out" "$daemon_log" "$work/daemon.out" "$notified"
mkdir -p "$XDG_CONFIG_HOME/diktat" "$XDG_DATA_HOME" "$XDG_STATE_HOME" "$XDG_RUNTIME_DIR"
chmod 700 "$XDG_RUNTIME_DIR"

daemon_pid=
dbus_pid=
notifications_pid=
capture_pid=
session_manager_pid=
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
    for pid in $capture_pid $session_manager_pid "${server_pids[@]}" $notifications_pid; do
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    [ -z "$dbus_pid" ] || kill "$dbus_pid" 2>/dev/null || true
    if [ "$status" -ne 0 ] || [ "$failures" -ne 0 ]; then
        for log in daemon pipewire wireplumber pipewire-pulse notification-service; do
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

# The desktop's notification service: what diktat asks it to show goes to
# $notified, one JSON object per line.
cat >"$work/notification-service.py" <<'EOF'
"""A desktop notification service (org.freedesktop.Notifications) that
writes down each notification instead of showing it."""
import json
import sys

from gi.repository import Gio, GLib

INTERFACE = """
<node>
  <interface name="org.freedesktop.Notifications">
    <method name="GetCapabilities"><arg type="as" direction="out"/></method>
    <method name="Notify">
      <arg type="s"/><arg type="u"/><arg type="s"/><arg type="s"/><arg type="s"/>
      <arg type="as"/><arg type="a{sv}"/><arg type="i"/>
      <arg type="u" direction="out"/>
    </method>
    <method name="CloseNotification"><arg type="u"/></method>
    <method name="GetServerInformation">
      <arg type="s" direction="out"/><arg type="s" direction="out"/>
      <arg type="s" direction="out"/><arg type="s" direction="out"/>
    </method>
  </interface>
</node>
"""
log, ready = sys.argv[1], sys.argv[2]
last_id = 0


def call(connection, sender, path, interface, method, parameters, invocation):
    global last_id
    if method == "GetCapabilities":
        invocation.return_value(GLib.Variant("(as)", (["body"],)))
    elif method == "GetServerInformation":
        info = ("diktat-e2e-notifications", "diktat", "1.0", "1.2")
        invocation.return_value(GLib.Variant("(ssss)", info))
    elif method == "Notify":
        app, replaces, icon, summary, body, actions, hints, timeout = parameters.unpack()
        if replaces == 0:
            last_id += 1
        shown = replaces or last_id
        record = {
            "id": shown,
            "replaces": replaces,
            "app": app,
            "icon": icon,
            "summary": summary,
            "body": body,
            "urgency": hints.get("urgency"),
            "timeout": timeout,
        }
        with open(log, "a") as f:
            f.write(json.dumps(record) + "\n")
        invocation.return_value(GLib.Variant("(u)", (shown,)))
    else:
        invocation.return_value(None)


def bus_acquired(connection, name):
    info = Gio.DBusNodeInfo.new_for_xml(INTERFACE).interfaces[0]
    connection.register_object("/org/freedesktop/Notifications", info, call, None, None)


def name_acquired(connection, name):
    open(ready, "w").close()


def name_lost(connection, name):
    sys.exit("cannot own the name " + name)


Gio.bus_own_name(
    Gio.BusType.SESSION,
    "org.freedesktop.Notifications",
    Gio.BusNameOwnerFlags.NONE,
    bus_acquired,
    name_acquired,
    name_lost,
)
GLib.MainLoop().run()
EOF
start_notification_service() {
    rm -f "$work/notification-service.ready"
    python3 "$work/notification-service.py" "$notified" "$work/notification-service.ready" \
        >>"$work/notification-service.log" 2>&1 &
    notifications_pid=$!
    await test -e "$work/notification-service.ready" ||
        { fail "the notification service did not start"; exit 1; }
}
stop_notification_service() {
    kill "$notifications_pid" 2>/dev/null || true
    wait "$notifications_pid" 2>/dev/null || true
    notifications_pid=
}
# The notifications whose summary starts with $1, one per line:
# "<id> <id it replaces> <urgency> <body>".
notifications() {
    python3 - "$notified" "$1" <<'EOF'
import json, sys
path, summary = sys.argv[1], sys.argv[2]
try:
    lines = open(path).read().splitlines()
except FileNotFoundError:
    lines = []
for n in map(json.loads, lines):
    if n["summary"].startswith(summary):
        print(n["id"], n["replaces"], n["urgency"], n["body"])
EOF
}
notified_count() { notifications "$1" | wc -l; }
# Wait up to 10 s for at least $2 notifications whose summary starts with $1.
notified_at_least() { [ "$(notified_count "$1")" -ge "$2" ]; }
notified_awaits() { await notified_at_least "$1" "$2"; }

# The session manager picks the default source; without it there is none.
start_session_manager() {
    wireplumber >>"$work/wireplumber.log" 2>&1 &
    session_manager_pid=$!
}
stop_session_manager() {
    kill "$session_manager_pid" 2>/dev/null || true
    wait "$session_manager_pid" 2>/dev/null || true
    session_manager_pid=
    await no_default_source || { fail "there still is a default source"; exit 1; }
}
# wpctl exits with status 0 even without one, so read what it prints.
has_default_source() { wpctl get-volume @DEFAULT_AUDIO_SOURCE@ 2>/dev/null | grep '^Volume:' >/dev/null; }
no_default_source() { ! has_default_source; }
default_source_is() { [ "$(pactl get-default-source)" = "$1" ]; }
# Wait until diktat_mic is the default source for both kinds of clients.
await_default_source() {
    await default_source_is diktat_mic || { fail "diktat_mic is not the default source"; exit 1; }
    await has_default_source || { fail "WirePlumber has no default source"; exit 1; }
}
# PipeWire, WirePlumber and pipewire-pulse with the test's devices.
start_sound_server() {
    pipewire >>"$work/pipewire.log" 2>&1 &
    server_pids+=($!)
    # The socket file exists before PipeWire accepts connections, and a
    # WirePlumber started in between gives up with "Failed to connect to PipeWire".
    await wpctl status || { fail "PipeWire did not start"; exit 1; }
    start_session_manager
    pipewire-pulse >>"$work/pipewire-pulse.log" 2>&1 &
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
    await_default_source
}
# All but the session manager, which stop_session_manager stops.
stop_servers() {
    local pid
    for pid in "${server_pids[@]}"; do
        kill "$pid" 2>/dev/null || true
        wait "$pid" 2>/dev/null || true
    done
    server_pids=()
}
# After stop_session_manager. A WirePlumber started again on the running
# PipeWire may link no new stream, which then records nothing.
restart_sound_server() {
    stop_servers
    start_sound_server
}

# Start the daemon and wait until it answers.
start_daemon() {
    printf '$ %s\n' "$bin run --debug &"
    "$bin" run --debug >>"$work/daemon.out" 2>>"$daemon_log" &
    daemon_pid=$!
    local deadline=$((SECONDS + 60))
    until "$bin" status >/dev/null 2>&1; do
        kill -0 "$daemon_pid" 2>/dev/null || { fail "the daemon exited during startup"; exit 1; }
        [ "$SECONDS" -lt "$deadline" ] || { fail "the daemon did not answer within 60 s"; exit 1; }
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

# ---------------------------------------------------------------------------
step "PipeWire session"
# ---------------------------------------------------------------------------
# A bus with no service directories, so that no notification daemon
# installed on the host is started on demand.
cat >"$work/session-bus.conf" <<EOF
<!DOCTYPE busconfig PUBLIC "-//freedesktop//DTD D-Bus Bus Configuration 1.0//EN"
 "http://www.freedesktop.org/standards/dbus/1.0/busconfig.dtd">
<busconfig>
  <type>session</type>
  <listen>unix:path=$XDG_RUNTIME_DIR/bus</listen>
  <auth>EXTERNAL</auth>
  <policy context="default">
    <allow send_destination="*" eavesdrop="true"/>
    <allow eavesdrop="true"/>
    <allow own="*"/>
  </policy>
</busconfig>
EOF
dbus_pid=$(dbus-daemon --config-file="$work/session-bus.conf" --fork --print-pid)
export DBUS_SESSION_BUS_ADDRESS=unix:path=$XDG_RUNTIME_DIR/bus
start_sound_server
run pactl info | grep -E '^(Server Name|Default (Sink|Source))' || true
run wpctl get-volume @DEFAULT_AUDIO_SOURCE@

cat >"$work/typed.sh" <<'EOF'
#!/bin/sh
# diktat's external_script: the text on stdin, the profile name as $1.
printf '%s\t%s\n' "$1" "$(cat)" >>"$DIKTAT_E2E_OUT"
EOF
chmod +x "$work/typed.sh"
cat >"$work/failing.sh" <<'EOF'
#!/bin/sh
# An output script that fails and says why with the text it was given.
echo "cannot handle: $(cat)" >&2
exit 1
EOF
chmod +x "$work/failing.sh"
export DIKTAT_E2E_OUT=$out
cat >"$XDG_CONFIG_HOME/diktat/config.yml" <<EOF
output:
  method: external_script
  script: $work/typed.sh
profiles:
  dictate:
    model: $model
    language: en
  failing:
    model: $model
    language: en
    output:
      method: external_script
      script: $work/failing.sh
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

    step "$how: a virtual default source"
    # pipewire-alsa does not know the volume of a virtual source (a noise filter, say).
    local virtual
    virtual=$(pactl load-module module-null-sink media.class=Audio/Source/Virtual sink_name=diktat_virtual)
    run pactl set-default-source diktat_virtual
    await default_source_is diktat_virtual || fail "the virtual source is not the default source"
    if run timeout 20 "$bin" record "$log/virtual.wav" --secs 1 >"$log/virtual.txt" 2>&1; then
        pass "record recorded from a virtual source"
    else
        fail "record refused a virtual source"
    fi
    cat "$log/virtual.txt"
    run pactl set-default-source diktat_mic
    run pactl unload-module "$virtual"
    await_default_source

    step "$how: no default source"
    stop_session_manager
    # A stream without a source can wait forever, so each run has a time limit.
    if run timeout 20 "$bin" record "$log/missing.wav" --secs 1 >"$log/missing.txt" 2>&1; then
        fail "record recorded without a default source"
    elif grep -F "error: microphone \`$mic\`: $server has no default source, so there is no microphone to record from; look for yours in \`wpctl status\`" "$log/missing.txt" >/dev/null &&
        ! grep -F 'volume' "$log/missing.txt" >/dev/null; then
        pass "record said that there is no default source and what to look at"
    else
        fail "record did not say that there is no default source"
    fi
    cat "$log/missing.txt"
    run timeout 20 "$bin" check >"$log/check-missing.txt" 2>&1 || true
    cat "$log/check-missing.txt"
    if grep -F "warning: microphone \`$mic\`: $server has no default source" "$log/check-missing.txt" >/dev/null; then
        pass "check warned that there is no default source"
    else
        fail "check did not warn that there is no default source"
    fi
    # The commands the message names work in this state.
    if run wpctl status >/dev/null && run pactl list short sources | grep -F diktat_mic >/dev/null; then
        pass "wpctl status and pactl list short sources work without a default source"
    else
        fail "wpctl status or pactl list short sources do not work without a default source"
    fi
    restart_sound_server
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
step "diktat check and the desktop's notification service"
# ---------------------------------------------------------------------------
run "$bin" check >"$work/check-no-service.txt" 2>&1 || true
cat "$work/check-no-service.txt"
if grep -F "warning: desktop notifications cannot be shown: no notification service runs on the session bus" "$work/check-no-service.txt" >/dev/null &&
    grep -F 'import-environment DBUS_SESSION_BUS_ADDRESS' "$work/check-no-service.txt" >/dev/null; then
    pass "check warned that no notification service runs, and how to reach one"
else
    fail "check did not warn that no notification service runs"
fi
start_notification_service
run "$bin" check >"$work/check-service.txt" 2>&1 || true
cat "$work/check-service.txt"
if grep -E '^desktop notifications: errors and warnings, .*, by diktat-e2e-notifications 1\.0$' "$work/check-service.txt" >/dev/null &&
    ! grep -F 'warning: desktop notifications' "$work/check-service.txt" >/dev/null; then
    pass "check named the notification service and the settings"
else
    fail "check did not name the notification service"
fi

# ---------------------------------------------------------------------------
step "daemon, started while the default source is muted"
# ---------------------------------------------------------------------------
run "$bin" models download
run wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 1
start_daemon
if grep -F "microphone \`$mic\`: the default source of PipeWire is muted; unmute it with \`wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0\`" "$daemon_log" >/dev/null; then
    pass "the daemon warned at the start that the source is muted"
else
    fail "the daemon did not warn at the start that the source is muted"
fi
if notified_awaits "Microphone off" 1 &&
    notifications "Microphone off" | grep -F "the default source of PipeWire is muted; unmute it with" >/dev/null; then
    pass "the desktop showed the warning that the source is muted"
else
    fail "the desktop did not show the warning that the source is muted"
fi
muted_reply="error: cannot record: microphone \`$mic\`: the default source of PipeWire is muted; unmute it with \`wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0\` or \`pactl set-source-mute @DEFAULT_SOURCE@ 0\`"
for request in start toggle; do
    if run "$bin" "$request" dictate >"$work/$request-muted.txt" 2>&1; then
        fail "$request succeeded with the source muted"
    elif grep -Fx "$muted_reply" "$work/$request-muted.txt" >/dev/null; then
        pass "$request failed and said why the recording cannot start"
    else
        fail "$request did not say why the recording cannot start"
    fi
    cat "$work/$request-muted.txt"
done
run notifications "Cannot record (dictate)"
if notified_awaits "Cannot record (dictate)" 2 &&
    [ "$(notifications "Cannot record (dictate)" | grep -cF "the default source of PipeWire is muted; unmute it with")" -eq 2 ]; then
    pass "the desktop showed why the recording cannot start"
else
    fail "the desktop did not show why the recording cannot start"
fi
read -r first_id _ < <(notifications "Cannot record (dictate)" | sed -n 1p) || true
read -r _ replaced _ < <(notifications "Cannot record (dictate)" | sed -n 2p) || true
if [ -n "$first_id" ] && [ "$replaced" = "$first_id" ]; then
    pass "the same error again replaced its notification instead of adding one"
else
    fail "the same error again did not replace its notification (${first_id:-none}, ${replaced:-none})"
fi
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
if run "$bin" stop 2>"$work/stop-silence.txt"; then
    fail "stop succeeded after a recording of digital silence"
elif grep -F "error: the microphone \`$mic\` delivered only digital silence: " "$work/stop-silence.txt" >/dev/null; then
    pass "stop failed with what to check after a recording of digital silence"
else
    fail "stop failed without saying why after a recording of digital silence: $(cat "$work/stop-silence.txt")"
fi
if grep -F "[dictate] the microphone \`$mic\` delivered only digital silence" "$daemon_log" >/dev/null &&
    bar_awaits ERR && [ "$(status_field pending_jobs)" = 0 ] && [ "$(typed_lines)" -eq 1 ]; then
    pass "digital silence was reported as a microphone problem, not transcribed"
else
    fail "digital silence was not reported as a microphone problem (bar: $(bar_text))"
fi
if notified_awaits "The microphone records only silence (dictate)" 1 &&
    notifications "The microphone records only silence (dictate)" |
    grep -F "the microphone \`$mic\` delivered only digital silence" >/dev/null; then
    pass "the desktop showed that the microphone delivers only digital silence"
else
    fail "the desktop did not show that the microphone delivers only digital silence"
fi
run pactl set-default-source diktat_mic

step "dictation whose output script fails and quotes the transcript"
run "$bin" start failing
speak
sleep 0.5
run "$bin" stop
wait_idle
if notified_awaits "Text not delivered (failing)" 1 &&
    notifications "Text not delivered (failing)" |
    grep -F "the details are in the log" >/dev/null; then
    pass "the desktop showed that the text was not delivered, and where the details are"
else
    fail "the desktop did not show that the text was not delivered"
fi
if grep -F "cannot handle:" "$daemon_log" >/dev/null; then
    pass "the log keeps the script's message"
else
    fail "the log does not hold the script's message"
fi

step "desktop notifications"
run cat "$notified"
if [ "$(notifications "" | wc -l)" -eq "$(grep -c '"app": "diktat"' "$notified")" ]; then
    pass "every notification comes from diktat"
else
    fail "a notification does not name diktat as its application"
fi
if normalize <"$notified" | grep -F "$(echo "$phrase" | cut -d' ' -f1-3)" >/dev/null; then
    fail "a notification carries dictated text"
else
    pass "no notification carries dictated text"
fi

step "errors while the notification service is gone"
stop_notification_service
run wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 1
before=$SECONDS
for _ in 1 2 3; do
    run "$bin" start dictate 2>&1 || true
done
run wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0
if [ $((SECONDS - before)) -le 5 ] && [ "$(status_field state)" = idle ]; then
    pass "the daemon answered at once without a notification service"
else
    fail "the daemon answered slowly without a notification service ($((SECONDS - before)) s)"
fi
gone=$(grep -cF "desktop notifications cannot be shown" "$daemon_log" || true)
if [ "$gone" -eq 1 ]; then
    pass "the missing notification service was logged once"
else
    fail "the missing notification service was logged $gone times, expected once"
fi
if grep -iE 'jack|cannot connect' "$daemon_log" >/dev/null; then
    fail "the daemon log holds JACK messages"
else
    pass "the daemon log holds no JACK messages"
fi

step "shutdown"
run kill -TERM "$daemon_pid"
wait "$daemon_pid" || fail "the daemon exited with status $?"
daemon_pid=

# ---------------------------------------------------------------------------
step "daemon, started without a default source"
# ---------------------------------------------------------------------------
start_notification_service
stop_session_manager
start_daemon
no_source="microphone \`$mic\`: PipeWire has no default source, so there is no microphone to record from"
if grep -F "$no_source" "$daemon_log" | grep -F "until then dictation cannot record" >/dev/null &&
    notified_awaits "No microphone" 1 && notifications "No microphone" | grep -F "$no_source" >/dev/null; then
    pass "the daemon and the desktop said at the start that there is no default source"
else
    fail "the daemon or the desktop did not say at the start that there is no default source"
fi
refused_before=$(notified_count "Cannot record (dictate)")
if run timeout 20 "$bin" start dictate >"$work/start-missing.txt" 2>&1; then
    fail "start succeeded without a default source"
elif grep -F "error: cannot record: $no_source" "$work/start-missing.txt" >/dev/null &&
    notified_awaits "Cannot record (dictate)" $((refused_before + 1)) &&
    notifications "Cannot record (dictate)" | tail -n 1 | grep -F "$no_source" >/dev/null; then
    pass "start and the desktop said that there is no default source"
else
    fail "start or the desktop did not say that there is no default source"
fi
cat "$work/start-missing.txt"
restart_sound_server
if run "$bin" start dictate && [ "$(status_field state)" = recording ]; then
    pass "the daemon records once there is a default source again, without a restart"
else
    fail "the daemon does not record although there is a default source again"
fi
run "$bin" cancel
run kill -TERM "$daemon_pid"
wait "$daemon_pid" || fail "the daemon exited with status $?"
daemon_pid=
stop_notification_service

# ---------------------------------------------------------------------------
step "a configured microphone that is not plugged in"
# ---------------------------------------------------------------------------
headset=diktat-headset # the description of an ALSA device that does not exist yet
config=$XDG_CONFIG_HOME/diktat/config.yml
cp "$config" "$work/config-base.yml"
{ cat "$work/config-base.yml"; printf 'audio:\n  input_device: %s\n' "$headset"; } >"$config"
fallback_note="no audio input device matches \`$headset\` (audio.input_device, see \`diktat devices\`), so the default microphone \`$mic\` is used until one does"
# Field $1 of the microphone in `diktat status --json`; None before a recording.
microphone_field() {
    "$bin" status --json |
        python3 -c 'import json, sys; print((json.load(sys.stdin)["microphone"] or {}).get(sys.argv[1]))' "$1"
}

run "$bin" check >"$work/check-unplugged.txt" 2>&1 || true
cat "$work/check-unplugged.txt"
if grep -Fx "microphone: $mic (the system default, instead of audio.input_device)" "$work/check-unplugged.txt" >/dev/null &&
    grep -Fx "warning: microphone: $fallback_note" "$work/check-unplugged.txt" >/dev/null; then
    pass "check warned that the configured microphone is not there, naming the default used instead"
else
    fail "check did not warn that the configured microphone is not there"
fi
speak &
player=$!
run "$bin" record "$work/record-unplugged.wav" --secs 3 >"$work/record-unplugged.txt" 2>&1 || fail "record failed"
wait "$player"
cat "$work/record-unplugged.txt"
if grep -Fx "warning: $fallback_note" "$work/record-unplugged.txt" >/dev/null &&
    grep -F 'wrote' "$work/record-unplugged.txt" >/dev/null &&
    ! grep -F 'digital silence' "$work/record-unplugged.txt" >/dev/null; then
    pass "record warned and recorded from the default microphone"
else
    fail "record did not record from the default microphone with a warning"
fi

start_notification_service
start_daemon
if grep -F "$fallback_note" "$daemon_log" >/dev/null; then
    pass "the daemon warned at the start that the configured microphone is not there"
else
    fail "the daemon did not warn at the start that the configured microphone is not there"
fi
if notified_awaits "Microphone not found" 1 &&
    notifications "Microphone not found" | grep -F "$fallback_note" >/dev/null; then
    pass "the desktop showed that the default microphone is used instead"
else
    fail "the desktop did not show that the default microphone is used instead"
fi
typed_before=$(typed_lines)
for round in 1 2; do
    run "$bin" start dictate >"$work/start-unplugged-$round.txt" 2>&1 ||
        fail "start failed with the configured microphone unplugged"
    cat "$work/start-unplugged-$round.txt"
    if grep -Fx "recording (dictate); $fallback_note" "$work/start-unplugged-$round.txt" >/dev/null; then
        pass "start $round said that the default microphone records"
    else
        fail "start $round did not say that the default microphone records"
    fi
    speak
    sleep 0.5
    run "$bin" stop
    wait_idle
done
run cat "$out"
if [ "$(typed_lines)" -eq $((typed_before + 2)) ] &&
    [ "$(tail -n 2 "$out" | normalize | grep -oF "$phrase" | wc -l)" -eq 2 ]; then
    pass "both dictations arrived through the default microphone"
else
    fail "the dictations did not arrive through the default microphone"
fi
run "$bin" status | tee "$work/status-unplugged.txt"
if grep -Fx "microphone: $mic (the default: no audio input device matches \`$headset\`)" "$work/status-unplugged.txt" >/dev/null &&
    [ "$(microphone_field name)" = "$mic" ] && [ "$(microphone_field fallback_for)" = "$headset" ]; then
    pass "status said that the last recording used the default microphone"
else
    fail "status did not say that the last recording used the default microphone"
fi
if [ "$(notified_count "Microphone not found")" -eq 1 ]; then
    pass "the fallback was shown once, not at every recording"
else
    fail "the fallback was shown $(notified_count "Microphone not found") times, expected once"
fi

step "the configured microphone plugged in while the daemon runs"
# The headset records diktat_mic; the default source now records only
# silence, so a transcript shows that the headset recorded it.
cat >"$HOME/.asoundrc" <<ASOUNDRC
pcm.diktat_headset {
    type pulse
    device diktat_mic
    hint { show on description "$headset" }
}
ASOUNDRC
run pactl set-default-source diktat_quiet.monitor
run "$bin" start dictate >"$work/start-plugged.txt" 2>&1 || fail "start failed with the configured microphone plugged in"
cat "$work/start-plugged.txt"
grep -Fx "recording (dictate)" "$work/start-plugged.txt" >/dev/null ||
    fail "start with the configured microphone plugged in did not answer plainly"
speak
sleep 0.5
run "$bin" stop || fail "stop failed with the configured microphone plugged in"
wait_idle
run cat "$out"
if [ "$(typed_lines)" -eq $((typed_before + 3)) ] && tail -n 1 "$out" | normalize | grep -F "$phrase" >/dev/null &&
    [ "$(microphone_field name)" = "$headset" ] && [ "$(microphone_field fallback_for)" = None ] &&
    grep -F "the configured microphone \`$headset\` is there again" "$daemon_log" >/dev/null; then
    pass "the next recording used the configured microphone, without a restart"
else
    fail "the next recording did not use the configured microphone once plugged in"
fi
if [ "$(notified_count "Microphone not found")" -eq 1 ]; then
    pass "plugging the microphone in showed nothing"
else
    fail "plugging the microphone in was shown on the desktop"
fi
rm "$HOME/.asoundrc"
run pactl set-default-source diktat_mic
run kill -TERM "$daemon_pid"
wait "$daemon_pid" || fail "the daemon exited with status $?"
daemon_pid=
stop_notification_service
mv "$work/config-base.yml" "$config"

# ---------------------------------------------------------------------------
step "the sound output muted while recording"
# ---------------------------------------------------------------------------
sink_muted() { wpctl get-volume @DEFAULT_AUDIO_SINK@ | grep -F '[MUTED]' >/dev/null; }
sink_unmuted() { wpctl get-volume @DEFAULT_AUDIO_SINK@ | grep -Ex 'Volume: [0-9.]+' >/dev/null; }
marker=$XDG_RUNTIME_DIR/diktat/muted

# What reaches diktat_out, the default sink, as it is heard: after its mute.
capturing() { pw-cli ls Node | grep -F 'node.name = "diktat-e2e-capture"' >/dev/null; }
start_capture() {
    pw-record --target diktat_out -P '{ stream.capture.sink=true node.name=diktat-e2e-capture }' \
        --channels 1 --rate 48000 --format s16 "$1" >>"$work/pw-record.log" 2>&1 &
    capture_pid=$!
    await capturing || { fail "pw-record did not start"; exit 1; }
}
stop_capture() {
    kill -INT "$capture_pid" 2>/dev/null || true
    wait "$capture_pid" 2>/dev/null || true
    capture_pid=
}
# The sounds in a capture, one "<start ms> <length ms>" line each: 1 ms
# windows louder than -34 dBFS, with gaps under 50 ms closed.
sounds() {
    python3 - "$1" <<'EOF'
import array, sys, wave
with wave.open(sys.argv[1]) as w:
    rate = w.getframerate()
    samples = array.array("h", w.readframes(w.getnframes()))
window = rate // 1000
loud = [
    max(map(abs, samples[i : i + window])) > 650
    for i in range(0, len(samples) - window + 1, window)
]
sounds = []
for ms, on in enumerate(loud):
    if not on:
        continue
    if sounds and ms - (sounds[-1][0] + sounds[-1][1]) < 50:
        sounds[-1][1] = ms + 1 - sounds[-1][0]
    else:
        sounds.append([ms, 1])
for start, length in sounds:
    print(start, length)
EOF
}
# A tone of 0.6 s, played into the sink while it should be muted.
python3 - "$work/probe.wav" <<'EOF'
import array, math, sys, wave
rate = 48000
tone = array.array("h", (int(16000 * math.sin(2 * math.pi * 440 * i / rate)) for i in range(rate * 6 // 10)))
with wave.open(sys.argv[1], "wb") as w:
    w.setnchannels(1)
    w.setsampwidth(2)
    w.setframerate(rate)
    w.writeframes(tone.tobytes())
EOF

# A recording muted until $1 (stop or cancel) ends it, captured into $2; the
# tone played into the sink meanwhile is also played into the microphone, so
# that the recording is not digital silence.
muted_recording() {
    local end=$1 capture=$2
    start_capture "$capture"
    run "$bin" start dictate
    if await sink_muted; then
        pass "$end: the sound output is muted while recording"
    else
        fail "$end: the sound output is not muted while recording"
    fi
    [ -e "$marker" ] || fail "$end: no marker names the muted sound output"
    paplay --device=diktat_out "$work/probe.wav" &
    local tone=$!
    paplay --device=diktat_room "$work/probe.wav"
    wait "$tone"
    run "$bin" "$end" >/dev/null || true
    if await sink_unmuted; then
        pass "$end: the sound output is unmuted after the recording"
    else
        fail "$end: the sound output is still muted after the recording"
    fi
    [ ! -e "$marker" ] || fail "$end: the marker is left after the recording"
    sleep 0.6 # the end tone
    stop_capture
    run sounds "$capture"
}

{ cat "$XDG_CONFIG_HOME/diktat/config.yml"; printf 'audio:\n  mute_output: true\n'; } >"$work/config.yml"
mv "$work/config.yml" "$XDG_CONFIG_HOME/diktat/config.yml"
run "$bin" check >"$work/check-mute.txt" 2>&1 || true
cat "$work/check-mute.txt"
if grep -Fx "mute output while recording: diktat_out with wpctl" "$work/check-mute.txt" >/dev/null; then
    pass "check named the sound output and the tool that mutes it"
else
    fail "check did not name the sound output and the tool that mutes it"
fi
start_daemon
run wpctl get-volume @DEFAULT_AUDIO_SINK@

# The tones: 160 ms for start and stop, 140 ms for cancel. Each sound must
# be one of them in full; the 600 ms tone played while muted must not be heard.
muted_recording stop "$work/mute-stop.wav"
wait_idle
heard=$(sounds "$work/mute-stop.wav" | awk '{ printf "%s ", ($2 >= 120 && $2 <= 250) ? "tone" : $2 }')
if [ "$heard" = "tone tone " ]; then
    pass "stop: the start and stop tones were heard in full, the sound played while recording was not"
else
    fail "stop: expected the start and the stop tone in full, heard: ${heard:-nothing}"
fi
muted_recording cancel "$work/mute-cancel.wav"
heard=$(sounds "$work/mute-cancel.wav" | awk '{ printf "%s ", ($2 >= 100 && $2 <= 250) ? "tone" : $2 }')
if [ "$heard" = "tone tone " ]; then
    pass "cancel: the start and cancel tones were heard in full, the sound played while recording was not"
else
    fail "cancel: expected the start and the cancel tone in full, heard: ${heard:-nothing}"
fi

step "a sound output muted before the recording"
run wpctl set-mute @DEFAULT_AUDIO_SINK@ 1
run "$bin" start dictate
sleep 1 # past the start tone, when the output would be muted
run "$bin" cancel
sleep 1
if sink_muted && [ ! -e "$marker" ] &&
    grep -F "the sound output \`diktat_out\` (wpctl) is muted already; leaving it so" "$daemon_log" >/dev/null; then
    pass "a sound output muted before the recording stays muted"
else
    fail "a sound output muted before the recording did not stay muted"
fi
run wpctl set-mute @DEFAULT_AUDIO_SINK@ 0

step "the daemon stopped while recording"
run "$bin" start dictate
await sink_muted || fail "the sound output is not muted while recording"
run kill -TERM "$daemon_pid"
wait "$daemon_pid" || fail "the daemon exited with status $?"
daemon_pid=
if sink_unmuted && [ ! -e "$marker" ]; then
    pass "SIGTERM while recording unmuted the sound output"
else
    fail "SIGTERM while recording left the sound output muted"
fi

step "the daemon killed while recording"
start_daemon
run "$bin" start dictate
await sink_muted || fail "the sound output is not muted while recording"
run kill -KILL "$daemon_pid"
wait "$daemon_pid" 2>/dev/null || true
daemon_pid=
if sink_muted && [ -e "$marker" ]; then
    pass "a killed daemon leaves the sound output muted, and names it"
else
    fail "a killed daemon did not leave the marker of the muted sound output"
fi
start_daemon
if await sink_unmuted && [ ! -e "$marker" ]; then
    pass "the next start of the daemon unmuted the sound output"
else
    fail "the next start of the daemon did not unmute the sound output"
fi
run kill -TERM "$daemon_pid"
wait "$daemon_pid" || fail "the daemon exited with status $?"
daemon_pid=

# ---------------------------------------------------------------------------
step "the sound server gone"
# ---------------------------------------------------------------------------
stop_session_manager
stop_servers
for plugin in pipewire pulse; do
    printf '%s.!default { type %s }\n' pcm "$plugin" ctl "$plugin" >"$HOME/.asoundrc"
    if run timeout 20 "$bin" record "$work/gone.wav" --secs 1 >"$work/gone-$plugin.txt" 2>&1; then
        fail "$plugin: record recorded without a sound server"
    elif grep -F "error: microphone \`$mic\`: the sound server does not answer" "$work/gone-$plugin.txt" >/dev/null; then
        pass "$plugin: record said that the sound server does not answer"
    else
        fail "$plugin: record did not say that the sound server does not answer"
    fi
    cat "$work/gone-$plugin.txt"
    # The same for that sound server's device set as the microphone.
    case $plugin in
        pipewire) server_device="PipeWire Sound Server" ;;
        pulse) server_device="PulseAudio Sound Server" ;;
    esac
    cp "$config" "$work/config-base.yml"
    sed "s/^audio:\$/audio:\n  input_device: $server_device/" "$work/config-base.yml" >"$config"
    if run timeout 20 "$bin" record "$work/gone.wav" --secs 1 >"$work/gone-$plugin-configured.txt" 2>&1; then
        fail "$plugin: record recorded from the configured device without a sound server"
    elif grep -F "(audio.input_device: $server_device) cannot be opened: the sound server does not answer" \
        "$work/gone-$plugin-configured.txt" >/dev/null; then
        pass "$plugin: record said that the configured device's sound server does not answer"
    else
        fail "$plugin: record did not say that the configured device's sound server does not answer"
    fi
    cat "$work/gone-$plugin-configured.txt"
    mv "$work/config-base.yml" "$config"
done
rm "$HOME/.asoundrc"

step "daemon log"
cat "$daemon_log"

step "result"
if [ "$failures" -ne 0 ]; then
    echo "$failures check(s) failed"
    exit 1
fi
echo "all checks passed"
