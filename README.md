# diktat

Console-only push-to-talk dictation for Linux. Hold a shortcut, speak, release:
the text is pasted into the focused window. Speech recognition runs locally;
the optional LLM clean-up sends the text to the endpoint you configure.

diktat does the core of what [Handy](https://github.com/cjpais/Handy) does,
without a GUI ([Compared with Handy](#compared-with-handy) lists what it leaves
out), and adds **profiles**: every global shortcut can use its own
speech-to-text model, language, LLM post-processing and output method.

```yaml
profiles:
  fast:      {shortcut: ctrl+space,       model: parakeet-tdt-0.6b-v3}
  accurate:  {shortcut: ctrl+shift+space, model: whisper-large-v3-turbo, language: de}
  english:   {shortcut: ctrl+alt+space,   model: whisper-medium, translate: true}
```

- Same engine and models as Handy ([transcribe.cpp](https://github.com/handy-computer/transcribe.cpp)):
  Whisper, Parakeet, Cohere Transcribe, Canary, Moonshine, SenseVoice and the
  rest of Handy's catalog as GGUF files, plus your own `.gguf` / whisper.cpp
  `.bin` files.
  CPU by default; Vulkan, CUDA and ROCm as build features.
- Global shortcuts registered with the X server: hold-to-talk, toggle, or
  hold-or-tap, per profile.
- Silero voice activity detection, start/stop tones, optional LLM clean-up via
  any OpenAI-compatible API, and an optional filter program that rewrites the
  text before it is pasted.
- One YAML file. Runs as a systemd user service or in a terminal, with a debug
  mode that shows what it hears and does.

## Install on Arch Linux

```sh
sudo pacman -S --needed base-devel git rust cmake alsa-lib xdotool
git clone https://github.com/DrMeosch/diktat.git
cd diktat/packaging/arch
makepkg -si
```

`makepkg` builds the package from this checkout, runs the tests and installs
`/usr/bin/diktat`, the systemd user unit and the license texts. Without packaging:
`make && sudo make install` (to `/usr/local`), or `cargo install --locked --path .`.

The first build compiles the native speech engine and takes a few minutes.

### GPU builds

Optional:

| Build | Extra packages | Command |
| --- | --- | --- |
| Vulkan (AMD, Intel, NVIDIA) | `vulkan-headers vulkan-icd-loader shaderc spirv-headers` | `_features=vulkan makepkg -si` |
| CUDA (NVIDIA) | `cuda` to build, `nvidia-utils` to run the package checks (both installed by `makepkg -s`) | `_features=cuda makepkg -si` |
| ROCm (AMD) | `rocm-hip-sdk` | `_features=rocm makepkg -si` |

Vulkan also needs the GPU's Vulkan driver at run time (`vulkan-intel`,
`vulkan-radeon` or `nvidia-utils`). With `models.backend: auto`, the default,
diktat uses the first GPU that works and otherwise the CPU; `vulkan`, `cuda` or
`rocm` use that backend or stop with an error that says what is missing.
Run `diktat devices` to list the devices the engine sees. To check which one a
model actually uses, run `diktat transcribe test.wav` and look for the backend
and device in the model load log.

## Set up

1. **Configuration.**

   ```sh
   mkdir -p ~/.config/diktat
   diktat example-config > ~/.config/diktat/config.yml
   $EDITOR ~/.config/diktat/config.yml
   diktat check
   ```

   `diktat check` validates the file and reports missing models and tools,
   models that cannot use a profile's custom words, the machines profiles send
   transcripts to, an API key other users can read, and the microphone it
   records from, with a warning when that records nothing or when the
   configured one is not plugged in (see [Troubleshooting](#troubleshooting)).
   [`config.example.yml`](config.example.yml) documents every option with its
   default.

2. **Models.** `diktat models list` shows the catalog, `diktat models download`
   fetches everything your profiles use (also done automatically on first start
   unless `models.auto_download: false`). Models from Hugging Face that are not
   in the catalog can be added in the configuration, see
   [Other models](#other-models).

3. **Try it in the foreground.**

   ```sh
   diktat devices            # microphones, speakers, GPUs
   diktat record test.wav    # 5 s microphone test
   diktat transcribe test.wav
   diktat run --debug
   ```

## Run

### In a terminal

```sh
diktat run                       # normal log
diktat run --debug               # debug foreground mode
diktat run --debug --dry-run     # print transcripts instead of typing them
diktat run --debug --save-audio ~/.cache/diktat/audio   # keep every recording as WAV
```

Debug mode adds timestamps, shortcut events, recording length and level, what
VAD kept, model load and transcription times, the recognized text, the LLM
result, and the text before and after the text filter with its run time. `-v` also shows the speech engine's own output. Because debug mode logs
what you dictate, a service started with `--debug` writes it to the journal,
which is kept on disk.

`--save-audio` creates the directory readable by you only (an existing one must
be yours and writable by no one else) and keeps the recordings until you delete
them.

### Changing the configuration

A running diktat reads its configuration again on `SIGUSR1`:

```sh
pkill -USR1 -x diktat            # started with `diktat run`
systemctl --user reload diktat   # started as the service
```

Every setting of the file takes effect, and models that are still configured
stay loaded (a changed `models.backend` or `models.threads` loads them anew).
While a recording goes on the reload waits for its end; recordings already
stopped are transcribed as they were recorded. A file that `diktat check`
refuses changes nothing: the log and a desktop notification say why. A restart
is needed for other `diktat run` options and environment variables, so also for
an `api_key_env` naming a variable diktat did not use when it started.

### As a systemd user service

```sh
systemctl --user enable --now diktat
journalctl --user -u diktat -f
```

The unit is tied to `graphical-session.target`, which desktop environments
start for you. With a bare window manager started by `startx`, put this in
`~/.xinitrc` before the `exec` line instead of enabling the unit:

```sh
systemctl --user import-environment DISPLAY XAUTHORITY DBUS_SESSION_BUS_ADDRESS
systemctl --user restart diktat
```

(`restart`, because a service left from the last session does not know the new
X server.)

`DBUS_SESSION_BUS_ADDRESS` is the session bus your notification daemon (such
as dunst) listens on; with it the service's
[desktop notifications](#desktop-notifications) reach your desktop.

API keys for post-processing (see `api_key_env` in the configuration) go into
`~/.config/diktat/env`, one `OPENAI_API_KEY=...` line each; make the file
private with `chmod 600`. The unit reads it as an `EnvironmentFile`. The unit
also makes the files diktat creates private (`UMask=0077`) and sets a few
hardening options; `NoNewPrivileges` keeps an `external_script` or a
[text filter](#text-filter) from using `sudo`, so remove it from the unit if
your script needs that.

### Stopping and starting again

Only one daemon runs at a time: for a debug session, stop the service first
(`systemctl --user stop diktat`). Ctrl+C or `kill` stops a daemon started with
`diktat run`; one that hangs, e.g. because the sound server does not answer,
ends within 8 seconds too. diktat also ends with the X server it was started
under, with or without shortcuts, so `diktat run &` in `~/.xinitrc` starts a new
one in every session. Started where no X server can be reached, it runs until it
is stopped. After any kind of end, a crash or `kill -9` included, `diktat run`
starts again; while a daemon still holds the control socket, the message names
its process and how to stop it.

## Using it

| Activation | Behaviour |
| --- | --- |
| `hold_or_toggle` (default) | Hold and release; or tap, speak, press again |
| `push_to_talk` | Hold to record, release to stop |
| `toggle` | Press to start, press again to stop |

A rising tone means recording, a falling tone means it stopped and is being
transcribed, a low tone means cancelled or failed; a failure also shows a
[desktop notification](#desktop-notifications) that says why. A recording without speech
types nothing. While one recording is transcribed you can already start the
next; results are delivered in order.

diktat records from the system default microphone (on PipeWire and
PulseAudio the sound server's default source), or from the one
`audio.input_device` names: part of a name that `diktat devices` lists. It
looks that microphone up at every recording start, so one plugged in while
diktat runs is used at the next recording. When the configured microphone is
not plugged in, diktat records from the default one instead: it logs a
warning and shows one [desktop notification](#desktop-notifications), `diktat
start` and `diktat status` say so, and `diktat check` warns about it. A
configured microphone that is there but cannot be opened (another program
holds it, or permission is denied) is an error, not a reason to record from
another one.

With `audio.mute_output: true` the sound output is muted while you record, so
that music or a video does not end up in the dictation: the start tone plays,
then the default output is muted, and it is unmuted before the stop or cancel
tone. diktat mutes it with the first of `wpctl` (PipeWire), `pactl`
(PulseAudio, or PipeWire with pipewire-pulse) and `amixer` (the ALSA `Master`
control) that works; `diktat check` says which. An output you muted yourself
stays muted, and one you unmute during a recording is left as it is. Without a
tool that works, dictation goes on unmuted and a warning says why. Stopping
the daemon while it records unmutes the output; should the daemon be killed,
its next start does.

Shortcuts are written as `ctrl+shift+space`, `super+alt+d`, `f13`, `pause`,
`right_ctrl`, `ctrl+super`, `mouse4`. diktat registers them with the X server,
so the focused application does not see them; a modifier used alone, such as
`right_ctrl`, then no longer works as a modifier in applications. A shortcut
that another program (often the window manager) registered first is reported in
the log, in a desktop notification and by `diktat status`. `hotkeys.cancel` sets a shortcut that discards
the current recording and pending transcriptions.

Shortcuts may share keys. With `right_ctrl` for one profile and
`right_ctrl+right_alt` for another, pressing right alt while right ctrl
records hands the recording to the second profile; right alt pressed first
works the same.

The running daemon can be driven from scripts, window-manager bindings or a
foot pedal:

```sh
diktat toggle [profile]    # start, or stop and transcribe
diktat start [profile]
diktat stop
diktat cancel
diktat status [--json]
diktat last [--print | --copy]  # deliver the last transcript again
diktat history [--json]    # list the transcripts kept, newest first
diktat last 2              # deliver the one before the last again
pkill -USR2 -x diktat      # toggle the default profile, like Handy
```

When the recording cannot start (the microphone is muted, missing or busy),
`diktat start` and `diktat toggle` print why and exit with status 1. So do
`diktat stop` and `diktat toggle` when the recording they stop holds only
digital silence: nothing is transcribed, and they say what to check.

### Status bar

The daemon writes the icon of its state to `$XDG_RUNTIME_DIR/diktat/status`
(`~/.local/state/diktat/status` when that variable is not set): 🎤 while
recording, ⏳ while a stopped recording waits, is transcribed, post-processed,
filtered or typed, ⚠ for 3 s after an error, and nothing when idle. A recording that
goes on wins over the transcriptions still pending. After each change diktat
sends `SIGRTMIN+19` to your processes named `dwmblocks`, so the bar shows it
at once. In dwmblocks' `blocks.h`:

```c
{"", "cat \"$XDG_RUNTIME_DIR\"/diktat/status 2>/dev/null", 0, 19},
```

The signal is what `pkill -RTMIN+19 -x dwmblocks` sends. Other bars work the
same way: for i3blocks give the block `signal=19` and set
`status.signal_process: i3blocks`; a bar that refreshes only on a timer, such
as a polybar script module with an `interval`, reads the file and needs no
signal (`status.signal: null`). The icons, the file, the signal and the
process are set in the `status` section of the configuration, and
`diktat check` shows them. A normal stop removes the file; after a crash
(`SIGKILL`, a native crash, a hang) the last icon stays until diktat starts
again.

### Desktop notifications

What goes wrong while you dictate is also shown as a desktop notification,
with the cause and the fix the log gives: a microphone that is muted, at zero
volume, missing or records only silence, a model that is missing or fails to
load or download, a transcription or delivery that failed, and a shortcut
that another program registered first. Warnings say what diktat did instead:
post-processing that failed (the raw transcript was typed), a text filter
that failed (the text was typed unfiltered) and a configured microphone that
is not plugged in (the default one recorded; shown once until it is back).
Notifications never contain the dictated text; a failed delivery,
post-processing or filter says that the details are in the log. The same
message again replaces the one on screen instead of adding another.

diktat sends them to the desktop's notification service on the session bus
(`org.freedesktop.Notifications`), which desktop environments run and which
dunst, mako or xfce4-notifyd provide for a bare window manager. Without one,
diktat logs that once and goes on. `diktat check` says whether a notification
service answers. The `notifications` section of the configuration turns them
off (`enabled: false`), limits them to errors (`level: error`) and sets their
urgency and how long they stay.

### Output

`output.method` (globally or per profile): `ctrl_v`, `ctrl_shift_v` (terminals),
`shift_insert`, `direct` (typed with `xdotool type`), `clipboard`,
`external_script` (the text goes to the program in `output.script` on stdin,
with the profile name as its argument, instead of being pasted; it is killed
after `output.script_timeout_ms`, default 30000, `null` for no limit), `stdout`,
`none`. Paste methods restore the previous
clipboard text unless `clipboard: keep`. `auto_submit: enter` presses Enter
afterwards.

Paste methods pass the text through the clipboard, so clipboard history tools
(Klipper, CopyQ, GPaste, ...) can see every dictation. With `clipboard:
restore` it is marked like a password, which tools that honour the mark do not
keep, and it does not stay on the clipboard: without a previous text to
restore the clipboard is emptied. A password that a password manager put on
the clipboard is not restored as ordinary text; the clipboard is emptied after
the paste instead. Use `direct` for sensitive text.

`diktat last` delivers the last transcript again, for example into the right
window after a dictation went to the wrong one: bound to a key in the window
manager, it pastes into the window focused now. It uses the output of the
profile the transcript came from when that profile sets its own `output`, and
the global `output` section otherwise (also when the profile is gone from the
configuration), with the same paste keys, clipboard handling and `auto_submit`
as a dictation. With `stdout` the text is printed by `diktat last` itself;
`--print` prints it and `--copy` copies it to the clipboard instead. A daemon
started with `--dry-run` prints it too.

A small history keeps the transcripts before the last one, for a dictation
that got lost a few dictations ago. `diktat history` lists them newest first,
numbered, with the time, the profile and the start of the text (`--json`
gives the whole texts, with the time in UTC). `diktat last N` delivers
transcript N of that list again, as `diktat last` delivers the last one (which
is number 1), with `--print` and `--copy` as well. `diktat history clear`
forgets them all, the last one too. By default the 20 transcripts before the
last one are kept for up to 24 hours; `output.history` changes both
(`keep: 0` keeps only the last one, `max_age_hours: null` drops the age
limit). The last transcript stays until the next one replaces it, however old
it is. `diktat check` shows what is kept and where.

The transcripts are the text as it was delivered, after clean-up,
post-processing and the [text filter](#text-filter), which `diktat last` does
not run again. A dictation whose paste failed is kept too, so `diktat last`
can deliver it again. A recording without speech, a cancelled dictation, a
failed transcription and `diktat transcribe` are not, and the audio never is.
They are kept in `$XDG_RUNTIME_DIR/diktat/history`, readable only by you and
held in memory: they survive a restart of the daemon, not a logout or reboot.
Without `XDG_RUNTIME_DIR` they are kept in the daemon's memory only, never on
disk. `output.keep_last: false` keeps nothing, and removes what was kept
before.

X11 is the supported display server. Shortcuts and `xdotool` need an X11
session (under XWayland, shortcuts only fire while an X11 window has focus).
On Wayland, bind `diktat toggle <profile>` to a key in the compositor, and use
`clipboard` or point `external_script` at a script that calls `wtype` or
`ydotool`.

### Long dictations

Parakeet models take audio of any length in one run, but the memory a run
needs grows with its length. diktat therefore transcribes speech longer
than about 25 s in chunks of about 20 s, cut at the pauses where voice
activity detection removed silence, or inside speech after 30 s without a
pause. Each chunk is decoded with 2 s of the speech before and after it, and a
word is kept only by the chunk in whose own part its middle lies, so words at
a cut are neither lost nor repeated. Words are joined as the model spaced
them. If a chunk comes back without word timestamps, it is decoded again
without context, and so is every later chunk of that dictation: plain cuts at
the pauses. Unless that run was cut short, later dictations are cut the same
way while the model stays loaded. If a chunk decoded with context comes back
empty, or its words leave a long stretch of its speech without a word (some
models, such as Parakeet v3, now and then skip speech in one context window),
that chunk alone is decoded again without context; the chunks after it keep
theirs.

The same check guards a recording that is transcribed in one run without
voice activity detection (`vad.enabled: false` or `diktat transcribe
--no-vad`): if it comes back empty while VAD finds speech in it, or its
words leave a long stretch of that speech without a word, the speech alone
is decoded again, as with VAD. That text is used only if it has more words
than the first run (an empty first run has none), because the first run may
have heard speech that VAD missed. Words are counted by whitespace, and in
scripts written without spaces (such as Chinese or Japanese) by character.
Without word timestamps only an empty run is decoded again.

Chunks are decoded while you speak. Once a chunk is settled, ended by a pause
(or by 30 s without one) and followed by the 2 s of speech its context needs,
diktat decodes it in the background. At the stop only the last chunk or two
are left, so the text of a long dictation arrives seconds after you stop
instead of minutes. Live here means decoded while you speak, not a preview:
nothing is shown or typed before the stop, and the text is the same as when
the whole recording is transcribed after the stop. The model is loaded when
the recording starts. A recording that has stopped is transcribed before any
chunk of a later recording. If decoding while recording fails, or another
profile with a different model, language, translation or custom words takes
the recording over, the recording is transcribed whole after the stop, as
with `live: false`. Live decoding needs `vad.enabled`.

```yaml
models:
  chunking: {enabled: true, target_secs: 20, max_secs: 30, live: true}
```

Whisper splits long audio itself; models with a length limit are cut to fit
it, whatever `models.chunking` says. Neither is decoded while you speak.

### Custom words

Names and terms a model tends to get wrong can be listed in `custom_words`, per
profile or for all of them in `text.custom_words`:

```yaml
profiles:
  fast: {shortcut: ctrl+space, model: parakeet-tdt-0.6b-v3, custom_words: [MikroTik, Hohenheim]}
```

Models that take a vocabulary get them as one: Whisper, Parakeet (except its
CTC models), Qwen3-ASR and some others. Other models cannot use them: the
first time such a profile is used, the log names the profile and the model
that ignores its custom words, and `diktat check` reports it for models that
are downloaded.

### LLM post-processing

```yaml
llm:
  providers:
    local: {base_url: http://localhost:11434/v1, model: llama3.2}
profiles:
  polished:
    shortcut: super+alt+space
    model: parakeet-tdt-0.6b-v3
    post_process: {provider: local}
```

Works with any OpenAI-compatible `/chat/completions` endpoint. If the request
fails or times out, or the reply is far longer than the transcript, the raw
transcript is used. The reply is typed as one line without control characters;
`post_process: {multi_line: true}` keeps its line breaks.
Providers on this machine are never reached through a proxy. Other hosts use
the proxy from the environment (`http_proxy`, `https_proxy`, ...); it sees the
API key and transcripts sent to a remote `http://` provider.

A provider with an API key is used only over `https://` or on this machine.
For plain `http://` to another machine, which sends the key and the
transcripts unencrypted, set `allow_plain_http: true` on the provider. A
provider without a key is used over plain `http://` too, but the log and
`diktat check` warn about it unless `allow_plain_http` is set.

### Text filter

A filter is a program that rewrites the text before the output method
delivers it, with the profile's paste keys, clipboard handling and
`auto_submit`: it gets the text on stdin and prints the text to deliver on
stdout. Set it in `output`, globally or per profile:

```yaml
output:
  filter: {command: [sed, -E, 's/\b(teh|hte)\b/the/g']}
profiles:
  notes:
    shortcut: ctrl+alt+n
    model: parakeet-tdt-0.6b-v3
    output: {filter: {command: [~/.config/diktat/notes-filter], timeout_ms: 5000}}
  chat:
    shortcut: ctrl+alt+c
    model: parakeet-tdt-0.6b-v3
    output: {filter: null}   # no filter for this profile
```

```sh
#!/bin/sh
# ~/.config/diktat/notes-filter: every note starts with a dash, and
# abbreviations are spelled out.
printf -- '- '
sed -e 's/\bASAP\b/as soon as possible/g' -e 's/\bFYI\b/for your information/g'
```

The filter runs after clean-up and LLM post-processing, as the last step
before the output, in the order the dictations were made. `command` is the
program and its arguments, run without a shell; the program is a path
(absolute or `~/...`) or a name looked up on `PATH`. The text arrives with a
trailing line break, and stdin is closed after it. The program runs
with diktat's environment, without the variables `api_key_env` names, plus
`DIKTAT_PROFILE`, the profile's name; what it
writes to stderr goes to diktat's log. Its output is typed as one line without
control characters, like an LLM reply; `post_process: {multi_line: true}`
keeps its line breaks.

If the program cannot be run, exits with an error, takes longer than
`timeout_ms` (default 3000), prints nothing, prints text that is not UTF-8,
or prints far more than it got, the text is delivered unfiltered and the log
says why, without the text. A filter that takes too long is killed together
with the processes it started. A profile's `output.filter` replaces the
global one as a whole.

`diktat check` lists each profile's filter and warns when it cannot be run.
`diktat transcribe FILE -p PROFILE` and `diktat run --dry-run` run the
filter too, so it can be tried out on a recording; `diktat transcribe
--no-filter` leaves it out. Under the systemd unit the filter runs like an
`external_script`: `NoNewPrivileges` keeps it from gaining privileges (no
`sudo`), the files it creates are private to you (`UMask=0077`), and a
program name is looked up on the service's `PATH`, which may differ from
your shell's; give the full path when in doubt.

### Other models

whisper.cpp `.bin` and GGUF models on Hugging Face that are not in the catalog,
such as the German fine-tune of Whisper large-v3 turbo, can be defined under
`models.custom`. Profiles then name them like catalog models, and
`diktat models download`, `list`, `remove`, `diktat check` and the automatic
download treat them the same way:

```yaml
models:
  custom:
    whisper-large-v3-turbo-german:
      repository: cstr/whisper-large-v3-turbo-german-ggml
      revision: d9431a78952938533dc46e75395a9b0b7237fa69
      quant: Q5_0
      files:
        F16:
          filename: ggml-model.bin
          size: 1624555275
          sha256: 6eb2e025198a6cbac7bdb1e86e278f5de002e583aae7bdfcf5183ef8da16decd
        Q5_0:
          filename: ggml-model-q5_0.bin
          size: 574041195
          sha256: 15e92e3db0993c52fffa781513eec9253475331c1be808f8fb409285c9d9d030
profiles:
  german: {shortcut: ctrl+alt+g, model: whisper-large-v3-turbo-german, language: de}
```

`repository` (`owner/name`) and `revision` (branch, tag or commit) say where the
files are downloaded from. `files` maps each quantization to a file in the
repository's top directory; `quant` picks the one a profile gets without
`:QUANT` (`whisper-large-v3-turbo-german:F16` names the other). `size` and
`sha256` are optional; when given, the download is checked against them. Give
the `sha256`: without it `diktat check` warns, the log names the checksum of
the file downloaded, and a download over plain `http://` is refused. The
Hugging Face page of a file shows both. The files are stored in a directory
named after the id inside the models directory. An id that is already in the
catalog is rejected.

## Commands

| Command | Purpose |
| --- | --- |
| `diktat run [--debug] [--dry-run] [--save-audio DIR]` | The daemon |
| `diktat toggle / start / stop / cancel / status` | Control a running daemon |
| `diktat last [N] [--print \| --copy]` | Deliver the last transcript, or transcript N of the history, again |
| `diktat history [--json] / clear` | List the transcripts kept, or forget them |
| `diktat check` | Validate configuration and environment |
| `diktat models list [--all] / download [ID...] / remove ID / path` | Model management |
| `diktat devices` | Audio and compute devices |
| `diktat transcribe FILE [-p PROFILE] [--no-filter]` | Run a WAV file through a profile |
| `diktat record FILE [--secs N]` | Microphone test |
| `diktat example-config` | Print the annotated example configuration |

Global options: `-c FILE` (default `~/.config/diktat/config.yml`) and
`--socket PATH` (default `$XDG_RUNTIME_DIR/diktat.sock`, or
`~/.local/state/diktat/diktat.sock` when that variable is not set). Only the
user running the daemon can use its socket.

## Troubleshooting

| Symptom | Check |
| --- | --- |
| Shortcut does nothing | `diktat status` says whether the shortcuts are registered; `diktat run --debug` logs `shortcut down`. If another program registered the shortcut first, pick another one. |
| "another diktat daemon is already running" or "... holds the control socket" | The message names the process: stop it with `kill PID`, or `systemctl --user stop diktat` if it is the service (which starts again after `kill -9`). One that does not answer hangs or was suspended with Ctrl+Z; `kill -9 PID` ends it. |
| "DISPLAY is not set" under systemd | `systemctl --user import-environment DISPLAY XAUTHORITY`, then restart the service |
| No desktop notifications | `diktat check` says whether a notification service answers. A bare window manager needs one, such as dunst. Under systemd started from `~/.xinitrc`, `systemctl --user import-environment DBUS_SESSION_BUS_ADDRESS`, then restart the service. `notifications.enabled: false` turns them off. |
| Nothing is typed | `xdotool` installed? Try `--dry-run` to see whether text was recognized |
| "the default source ... is muted" or "... is 0" | The sound server's default source is muted or at zero volume, which can happen without you noticing (a microphone mute key, a saved mixer state, a new audio route). `wpctl get-volume @DEFAULT_AUDIO_SOURCE@` or `pactl get-source-mute @DEFAULT_SOURCE@` shows it; `wpctl set-mute @DEFAULT_AUDIO_SOURCE@ 0` or `pactl set-source-mute @DEFAULT_SOURCE@ 0` unmutes it. diktat checks this at every recording start and never changes it itself. |
| "... has no default source" or "the sound server does not answer" | Without a default source the sound server runs, but has no microphone to record from: none is connected, or its session manager, which picks the default, is gone or lost its connection to the desktop session. `wpctl status` or `pactl list short sources` lists the microphones, `pgrep -a wireplumber` shows whether PipeWire's session manager runs. In both cases restart the sound server: `systemctl --user restart pipewire pipewire-pulse wireplumber`, or stop and start these programs if you start them yourself, e.g. in `~/.xinitrc`. If `systemctl --user` cannot connect to the bus, your user's systemd is gone; log out and in again first. |
| "the microphone ... delivered only digital silence" | The microphone recorded exact zeros: muted (see above, or a mute switch elsewhere) or not the one you speak into. On PipeWire or PulseAudio change the default source with `wpctl status` then `wpctl set-default <id>`, or `pactl set-default-source <name>`. `diktat devices` lists the ALSA microphones; pick one with `audio.input_device`. `diktat check` makes a short test recording. |
| The sound output is not muted while recording, or stays muted | With `audio.mute_output: true`, `diktat check` names the tool and output it mutes, or says why none can: install `wpctl` (WirePlumber) or `pactl`. A daemon killed while recording leaves the output muted until its next start (the systemd unit restarts it); `wpctl set-mute @DEFAULT_AUDIO_SINK@ 0` or `pactl set-sink-mute @DEFAULT_SINK@ 0` unmutes it at once. |
| "no audio input device matches ..." | The microphone `audio.input_device` names is not plugged in, or the name matches none of the microphones `diktat devices` lists (any part of a name works, ignoring case). diktat records from the default microphone meanwhile and uses the configured one again at the first recording after it is back. `diktat check` says which one it would use now. |
| "the microphone ... cannot be opened" | If it goes on with "the sound server does not answer", see that row above. Otherwise the configured microphone is there, but busy or not allowed: on PipeWire or PulseAudio the sound server holds the sound card, so pick its source as the default (`wpctl set-default <id>`, `pactl set-default-source <name>`) and leave `audio.input_device` unset; otherwise check that no other program records from it and that your user may use it (the `audio` group). |
| "no speech detected" | The microphone records sound, but voice activity detection found no speech in it: `diktat record t.wav` and listen; pick `audio.input_device`; lower `vad.threshold` |
| Old clipboard content is pasted | Raise `output.paste_delay_after_ms` |
| Text appears twice or keys stick | Set `output.clear_modifiers: false`, or use `output.method: direct` |
| First dictation after a pause is slow | The model was unloaded: raise `models.unload_after_secs` (0 = never), `models.max_loaded`, or add the profile to `models.preload` |

## Compared with Handy

Kept: the engine and model catalog, model download with checksum, custom model
files, Silero VAD, the three activation modes and hold threshold, cancel
shortcut, audio feedback, language selection and translate-to-English, custom
words, filler-word removal (per language, also of held sounds such as
"Ummm") and collapse of repeated words, long-recording chunking, model unload
timeout, paste methods, clipboard handling, auto-submit, trailing space,
external script, a hook that rewrites the text before it is pasted (the
[text filter](#text-filter)), LLM post-processing, a transcript history to
paste or copy a transcript from again, muting the sound output while recording, falling back
to the default microphone when the configured one is not plugged in, SIGUSR2
and command-line control, transcribing a WAV file and listing devices from the
command line.

Added: profiles (a model, language, post-processing prompt and output method
per shortcut), several models kept loaded at once, queued transcriptions, long
dictations decoded while you speak, YAML configuration, systemd unit, `check`
and `record`, and the state as an icon for status bars such as dwmblocks.

Not included:

- GUI, tray, overlay and updater.
- A history kept on disk across reboots, with the recordings: starring
  transcripts and transcribing a saved recording again (diktat keeps the
  history in memory and never keeps the audio).
- A live preview of the text while you speak, and streaming models (diktat
  decodes long dictations in chunks while you speak, but types the text after
  the stop).
- Handy's separate language-detection model (the models' own detection is
  used), restricting detection to the languages you speak, and detecting the
  language from the text to pick the filler words.
- Chinese script conversion (Simplified or Traditional).
- Fuzzy correction of custom words for models that take no vocabulary (diktat
  passes them as vocabulary or prompt; a model that takes neither ignores
  them, with a warning).
- Dropping a transcript that only reads back the custom words or holds only
  punctuation.
- Keeping the microphone open between recordings (diktat opens it at every
  start; `vad.padding_ms` keeps audio before the speech, like Handy's VAD
  pre-roll).
- Recording one input channel (diktat averages them).
- Running the engine in a separate process, so a native crash costs one
  dictation and a GPU error falls back to the CPU (diktat runs it in-process;
  a crash stops the daemon until the systemd unit restarts it).
- Choosing the GPU device (`models.backend` picks only the backend).
- Transcribing files in formats other than WAV.
- The Anthropic Messages API and structured (JSON schema) output for LLM
  post-processing.
- Typing with `wtype`, `dotool` or `ydotool`, with a fallback to the next tool
  when one fails (on Wayland, `external_script` can call them).
- The experimental Earshot VAD, and a log level setting (diktat logs at info,
  or at debug with `--debug`).

diktat receives only its own shortcuts from the X server (and, while one is
held, the keys pressed with it). Keys are matched in memory and never logged
or stored; only shortcut matches appear in the debug log.

## Development

```sh
cargo test                     # unit and integration tests
make lint                      # rustfmt + clippy
DIKTAT_TEST_MODEL=/path/to/model.gguf cargo test --test engine   # with real speech-to-text
scripts/e2e.sh                 # the release binary end to end, see below
scripts/pipewire-e2e.sh        # the microphone path of the release binary on PipeWire
scripts/vulkan-e2e.sh          # a `--features vulkan` release binary: Vulkan against CPU
```

`tests/x11.rs` presses the shortcuts on a private Xvfb server; it is skipped
when `Xvfb` is not installed, unless `DIKTAT_TEST_X11=required` (as in CI). The
other tests need no microphone, keyboard, X server or network. Voice activity
detection is tested against a real recording with the bundled Silero model;
the speech-to-text tests run when `DIKTAT_TEST_MODEL` points to a model file.

`scripts/e2e.sh` runs a built binary the way a user does, on a machine without
a sound card: it downloads two small models, plays the test recording into a
PulseAudio null sink that serves as the microphone, drives the daemon through
the control socket and `SIGUSR2`, reloads it with `SIGUSR1`, and checks the
text an external script receives, the warnings for a muted or silent
microphone, that the speaker is muted with `pactl` while recording, and that a
daemon without a notification service says so once and goes on. It needs
`pulseaudio`, `pactl`, `paplay`, `python3`, the ALSA PulseAudio plugin and
network access; everything it writes stays in a temporary directory.

[`scripts/pipewire-e2e.sh`](scripts/pipewire-e2e.sh) does the same for the
microphone on PipeWire, in a private PipeWire session: through the ALSA
default device of pipewire-alsa and of the ALSA PulseAudio plugin it records
the test recording, refuses a muted source, one at volume 0 and a sound
server without a default source, records from a virtual source, warns about a
source that delivers digital silence, and dictates through the daemon. With
`audio.input_device` naming a microphone that is not plugged in it checks
that `check`, `record`, `start` and `status` say so, that the dictation
still arrives through the default microphone with one notification, and
that the microphone is used once an ALSA device of that name appears. A
small notification service on the private session bus checks that these
errors reach the desktop, replace each other when they repeat and never
carry the dictated text. With `audio.mute_output` it checks that the default
sink is muted while recording and restored after a stop, a cancel, a SIGTERM
and the next start after a kill, and, captured with `pw-record`, that the
tones are heard in full while a sound played during the recording is not. It
needs `pipewire`, `wireplumber`, `pipewire-pulse`, `pipewire-alsa`,
`pw-record`, `pactl`, `paplay`, `dbus-daemon`, the ALSA
PulseAudio and JACK plugins, `libjack`, PyGObject (`python3-gi`) and network
access.

[`scripts/vulkan-e2e.sh`](scripts/vulkan-e2e.sh) downloads the models and
compares Vulkan transcription with a CPU reference. To run it without a GPU,
install Mesa's lavapipe (`mesa-vulkan-drivers` on Ubuntu, `vulkan-swrast` on
Arch) and run `GGML_VK_VISIBLE_DEVICES=0 scripts/vulkan-e2e.sh`. See the
script for the driver fallback checks and known lavapipe precision limits.

Pull requests and pushes to main are checked by
[`.github/workflows/ci.yml`](.github/workflows/ci.yml) on GitHub Actions: rustfmt,
Clippy and tests for CPU and Vulkan, Vulkan inference on lavapipe,
`scripts/e2e.sh`, `scripts/pipewire-e2e.sh` and the speech-to-text tests with
real models, and
`cargo audit`. The CUDA job runs Clippy, builds all targets and checks that
the binary links to the CUDA runtime and cuBLAS without executing it. CI has
no physical GPU and does not cover ROCm.

| Module | Role |
| --- | --- |
| `config` | YAML schema, defaults, validation |
| `hotkey`, `xgrab` | Shortcut parsing and matching, X11 registration |
| `coordinator` | Activation state machine |
| `audio`, `speech` | Capture, tones, resampling, VAD segment handling |
| `engine`, `catalog` | transcribe.cpp, model cache, catalog and downloads |
| `text`, `llm`, `filter`, `output` | Clean-up, post-processing, text filter, delivery |
| `pipeline`, `daemon`, `control` | Job flow, main loop, control socket |
| `status` | State file and signal for status bars |
| `notify` | Desktop notifications of errors and warnings |
| `mute` | Muting the sound output while recording |

## Contributing

Issues and pull requests are welcome at
https://github.com/DrMeosch/diktat. Please report security problems
privately, as described in [SECURITY.md](SECURITY.md).

## License

MIT. Third-party components and model licenses: [THIRD-PARTY.md](THIRD-PARTY.md),
full texts in [`LICENSES/`](LICENSES).
