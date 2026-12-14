# Third-party material

diktat is an independent project. It is not affiliated with Handy, but it
builds on the same open components. The full license texts, with their
copyright lines, are in [`LICENSES/`](LICENSES):

| What | Where | License | Text |
| --- | --- | --- | --- |
| Speech engine `transcribe.cpp` (crates `transcribe-cpp`, `transcribe-cpp-sys`, `transcribe-cpp-types`), compiled into the diktat binary | https://github.com/handy-computer/transcribe.cpp | MIT, Copyright (c) 2026 The transcribe.cpp authors | [`LICENSES/transcribe.cpp.txt`](LICENSES/transcribe.cpp.txt) |
| ggml, the tensor library of the speech engine (vendored in `transcribe-cpp-sys`) | https://github.com/ggml-org/ggml | MIT, Copyright (c) 2023-2026 The ggml authors | [`LICENSES/ggml.txt`](LICENSES/ggml.txt) |
| miniz, the compression code of the speech engine (vendored in `transcribe-cpp-sys`) | https://github.com/richgel999/miniz | MIT, Copyright 2013-2014 RAD Game Tools and Valve Software, Copyright 2010-2014 Rich Geldreich and Tenacious Software LLC | [`LICENSES/miniz.txt`](LICENSES/miniz.txt) |
| Silero VAD segmentation of the speech engine (translated from `silero_vad/utils_vad.py`) | https://github.com/snakers4/silero-vad | MIT, Copyright (c) 2020-present Silero Team | [`LICENSES/silero-vad.txt`](LICENSES/silero-vad.txt) |
| Silero VAD weights `assets/silero-vad-v6.2-F32.gguf`, embedded in the diktat binary: the GGUF conversion published as `handy-computer/silero-vad-v6.2-gguf` on Hugging Face | https://github.com/snakers4/silero-vad, https://huggingface.co/handy-computer/silero-vad-v6.2-gguf | MIT, Copyright (c) 2020-present Silero Team; conversion notice | [`LICENSES/silero-vad.txt`](LICENSES/silero-vad.txt), [`LICENSES/silero-vad-gguf-NOTICE.txt`](LICENSES/silero-vad-gguf-NOTICE.txt) |
| Model catalog `assets/catalog.json`, a reduced copy of Handy's `src-tauri/src/catalog/catalog.json`, embedded in the diktat binary | https://github.com/cjpais/Handy | MIT, Copyright (c) 2025 CJ Pais | [`LICENSES/Handy.txt`](LICENSES/Handy.txt) |
| Test recording `tests/fixtures/jfk.wav` (John F. Kennedy, inaugural address, 1961; the sample shipped with whisper.cpp) | https://github.com/ggml-org/whisper.cpp | Public domain | - |
| Test recording `tests/fixtures/douglass-60s.wav` (LibriVox, Narrative of the Life of Frederick Douglass, chapter 4: 60 s from 0:20, as 16 kHz mono) and its text `tests/fixtures/douglass-60s.txt` | https://commons.wikimedia.org/wiki/File:Narrativeofthelife_04_douglass_64kb.ogg | Public domain (CC0) | - |

The speech-to-text models themselves are not part of this repository. They
are downloaded from Hugging Face on request and carry their own licenses
(shown per model in the upstream catalog: Apache-2.0, MIT, CC-BY-4.0 and
others, some non-commercial). Check the license of a model before using it
commercially.

Rust dependencies are listed in `Cargo.lock`; `cargo tree` shows them. Each
crate's license is in its own source package.
