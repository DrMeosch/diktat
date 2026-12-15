//! The real speech engine. Voice activity detection runs everywhere because
//! the Silero model ships inside the binary. Speech-to-text needs a model
//! file: set DIKTAT_TEST_MODEL=/path/to/model.gguf to include those tests.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use diktat::audio::{self, MODEL_RATE};
use diktat::catalog::ensure_vad_model;
use diktat::config::{
    Activation, BackendChoice, ChunkingConfig, OutputConfig, PostProcessSpec, Profile, VadConfig,
};
use diktat::engine::{self, CustomWordsUse, Engine, EngineOptions};
use diktat::live::{self, LiveEnd, LiveRecording};
use diktat::pipeline::{
    CancelFlag, Job, Outcome, Pipeline, PipelineSettings, PostProcessor, SpeechDetector, TextSink,
    TranscribeRequest, Transcriber,
};
use diktat::speech::{self, Pause};

fn engine_options_with(dir: &Path, vad: VadConfig) -> EngineOptions {
    EngineOptions {
        backend: BackendChoice::Cpu,
        threads: 2,
        max_loaded: 1,
        vad_model: ensure_vad_model(dir).unwrap(),
        vad,
        chunking: ChunkingConfig::default(),
    }
}

fn engine_options(dir: &Path) -> EngineOptions {
    engine_options_with(dir, VadConfig::default())
}

fn engine(dir: &Path) -> Engine {
    Engine::new(engine_options(dir))
}

fn jfk() -> Vec<f32> {
    audio::read_wav_16k(Path::new("tests/fixtures/jfk.wav")).unwrap()
}

fn secs(samples: usize) -> f32 {
    samples as f32 / MODEL_RATE as f32
}

#[test]
fn vad_finds_speech_in_a_real_recording() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = engine(dir.path());
    let samples = jfk();
    let segments = engine.speech_segments(&samples).unwrap();
    assert!(!segments.is_empty());
    let speech: usize = segments.iter().map(|s| s.len()).sum();
    // The 11 s clip is mostly speech with a few pauses.
    assert!(
        secs(speech) > 6.0 && speech <= samples.len(),
        "{}s",
        secs(speech)
    );
    for pair in segments.windows(2) {
        assert!(
            pair[0].end <= pair[1].start,
            "segments must be ordered: {segments:?}"
        );
    }
    assert!(segments.last().unwrap().end <= samples.len());
}

#[test]
fn vad_rejects_silence_and_noise_free_tones() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = engine(dir.path());
    let silence = vec![0.0f32; MODEL_RATE as usize * 3];
    assert!(engine.speech_segments(&silence).unwrap().is_empty());
    // The feedback beep must not count as speech either.
    let mut beep = audio::cue_tone(audio::Cue::Start, MODEL_RATE);
    beep.resize(MODEL_RATE as usize * 2, 0.0);
    assert!(engine.speech_segments(&beep).unwrap().is_empty());
}

#[test]
fn vad_trims_leading_and_trailing_silence() {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = engine(dir.path());
    let pad = MODEL_RATE as usize * 2;
    let mut samples = vec![0.0f32; pad];
    samples.extend(jfk());
    samples.extend(vec![0.0f32; pad]);
    let segments = engine.speech_segments(&samples).unwrap();
    let first = segments.first().unwrap().start;
    let last = segments.last().unwrap().end;
    assert!(secs(first) > 1.5, "speech starts at {}s", secs(first));
    assert!(
        secs(samples.len() - last) > 1.5,
        "speech ends {}s early",
        secs(samples.len() - last)
    );
}

struct NoLlm;
impl PostProcessor for NoLlm {
    fn post_process(&self, _: &PostProcessSpec, t: &str) -> Result<String> {
        Ok(t.to_string())
    }
}

#[derive(Default)]
struct Capture(Vec<String>);
impl TextSink for Capture {
    fn emit(&mut self, text: &str, _: &OutputConfig, _: &str) -> Result<()> {
        self.0.push(text.to_string());
        Ok(())
    }
}

fn profile(language: Option<&str>) -> Profile {
    Profile {
        name: "test".into(),
        shortcut: None,
        model: "test".into(),
        activation: Activation::PushToTalk,
        hold_threshold: Duration::from_millis(300),
        language: language.map(str::to_string),
        translate: false,
        custom_words: Vec::new(),
        post_process: None,
        output: OutputConfig::default(),
    }
}

fn test_model() -> Option<PathBuf> {
    match std::env::var_os("DIKTAT_TEST_MODEL") {
        Some(path) => Some(PathBuf::from(path)),
        None => {
            eprintln!("DIKTAT_TEST_MODEL is not set; skipping the speech-to-text test");
            None
        }
    }
}

#[test]
fn silent_recording_is_dropped_before_any_model_is_needed() {
    let dir = tempfile::tempdir().unwrap();
    let mut pipeline = Pipeline {
        engine: engine(dir.path()),
        post: NoLlm,
        sink: Capture::default(),
        settings: PipelineSettings {
            vad_enabled: true,
            text: Default::default(),
            save_audio: None,
        },
        cancel: CancelFlag::default(),
        notifier: Default::default(),
    };
    let job = Job {
        id: 1,
        profile: Arc::new(profile(None)),
        // Never loaded: VAD ends the job first.
        model_path: PathBuf::from("/nonexistent/model.gguf"),
        samples: vec![0.0; MODEL_RATE as usize * 2],
        generation: 0,
    };
    assert_eq!(pipeline.process(&job).unwrap(), Outcome::NoSpeech);
    assert!(pipeline.sink.0.is_empty());
}

#[test]
fn transcribes_real_speech_end_to_end() {
    let Some(model) = test_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    let mut pipeline = Pipeline {
        engine: engine(dir.path()),
        post: NoLlm,
        sink: Capture::default(),
        settings: PipelineSettings {
            vad_enabled: true,
            text: Default::default(),
            save_audio: None,
        },
        cancel: CancelFlag::default(),
        notifier: Default::default(),
    };
    let job = Job {
        id: 1,
        profile: Arc::new(profile(Some("en"))),
        model_path: model,
        samples: jfk(),
        generation: 0,
    };
    let outcome = pipeline.process(&job).unwrap();
    let Outcome::Delivered { text, .. } = outcome else {
        panic!("expected text, got {outcome:?}");
    };
    let lower = text.to_lowercase();
    assert!(
        lower.contains("ask not what your country can do for you"),
        "{text}"
    );
    assert_eq!(pipeline.sink.0, vec![text]);
}

/// `diktat transcribe` runs the profile's text filter, so a filter can be
/// tried out on a recording; `--no-filter` leaves it out.
#[test]
fn transcribe_applies_the_profiles_text_filter() {
    let Some(model) = test_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("config.yml");
    let yaml = format!(
        "output:\n  filter: {{command: [sed, -e, s/country/land/gI]}}\n\
         profiles:\n  a: {{model: {}}}\n",
        model.display()
    );
    std::fs::write(&config, yaml).unwrap();
    let transcribe = |extra: &[&str]| {
        let o = std::process::Command::new(env!("CARGO_BIN_EXE_diktat"))
            .arg("-c")
            .arg(&config)
            .args(["transcribe", "-p", "a"])
            .arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/jfk.wav"))
            .args(extra)
            .env("XDG_DATA_HOME", dir.path())
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&o.stderr);
        assert!(o.status.success(), "{stderr}");
        String::from_utf8_lossy(&o.stdout).to_lowercase()
    };
    let filtered = transcribe(&[]);
    assert!(
        filtered.contains("what your land can do for you"),
        "{filtered}"
    );
    assert!(!filtered.contains("country"), "{filtered}");
    let unfiltered = transcribe(&["--no-filter"]);
    assert!(
        unfiltered.contains("what your country can do for you"),
        "{unfiltered}"
    );
}

#[test]
fn long_audio_and_language_options_work_with_a_real_model() {
    let Some(model) = test_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    let mut engine = engine(dir.path());
    // Twice the clip with a pause: exercises boundaries and repeated runs on one session.
    let clip = jfk();
    let mut samples = clip.clone();
    samples.extend(vec![0.0; MODEL_RATE as usize]);
    samples.extend(&clip);
    let pauses = vec![Pause {
        at: clip.len() + MODEL_RATE as usize / 2,
        len: 0,
    }];
    for language in [None, Some("en"), Some("en-US"), Some("xx")] {
        let result = engine
            .transcribe(
                &model,
                &TranscribeRequest {
                    profile: "test",
                    samples: &samples,
                    pauses: &pauses,
                    speech_only: false,
                    language,
                    translate: false,
                    custom_words: &["Kennedy".to_string()],
                },
            )
            .unwrap();
        let count = result.text.to_lowercase().matches("country").count();
        assert!(count >= 3, "language {language:?}: {}", result.text);
    }
    assert_eq!(engine.loaded_models(), vec![model]);
}

#[test]
fn a_recording_just_over_the_models_limit_is_transcribed() {
    let Some(model) = test_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    let mut engine = engine(dir.path());
    let Some(limit) = engine.max_audio_samples(&model).unwrap() else {
        eprintln!("this model takes audio of any length; nothing is cut");
        return;
    };
    // 20 ms more than one run takes. Cut at the limit, the rest would be far
    // too short for a model to accept on its own.
    let samples: Vec<f32> = jfk().into_iter().cycle().take(limit + 320).collect();
    let result = engine
        .transcribe(
            &model,
            &TranscribeRequest {
                profile: "test",
                samples: &samples,
                pauses: &[],
                speech_only: false,
                language: Some("en"),
                translate: false,
                custom_words: &[],
            },
        )
        .unwrap();
    let count = result.text.to_lowercase().matches("country").count();
    assert!(count >= 3, "{}", result.text);
}

/// Transcribe what VAD keeps of `samples`, as a dictation would.
fn transcribe_speech(engine: &mut Engine, model: &Path, samples: &[f32]) -> String {
    transcribe_speech_with(engine, model, samples, &[])
}

/// [`transcribe_speech`] with custom words.
fn transcribe_speech_with(
    engine: &mut Engine,
    model: &Path,
    samples: &[f32],
    custom_words: &[String],
) -> String {
    let segments = engine.speech_segments(samples).unwrap();
    let speech = speech::extract_speech(samples, &segments);
    engine
        .transcribe(
            model,
            &TranscribeRequest {
                profile: "test",
                samples: &speech.samples,
                pauses: &speech.pauses,
                speech_only: true,
                language: Some("en"),
                translate: false,
                custom_words,
            },
        )
        .unwrap()
        .text
}

/// The words of a transcript, without case and punctuation.
fn words(text: &str) -> Vec<String> {
    text.split_whitespace()
        .map(|w| {
            w.chars()
                .filter(|c| c.is_alphanumeric() || *c == '\'')
                .flat_map(char::to_lowercase)
                .collect::<String>()
        })
        .filter(|w| !w.is_empty())
        .collect()
}

#[test]
fn long_speech_cut_at_pauses_loses_and_repeats_no_words() {
    let Some(model) = test_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    let mut engine = engine(dir.path());
    let Some(with_context) = engine.pause_chunking(&model).unwrap() else {
        eprintln!("this model is not cut at pauses; nothing to check");
        return;
    };
    eprintln!("chunks decoded with context and joined by word times: {with_context}");
    let clip = jfk();
    // The clip alone is one run: the words each repetition must give.
    let once = words(&transcribe_speech(&mut engine, &model, &clip));
    assert!(once.len() > 15, "{once:?}");
    // Eight times with short pauses: about 90 s of speech, several chunks,
    // with cuts between and inside the repetitions.
    let mut long = Vec::new();
    for _ in 0..8 {
        long.extend(&clip);
        long.extend(vec![0.0; MODEL_RATE as usize * 6 / 10]);
    }
    let text = transcribe_speech(&mut engine, &model, &long);
    assert_eq!(words(&text), [&once[..]; 8].concat(), "{text}");
}

/// The longest run of `expected` words missing from `got`, after aligning the
/// two (longest common subsequence), and how many words of `expected` were
/// found.
fn missing_run(expected: &[String], got: &[String]) -> (usize, usize) {
    let (n, m) = (expected.len(), got.len());
    let mut lcs = vec![vec![0usize; m + 1]; n + 1];
    for i in (0..n).rev() {
        for j in (0..m).rev() {
            lcs[i][j] = if expected[i] == got[j] {
                lcs[i + 1][j + 1] + 1
            } else {
                lcs[i + 1][j].max(lcs[i][j + 1])
            };
        }
    }
    let (mut i, mut j, mut run, mut longest) = (0, 0, 0, 0);
    while i < n {
        if j < m && expected[i] == got[j] {
            (i, j, run) = (i + 1, j + 1, 0);
        } else if j < m && lcs[i][j + 1] >= lcs[i + 1][j] {
            j += 1;
        } else {
            (i, run) = (i + 1, run + 1);
            longest = longest.max(run);
        }
    }
    (longest, lcs[0][0])
}

#[test]
fn a_chunk_that_loses_speech_with_context_is_decoded_alone() {
    let Some(model) = test_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    // Cut the way that makes parakeet-tdt-0.6b-v3 lose speech in this
    // recording: the last chunk, decoded with its context, comes back empty.
    let mut engine = Engine::new(EngineOptions {
        chunking: pause_cuts(),
        ..engine_options(dir.path())
    });
    if engine.pause_chunking(&model).unwrap() != Some(true) {
        eprintln!("this model is not cut at pauses with context; nothing to check");
        return;
    }
    let clip = audio::read_wav_16k(Path::new("tests/fixtures/douglass-60s.wav")).unwrap();
    let expected = words(include_str!("fixtures/douglass-60s.txt"));
    let text = transcribe_speech(&mut engine, &model, &clip);
    let (missing, found) = missing_run(&expected, &words(&text));
    // A model mishears a word here and there; it must not leave out speech.
    assert!(
        missing <= 3 && found * 100 >= expected.len() * 95,
        "{missing} words in a row and {} of {} words missing: {text}",
        expected.len() - found,
        expected.len()
    );
}

#[test]
fn custom_words_correct_a_name_the_model_mishears() {
    let Some(model) = test_model() else { return };
    if engine::custom_words_use(&model).unwrap() != CustomWordsUse::Vocabulary {
        eprintln!("this model takes no vocabulary; nothing to check");
        return;
    }
    let dir = tempfile::tempdir().unwrap();
    let mut engine = engine(dir.path());
    // The first 12 s: "... besides the chief gardener, (Mr. M'Durmond.) This garden ...".
    let clip = audio::read_wav_16k(Path::new("tests/fixtures/douglass-60s.wav")).unwrap();
    let samples = &clip[..MODEL_RATE as usize * 12];
    let without = transcribe_speech(&mut engine, &model, samples);
    assert!(!without.contains("McDurmond"), "{without}");
    assert!(without.contains("gardener"), "{without}");
    let with = transcribe_speech_with(&mut engine, &model, samples, &["Mr McDurmond".to_string()]);
    assert!(with.contains("McDurmond"), "{with}");
}

/// Chunks of 20 s, at most 30 s, as the tests of cutting at pauses take them.
fn pause_cuts() -> ChunkingConfig {
    ChunkingConfig {
        enabled: true,
        target_secs: 20,
        max_secs: 30,
        live: true,
    }
}

fn douglass() -> Vec<f32> {
    audio::read_wav_16k(Path::new("tests/fixtures/douglass-60s.wav")).unwrap()
}

fn silence(secs: f32) -> Vec<f32> {
    vec![0.0; (secs * MODEL_RATE as f32) as usize]
}

#[test]
fn streamed_vad_finds_the_segments_of_the_whole_recording() {
    let default = VadConfig::default();
    let variants = [
        default.clone(),
        VadConfig {
            padding_ms: 0,
            ..default.clone()
        },
        VadConfig {
            padding_ms: 400,
            ..default.clone()
        },
        VadConfig {
            threshold: 0.3,
            ..default.clone()
        },
        VadConfig {
            threshold: 0.7,
            ..default.clone()
        },
        VadConfig {
            min_speech_ms: 600,
            ..default.clone()
        },
        VadConfig {
            min_silence_ms: 800,
            ..default.clone()
        },
        VadConfig {
            threshold: 0.5,
            min_speech_ms: 300,
            min_silence_ms: 150,
            padding_ms: 100,
            ..default
        },
    ];
    for vad in variants {
        streamed_vad_matches_native(vad);
    }
}

fn streamed_vad_matches_native(vad: VadConfig) {
    let dir = tempfile::tempdir().unwrap();
    let mut engine = Engine::new(engine_options_with(dir.path(), vad.clone()));
    let mut samples = silence(1.3);
    samples.extend(douglass());
    samples.extend(silence(0.7));
    samples.extend(jfk());
    samples.extend(silence(0.2));
    let whole = engine.speech_segments(&samples).unwrap();
    assert!(!whole.is_empty(), "{vad:?}: {whole:?}");

    // Fed in pieces of 200 ms as a recording arrives, plus odd sizes.
    for piece in [3200, 1000, 513] {
        let mut stream = engine.speech_stream().unwrap();
        let mut probs = Vec::new();
        for part in samples.chunks(piece) {
            let (first, new) = stream.feed(part).unwrap();
            assert_eq!(first, probs.len());
            probs.extend(new);
        }
        let (first, new) = stream.flush().unwrap();
        assert_eq!(first, probs.len());
        probs.extend(new);
        let streamed = live::speech_segments(&probs, samples.len(), &stream.params());
        assert_eq!(streamed, whole, "{vad:?}, pieces of {piece}");
    }
}

/// Record `samples` live, decoding chunks as they settle, then finish the
/// recording. Returns the text and how many chunks were decoded before the
/// stop.
fn transcribe_live(engine: &mut Engine, model: &Path, samples: &[f32]) -> (String, usize) {
    let profile = Arc::new(profile(Some("en")));
    let mut recording = LiveRecording::start(engine, profile.clone(), model)
        .unwrap()
        .expect("the model is cut at pauses");
    for piece in samples.chunks(MODEL_RATE as usize / 5) {
        recording.feed(piece).unwrap();
        while recording.ready() {
            recording.step(engine).unwrap();
        }
    }
    let decoded = recording.decoded();
    match recording.finish(engine, samples, &profile, model).unwrap() {
        LiveEnd::Transcribed(t) => (t.text, decoded),
        LiveEnd::Whole(why) => panic!("transcribed whole: {why}"),
    }
}

/// Words in one transcript and not the other, after aligning them.
fn word_differences(a: &[String], b: &[String]) -> usize {
    let (_, common) = missing_run(a, b);
    a.len() + b.len() - 2 * common
}

/// Whether the test model is cut at pauses with context; says why not.
fn cut_at_pauses(engine: &mut Engine, model: &Path) -> bool {
    if engine.pause_chunking(model).unwrap() == Some(true) {
        return true;
    }
    eprintln!("this model is not cut at pauses with context; nothing to check");
    false
}

#[test]
fn live_decoding_gives_the_text_of_the_whole_recording() {
    let Some(model) = test_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    let mut engine = Engine::new(EngineOptions {
        chunking: pause_cuts(),
        ..engine_options(dir.path())
    });
    if !cut_at_pauses(&mut engine, &model) {
        return;
    }
    let samples = douglass();
    let whole = transcribe_speech(&mut engine, &model, &samples);
    let (live, decoded) = transcribe_live(&mut engine, &model, &samples);
    assert!(decoded >= 1, "no chunk was decoded while recording");
    assert_eq!(live, whole.trim());
}

#[test]
fn live_decoding_of_a_five_minute_dictation_matches_the_whole_recording() {
    let Some(model) = test_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    let mut engine = Engine::new(EngineOptions {
        chunking: pause_cuts(),
        ..engine_options(dir.path())
    });
    if !cut_at_pauses(&mut engine, &model) {
        return;
    }
    let clip = douglass();
    let mut samples = Vec::new();
    for _ in 0..5 {
        samples.extend(&clip);
        samples.extend(silence(0.8));
    }
    let whole = words(&transcribe_speech(&mut engine, &model, &samples));
    let (text, decoded) = transcribe_live(&mut engine, &model, &samples);
    let live = words(&text);
    let differences = word_differences(&whole, &live);
    eprintln!(
        "{decoded} chunks decoded while recording; {differences} word differences in {}",
        whole.len()
    );
    assert!(decoded >= 8, "{decoded} chunks decoded while recording");
    assert!(
        differences * 200 <= whole.len(),
        "{differences} word differences in {}: {text}",
        whole.len()
    );
}

/// Transcribe `samples` as `diktat transcribe --no-vad` does: the whole
/// recording, without voice activity detection.
fn transcribe_without_vad(engine: Engine, model: &Path, samples: &[f32]) -> Outcome {
    let mut pipeline = Pipeline {
        engine,
        post: NoLlm,
        sink: Capture::default(),
        settings: PipelineSettings {
            vad_enabled: false,
            text: Default::default(),
            save_audio: None,
        },
        cancel: CancelFlag::default(),
        notifier: Default::default(),
    };
    let job = Job {
        id: 1,
        profile: Arc::new(profile(Some("en"))),
        model_path: model.to_path_buf(),
        samples: samples.to_vec(),
        generation: 0,
    };
    pipeline.process(&job).unwrap()
}

#[test]
fn a_recording_that_loses_speech_without_vad_is_decoded_again_on_its_speech() {
    let Some(model) = test_model() else { return };
    let dir = tempfile::tempdir().unwrap();
    // Cuts of the recording that parakeet-tdt-0.6b-v3 decodes whole to no
    // text (0-12 s) or to its second sentence only (0-13 s), and its speech
    // alone to the full text: "which afforded almost constant employment for
    // four men, besides the chief gardener, (Mr. M'Durmond.) This garden was
    // probably the greatest attraction of the place."
    let clip = douglass();
    let second = |s: f32| (s * MODEL_RATE as f32) as usize;
    for (from, to) in [(0.0, 12.0), (0.0, 13.0)] {
        let samples = &clip[second(from)..second(to)];
        let outcome = transcribe_without_vad(engine(dir.path()), &model, samples);
        let Outcome::Delivered { text, .. } = outcome else {
            panic!("{from}-{to} s: expected text, got {outcome:?}");
        };
        let got = words(&text);
        for word in ["employment", "gardener", "garden", "attraction"] {
            assert!(
                got.iter().any(|w| w == word),
                "{from}-{to} s: no `{word}` in {text:?}"
            );
        }
    }
}
