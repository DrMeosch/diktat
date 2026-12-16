//! diktat: a console-only push-to-talk dictation daemon.
//!
//! Each profile binds one global shortcut to a speech-to-text model (plus
//! language, optional LLM post-processing and output method). See
//! `config.example.yml` for the configuration and `README.md` for usage.

// Speech segments are `Range<usize>` values, so one-element vectors of ranges
// are data here, not a mistyped `(a..b).collect()`.
#![allow(clippy::single_range_in_vec_init)]

pub mod audio;
pub mod catalog;
pub mod config;
pub mod control;
pub mod coordinator;
pub mod daemon;
pub mod engine;
pub mod filter;
pub mod history;
pub mod hotkey;
pub mod live;
pub mod llm;
pub mod mute;
pub mod notify;
pub mod output;
pub mod pipeline;
pub mod speech;
pub mod status;
pub mod text;
pub mod xgrab;

/// The annotated example configuration shipped with the program.
pub const EXAMPLE_CONFIG: &str = include_str!("../config.example.yml");

#[cfg(test)]
mod tests {
    use std::path::Path;

    use crate::catalog::ModelRef;
    use crate::config::{Activation, Config, ModelsConfig, OutputMethod, TextConfig};
    use crate::text::{is_silence_phrase, KEEP_DOUBLES, LANGUAGE_FILLERS, UNIVERSAL_FILLERS};

    #[test]
    fn example_config_is_valid_and_matches_documented_defaults() {
        let config = Config::from_yaml(super::EXAMPLE_CONFIG).unwrap();
        // The example spells out every default; it must agree with the code.
        let defaults = Config::default();
        assert_eq!(config.audio, defaults.audio);
        assert_eq!(config.vad, defaults.vad);
        // Apart from the models it defines as an example.
        assert!(!config.models.custom.is_empty());
        let models = ModelsConfig {
            custom: defaults.models.custom.clone(),
            ..config.models.clone()
        };
        assert_eq!(models, defaults.models);
        assert_eq!(config.hotkeys, defaults.hotkeys);
        assert_eq!(config.output, defaults.output);
        // Apart from the suggested silence phrases, which are off by default.
        assert!(!config.text.silence_phrases.is_empty());
        let text = TextConfig {
            silence_phrases: defaults.text.silence_phrases.clone(),
            ..config.text.clone()
        };
        assert_eq!(text, defaults.text);
        assert_eq!(config.defaults, defaults.defaults);
        assert_eq!(config.status, defaults.status);
        assert_eq!(config.notifications, defaults.notifications);

        let resolved = config.resolve_with(&|_| None).unwrap();
        assert_eq!(resolved.default_profile, "fast");
        assert_eq!(resolved.profiles.len(), 4);
        let accurate = resolved.profile("accurate").unwrap();
        assert_eq!(accurate.activation, Activation::Toggle);
        assert_eq!(accurate.language.as_deref(), Some("de"));
        assert!(resolved.profile("english").unwrap().translate);
        let polished = resolved.profile("polished").unwrap();
        assert_eq!(polished.output.method, OutputMethod::CtrlShiftV);
        let pp = polished.post_process.as_ref().unwrap();
        assert!(pp.prompt.contains("${output}"));
        assert_eq!(pp.model, "llama3.2");

        // Every model the example names exists in the catalog.
        crate::daemon::resolve_models(&resolved).unwrap();
        // Every file of the models it defines can be downloaded and verified.
        for (id, model) in &resolved.config.models.custom {
            for quant in model.files.keys() {
                let reference = ModelRef::parse(&format!("{id}:{quant}"));
                let r = resolved
                    .catalog
                    .resolve(&reference, Path::new("/m"), "https://hub.test")
                    .unwrap();
                let d = r.download.unwrap();
                assert!(d.url.starts_with("https://hub.test/"), "{}", d.url);
                assert!(d.size > 0 && d.sha256.len() == 64, "{id}:{quant}");
            }
        }
    }

    #[test]
    fn example_names_the_built_in_lists() {
        // Each built-in list is written out in a comment of the example.
        let example = super::EXAMPLE_CONFIG;
        let universal = format!("universal: [{}]", UNIVERSAL_FILLERS.join(", "));
        assert!(example.contains(&universal), "{universal}");
        for (language, list) in LANGUAGE_FILLERS.iter().chain(KEEP_DOUBLES) {
            let line = format!("#   {language}: [{}]\n", list.join(", "));
            assert!(example.contains(&line), "{line}");
        }
    }

    #[test]
    fn example_silence_phrases_match_themselves() {
        let phrases = &Config::from_yaml(super::EXAMPLE_CONFIG)
            .unwrap()
            .text
            .silence_phrases;
        // Every suggested silence phrase matches itself, however it is
        // capitalized or punctuated, and nothing longer.
        for phrase in phrases {
            let shouted = format!(" {}! ", phrase.to_uppercase());
            assert!(is_silence_phrase(&shouted, phrases), "{phrase}");
            let longer = format!("{phrase} and more");
            assert!(!is_silence_phrase(&longer, phrases), "{phrase}");
        }
        // Ordinary speech is left alone.
        assert!(!is_silence_phrase(
            "Please send the report by Friday.",
            phrases
        ));
    }
}
