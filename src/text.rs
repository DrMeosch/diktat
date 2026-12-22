//! Transcript cleanup: whitespace, non-speech markers, silence phrases,
//! filler words and repeated words.

use crate::config::{LanguageLists, TextConfig};

/// Collapse runs of whitespace and trim.
pub fn normalize_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Line and paragraph separators that are not control characters.
const SEPARATORS: [char; 2] = ['\u{2028}', '\u{2029}'];

/// `text` for the log or a terminal: control characters are written as
/// escapes (`\u{1b}`), so that a message from a server or a program cannot
/// drive the terminal, and further lines are indented, so that it cannot pass
/// for a log line of its own.
pub fn printable(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for c in text.chars() {
        match c {
            '\n' => out.push_str("\n      "),
            '\t' => out.push(c),
            c if c.is_control() => out.extend(c.escape_unicode()),
            c => out.push(c),
        }
    }
    out
}

/// The text as it may reach the focused window: every control character
/// (Enter, Tab, Escape, Backspace, ...) would be pressed as a key by
/// `xdotool type` or run a command in a terminal, so none is left.
///
/// Single-line text has every line break turned into a space and runs of
/// whitespace collapsed, like raw transcripts. `multi_line` keeps line
/// breaks as `\n` (at most one empty line in a row), with each line
/// collapsed the same way.
pub fn output_text(text: &str, multi_line: bool) -> String {
    if !multi_line {
        let spaced: String = text
            .chars()
            .map(|c| {
                if c.is_control() || SEPARATORS.contains(&c) {
                    ' '
                } else {
                    c
                }
            })
            .collect();
        return normalize_whitespace(&spaced);
    }
    let unified = text.replace("\r\n", "\n");
    let lines = unified.split(|c: char| {
        matches!(c, '\n' | '\r' | '\u{0b}' | '\u{0c}' | '\u{85}') || SEPARATORS.contains(&c)
    });
    let mut out: Vec<String> = Vec::new();
    for line in lines {
        let line = output_text(line, false);
        if line.is_empty() && out.last().is_none_or(String::is_empty) {
            continue;
        }
        out.push(line);
    }
    while out.last().is_some_and(String::is_empty) {
        out.pop();
    }
    out.join("\n")
}

/// Whole-output markers some models emit for silence or noise, such as
/// `[BLANK_AUDIO]` or `(silence)`.
fn is_non_speech_marker(text: &str) -> bool {
    let t = text.trim();
    let bracketed = (t.starts_with('[') && t.ends_with(']'))
        || (t.starts_with('(') && t.ends_with(')'))
        || (t.starts_with('*') && t.ends_with('*') && t.len() > 1);
    if !bracketed {
        return false;
    }
    let inner: String = t[1..t.len() - 1]
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect::<String>()
        .to_lowercase();
    matches!(
        inner.as_str(),
        "blankaudio" | "silence" | "nospeech" | "music" | "noise" | "inaudible" | "applause"
    )
}

/// Lowercase words of `text` with all punctuation dropped, so that
/// `Thanks for watching!` and ` thanks, for watching ` compare equal.
fn phrase_key(text: &str) -> String {
    text.chars()
        .map(|c| if c.is_alphanumeric() { c } else { ' ' })
        .collect::<String>()
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Whether the whole transcript is one of `phrases`, ignoring case,
/// whitespace and punctuation: text some models (Whisper above all) write for
/// silence or noise, such as `Thank you for watching.`. Phrases without any
/// letters or digits never match.
pub fn is_silence_phrase(text: &str, phrases: &[String]) -> bool {
    let key = phrase_key(text);
    !key.is_empty() && phrases.iter().any(|p| phrase_key(p) == key)
}

/// Sounds that are a word in no language: removed whatever the language of
/// the transcript, and when it is not known.
pub const UNIVERSAL_FILLERS: &[&str] = &[
    "uh", "uhm", "umm", "ehh", "ehm", "erm", "ahm", "ähm", "öhm", "hm", "mhm", "mmm", "хм", "ммм",
];

/// Sounds that are fillers in one language but words in another: `um` is
/// German for "around", `er` German for "he", `eh` German for "anyway".
pub const LANGUAGE_FILLERS: &[(&str, &[&str])] = &[
    ("de", &["äh", "öh"]),
    ("en", &["um", "ah", "eh", "er"]),
    ("fr", &["euh"]),
];

/// Words said twice in a row in correct speech, such as "he had had enough"
/// or "die Frau, die die Zeitung liest". Such a double is kept.
pub const KEEP_DOUBLES: &[(&str, &[&str])] = &[
    ("de", &["das", "der", "die", "sie"]),
    ("en", &["had", "that", "is", "on", "in"]),
    ("fr", &["nous", "vous"]),
];

/// Fillers that are also unit symbols (ampere-hour, micrometre, millimetre,
/// hectometre): kept straight after a number.
const UNIT_SYMBOLS: &[&str] = &["ah", "um", "mm", "hm"];

/// Spelled-out numbers, which are never collapsed: "nine one one", "eins
/// eins zwei", "un un deux".
const NUMBER_WORDS: &[&str] = &[
    "zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "null",
    "eins", "zwei", "drei", "vier", "fünf", "sechs", "sieben", "acht", "neun", "zehn", "zéro",
    "un", "une", "deux", "trois", "quatre", "cinq", "sept", "huit", "neuf", "dix",
];

/// The primary subtag of a language code: `de` for `de-AT` or `DE`. `None`
/// for an unknown language.
fn language_code(language: Option<&str>) -> Option<String> {
    let code = language?.split(['-', '_']).next()?.trim().to_lowercase();
    (!code.is_empty() && code != "auto").then_some(code)
}

/// The configured list of a language, or else the built-in one; `None` when
/// the language has neither.
fn language_list(
    language: &str,
    configured: &LanguageLists,
    builtin: &[(&str, &[&str])],
) -> Option<Vec<String>> {
    match configured.get(language) {
        Some(list) => Some(list.clone()),
        None => builtin
            .iter()
            .find(|(l, _)| *l == language)
            .map(|(_, list)| strings(list)),
    }
}

fn strings(list: &[&str]) -> Vec<String> {
    list.iter().map(|s| s.to_string()).collect()
}

/// What is removed from one transcript, chosen by its language.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Cleanup {
    /// Words and word sequences removed (see [`remove_filler_words`]).
    pub fillers: Vec<String>,
    /// A word said this many times in a row or more is written once;
    /// `None` keeps repeats.
    pub repeat_min: Option<usize>,
    /// Words whose double is kept (see [`collapse_repeats`]). `None` when the
    /// language has no such list: no double is then collapsed, only three or
    /// more repeats.
    pub keep_doubles: Option<Vec<String>>,
}

impl Cleanup {
    /// The rules for a transcript in `language` (an ISO code such as `de`
    /// or `de-AT`; `None` = unknown). An unknown language gets only the
    /// universal fillers, and collapses only three or more repeats.
    pub fn new(config: &TextConfig, language: Option<&str>) -> Cleanup {
        let language = language_code(language);
        let mut fillers = Vec::new();
        let f = &config.fillers;
        if f.enabled {
            match &f.universal {
                Some(list) => fillers.extend(list.iter().cloned()),
                None => fillers.extend(strings(UNIVERSAL_FILLERS)),
            }
            if let Some(l) = &language {
                fillers
                    .extend(language_list(l, &f.languages, LANGUAGE_FILLERS).unwrap_or_default());
                fillers.extend(f.extra.get(l).into_iter().flatten().cloned());
            }
        }
        fillers.extend(config.filler_words.iter().cloned());

        let r = &config.repeats;
        let keep_doubles = language
            .as_deref()
            .and_then(|l| language_list(l, &r.keep, KEEP_DOUBLES));
        Cleanup {
            fillers,
            repeat_min: r.enabled.then_some(r.min),
            keep_doubles: keep_doubles
                .map(|list| list.iter().map(|w| w.trim().to_lowercase()).collect()),
        }
    }
}

fn core(token: &str) -> String {
    token
        .trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
        .to_lowercase()
}

fn ends_sentence(token: &str) -> bool {
    token.ends_with(['.', '!', '?', '…'])
}

fn capitalize(token: &str) -> String {
    let mut chars = token.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

/// Runs of the same character: `hmmm` is `[('h', 1), ('m', 3)]`.
fn runs(word: &str) -> Vec<(char, usize)> {
    let mut out: Vec<(char, usize)> = Vec::new();
    for c in word.chars() {
        match out.last_mut() {
            Some((last, n)) if *last == c => *n += 1,
            _ => out.push((c, 1)),
        }
    }
    out
}

/// Sounds a speaker holds while hesitating: vowels, `h` and `m`.
fn is_held_sound(c: char) -> bool {
    "aeiouyäöüàáâéèêëíìîïóòôúùûœæhmаеёиоуыэюям".contains(c)
}

/// Whether `word` is `entry` with some sounds held longer: `ummm` and `uum`
/// are `um`, `ääh` is `äh`. Only vowels, `h` and `m` stretch, and letters the
/// entry already doubles, so `err` is not `er` and `mm` is not `mmm`. Both
/// are lowercase.
fn is_stretched(word: &str, entry: &str) -> bool {
    if word == entry {
        return true;
    }
    let (w, e) = (runs(word), runs(entry));
    w.len() == e.len()
        && w.iter().zip(&e).all(|(&(wc, wn), &(ec, en))| {
            wc == ec && (wn == en || (wn > en && (en >= 2 || is_held_sound(wc))))
        })
}

/// Remove filler words (case-insensitive, whole words or word sequences such
/// as `you know`, also with sounds held longer: `ummm` for `um`). A
/// hyphenated word is one word: `uh-huh` ("yes") and `äh-äh` ("no") stay
/// unless listed themselves. Sentence punctuation and capitalization the
/// filler carried move to the neighbouring words.
pub fn remove_filler_words(text: &str, fillers: &[String]) -> String {
    let patterns: Vec<Vec<String>> = fillers
        .iter()
        .map(|f| f.split_whitespace().map(core).collect::<Vec<_>>())
        .filter(|p: &Vec<String>| !p.is_empty() && p.iter().all(|w| !w.is_empty()))
        .collect();
    if patterns.is_empty() {
        return normalize_whitespace(text);
    }
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let cores: Vec<String> = tokens.iter().map(|t| core(t)).collect();
    let protected = |i: usize, entry: &str| {
        let abbreviation = tokens[i]
            .trim_matches(|c: char| !c.is_alphanumeric())
            .chars()
            .skip(1)
            .any(char::is_uppercase);
        let unit = UNIT_SYMBOLS.contains(&entry)
            && i > 0
            && tokens[i - 1].ends_with(|c: char| c.is_ascii_digit());
        abbreviation || unit
    };

    let mut out: Vec<String> = Vec::with_capacity(tokens.len());
    let mut capital_owed = false;
    let mut i = 0;
    while i < tokens.len() {
        let matched = patterns
            .iter()
            .filter(|p| {
                i + p.len() <= tokens.len()
                    && p.iter()
                        .zip(&cores[i..])
                        .all(|(entry, word)| is_stretched(word, entry))
                    && (cores[i] != p[0] || !protected(i, &p[0]))
            })
            .map(Vec::len)
            .max();
        match matched {
            Some(n) => {
                let sentence_start = out.last().is_none_or(|prev| ends_sentence(prev));
                let first = tokens[i];
                if sentence_start && first.chars().next().is_some_and(char::is_uppercase) {
                    capital_owed = true;
                }
                let last = tokens[i + n - 1];
                if ends_sentence(last) {
                    // Keep the sentence end on the previous word.
                    if let Some(prev) = out.last_mut() {
                        if !ends_sentence(prev) {
                            let trimmed = prev.trim_end_matches([',', ';', ':']).to_string();
                            *prev = trimmed;
                            prev.push(last.chars().last().unwrap());
                        }
                    }
                }
                i += n;
            }
            None => {
                let token = if capital_owed {
                    capital_owed = false;
                    capitalize(tokens[i])
                } else {
                    tokens[i].to_string()
                };
                out.push(token);
                i += 1;
            }
        }
    }
    out.join(" ")
}

/// A token split into leading punctuation, the word, and trailing
/// punctuation: `"(Hello,"` is `("(", "Hello", ",")`.
fn split_token(token: &str) -> (&str, &str, &str) {
    let start = token.find(char::is_alphanumeric).unwrap_or(token.len());
    let end = token
        .char_indices()
        .rev()
        .find(|(_, c)| c.is_alphanumeric())
        .map_or(start, |(i, c)| i + c.len_utf8());
    (&token[..start], &token[start..end], &token[end..])
}

/// Write a word said `min` or more times in a row once: `I I I think` and
/// `I, I, I think` become `I think`, `the the` becomes `the`. Case does not
/// matter; a comma may follow each repeat, other punctuation ends the run.
/// The first repeat keeps its capital, the last its punctuation. A double of
/// a word in `keep` (lowercase) is kept: it is correct speech in `he had had
/// enough`, so three or more of it are needed. Without a `keep` list (`None`),
/// and when a comma joins the run (`there, there was`), three or more are
/// needed as well. Numbers, digits or spelled out, are never collapsed.
pub fn collapse_repeats(text: &str, min: usize, keep: Option<&[String]>) -> String {
    let tokens: Vec<&str> = text.split_whitespace().collect();
    let parts: Vec<(&str, &str, &str)> = tokens.iter().map(|t| split_token(t)).collect();
    let is_word = |w: &str| !w.is_empty() && w.chars().all(|c| c.is_alphabetic() || c == '\'');
    let mut out: Vec<String> = Vec::with_capacity(tokens.len());
    let mut i = 0;
    while i < tokens.len() {
        let (lead, word, _) = parts[i];
        let mut j = i + 1;
        let mut comma = false;
        if is_word(word) && !NUMBER_WORDS.contains(&word.to_lowercase().as_str()) {
            while j < tokens.len() {
                let (_, _, prev_trail) = parts[j - 1];
                let (next_lead, next_word, _) = parts[j];
                let joined = matches!(prev_trail, "" | ",")
                    && next_lead.is_empty()
                    && next_word.to_lowercase() == word.to_lowercase();
                if !joined {
                    break;
                }
                comma |= prev_trail == ",";
                j += 1;
            }
        }
        let count = j - i;
        let lower = word.to_lowercase();
        let needed = if comma || keep.is_none_or(|k| k.contains(&lower)) {
            min.max(3)
        } else {
            min
        };
        if count > 1 && count >= needed {
            let (_, _, trail) = parts[j - 1];
            out.push(format!("{lead}{word}{trail}"));
        } else {
            out.extend(tokens[i..j].iter().map(|t| t.to_string()));
        }
        i = j;
    }
    out.join(" ")
}

/// Everything applied to a raw transcript before post-processing / output.
pub fn clean_transcript(text: &str, cleanup: &Cleanup) -> String {
    let normalized = normalize_whitespace(text);
    if normalized.is_empty() || is_non_speech_marker(&normalized) {
        return String::new();
    }
    let text = remove_filler_words(&normalized, &cleanup.fillers);
    match cleanup.repeat_min {
        Some(min) => collapse_repeats(&text, min, cleanup.keep_doubles.as_deref()),
        None => text,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn printable_text_cannot_drive_a_terminal_or_forge_a_log_line() {
        assert_eq!(printable("Grüße 🎤\tok"), "Grüße 🎤\tok");
        assert_eq!(
            printable("a\u{1b}[2J\r\u{7}\u{9b}\nERROR forged"),
            "a\\u{1b}[2J\\u{d}\\u{7}\\u{9b}\n      ERROR forged"
        );
    }

    const HOSTILE: &str =
        "rm -rf ~\nok\r\tdone\u{1b}[A\u{8}\u{7f}\u{2028}next\u{2029}end\u{85}x\u{0}";

    fn has_controls(text: &str) -> bool {
        text.chars()
            .any(|c| c.is_control() || SEPARATORS.contains(&c))
    }

    #[test]
    fn output_text_is_one_line_without_control_characters() {
        let out = output_text(HOSTILE, false);
        assert!(!has_controls(&out), "{out:?}");
        assert_eq!(out, "rm -rf ~ ok done [A next end x");
        assert_eq!(output_text("  plain  text ", false), "plain text");
    }

    #[test]
    fn multi_line_output_keeps_only_line_breaks() {
        let out = output_text(HOSTILE, true);
        assert!(!out.chars().any(|c| c != '\n' && c.is_control()), "{out:?}");
        assert!(!out.contains(SEPARATORS), "{out:?}");
        assert_eq!(out, "rm -rf ~\nok\ndone [A\nnext\nend\nx");
        // Windows line ends are one break; blank lines collapse to one.
        assert_eq!(
            output_text("\n\nDear Sir,\r\n\r\n\r\n  thanks \t a lot\n\n", true),
            "Dear Sir,\n\nthanks a lot"
        );
    }

    fn fillers_only(fillers: &[String]) -> Cleanup {
        Cleanup {
            fillers: fillers.to_vec(),
            ..Cleanup::default()
        }
    }

    #[test]
    fn whitespace_is_normalized() {
        assert_eq!(normalize_whitespace("  a \n b\t\tc  "), "a b c");
        assert_eq!(
            clean_transcript("  Hello   there. ", &Cleanup::default()),
            "Hello there."
        );
        assert_eq!(clean_transcript(" \n ", &Cleanup::default()), "");
    }

    #[test]
    fn non_speech_markers_become_empty() {
        for marker in [
            "[BLANK_AUDIO]",
            "(silence)",
            "[ Silence ]",
            "[MUSIC]",
            "*music*",
        ] {
            assert_eq!(
                clean_transcript(marker, &Cleanup::default()),
                "",
                "{marker}"
            );
        }
        // Real content in brackets is kept.
        assert_eq!(
            clean_transcript("[draft] hello", &Cleanup::default()),
            "[draft] hello"
        );
        assert_eq!(
            clean_transcript("(see below)", &Cleanup::default()),
            "(see below)"
        );
    }

    #[test]
    fn removes_fillers_as_whole_words() {
        let f = strings(&["um", "uh"]);
        assert_eq!(
            remove_filler_words("so um I think uh yes", &f),
            "so I think yes"
        );
        // Not inside other words.
        assert_eq!(
            remove_filler_words("the umbrella is huh", &f),
            "the umbrella is huh"
        );
        // A short word in capitals is an abbreviation (`ER`), not a sound.
        assert_eq!(remove_filler_words("UM so", &f), "UM so");
        assert_eq!(remove_filler_words("Um so", &f), "So");
    }

    #[test]
    fn punctuation_and_capitals_are_repaired() {
        let f = strings(&["um", "uh", "ähm"]);
        assert_eq!(remove_filler_words("Um, hello world", &f), "Hello world");
        assert_eq!(
            remove_filler_words("I was, um, thinking", &f),
            "I was, thinking"
        );
        assert_eq!(
            remove_filler_words("That is it, uh. Next one", &f),
            "That is it. Next one"
        );
        assert_eq!(
            remove_filler_words("Done. Uh, next one", &f),
            "Done. Next one"
        );
        assert_eq!(remove_filler_words("Ähm, das ist gut", &f), "Das ist gut");
        assert_eq!(remove_filler_words("um", &f), "");
    }

    #[test]
    fn multi_word_fillers() {
        let f = strings(&["you know", "like"]);
        assert_eq!(
            remove_filler_words("it was, you know, like really good", &f),
            "it was, really good"
        );
        // A lone "you" is not a filler.
        assert_eq!(remove_filler_words("you are right", &f), "you are right");
    }

    #[test]
    fn configured_fillers_match_whatever_their_case_or_punctuation() {
        let f = strings(&["UM,", "You Know"]);
        assert_eq!(
            remove_filler_words("um yes, you know, it works", &f),
            "yes, it works"
        );
        // The longest filler that matches is the one removed.
        let f = strings(&["you", "you know"]);
        assert_eq!(remove_filler_words("you know it", &f), "it");
    }

    #[test]
    fn a_transcript_of_nothing_but_fillers_or_markers_is_empty() {
        let f = strings(&["um", "uh"]);
        assert_eq!(clean_transcript("Um, uh.", &fillers_only(&f)), "");
        assert_eq!(clean_transcript("  [BLANK_AUDIO]\n", &fillers_only(&f)), "");
        // A bracket alone, or brackets around real words, is text.
        assert_eq!(clean_transcript("[", &fillers_only(&f)), "[");
        assert_eq!(clean_transcript("*", &fillers_only(&f)), "*");
        assert_eq!(
            clean_transcript("[note to self]", &fillers_only(&f)),
            "[note to self]"
        );
    }

    #[test]
    fn a_transcript_that_is_only_a_silence_phrase_matches() {
        let p = strings(&[
            "Thank you for watching.",
            "Untertitel der Amara.org-Community",
        ]);
        for text in [
            "Thank you for watching.",
            "  thank you for watching  ",
            "THANK YOU FOR WATCHING!",
            "Thank you, for watching...",
            "Untertitel der Amara.org-Community",
            "untertitel der amara org community",
        ] {
            assert!(is_silence_phrase(text, &p), "{text}");
        }
        // Anything more, or less, is speech.
        for text in [
            "Thank you for watching the kids.",
            "Thank you",
            "Thank you for watching. See you",
            "",
            "...",
        ] {
            assert!(!is_silence_phrase(text, &p), "{text}");
        }
    }

    #[test]
    fn empty_silence_phrases_match_nothing() {
        assert!(!is_silence_phrase("Thank you.", &[]));
        assert!(!is_silence_phrase("...", &strings(&["", "...", "  "])));
        assert!(!is_silence_phrase("", &strings(&["", "..."])));
    }

    #[test]
    fn empty_filler_list_only_normalizes() {
        assert_eq!(remove_filler_words(" um  yes ", &[]), "um yes");
        assert_eq!(
            remove_filler_words("um yes", &strings(&["", "  "])),
            "um yes"
        );
    }

    use crate::config::{LanguageLists, TextConfig};

    fn lists(entries: &[(&str, &[&str])]) -> LanguageLists {
        entries
            .iter()
            .map(|(l, words)| (l.to_string(), strings(words)))
            .collect()
    }

    /// A configuration spelling out every list, so that the tests do not
    /// depend on the built-in ones.
    fn config() -> TextConfig {
        let mut c = TextConfig::default();
        c.fillers.enabled = true;
        c.fillers.universal = Some(strings(&[
            "uh", "uhm", "umm", "ehm", "erm", "ähm", "öhm", "hm", "mhm", "mmm",
        ]));
        c.fillers.languages = lists(&[("en", &["um", "ah", "eh", "er"]), ("de", &["äh", "öh"])]);
        c.repeats.enabled = true;
        c.repeats.min = 2;
        c.repeats.keep = lists(&[
            ("en", &["had", "that", "is", "on", "in"]),
            ("de", &["das", "der", "die"]),
            ("fr", &["nous", "vous"]),
        ]);
        c
    }

    fn clean(text: &str, language: Option<&str>) -> String {
        clean_transcript(text, &Cleanup::new(&config(), language))
    }

    #[test]
    fn handy_comparison_table() {
        // The transcripts of the comparison with Handy in issue #15.
        let rows = [
            (
                "en",
                "Um, so I think we should, um, go.",
                "So I think we should, go.",
            ),
            (
                "en",
                "So uh I was thinking uh about it.",
                "So I was thinking about it.",
            ),
            ("en", "Ummm, I don't know.", "I don't know."),
            ("en", "Hmmm, let me see.", "Let me see."),
            ("en", "Uh... I forgot.", "I forgot."),
            ("en", "Er, the meeting is at ten.", "The meeting is at ten."),
            ("en", "Ah, okay, eh, I see.", "Okay, I see."),
            ("en", "Uh-huh, that's right.", "Uh-huh, that's right."),
            ("en", "Mm-hmm, yes.", "Mm-hmm, yes."),
            (
                "en",
                "I was um- thinking about it.",
                "I was thinking about it.",
            ),
            (
                "en",
                "I I I think the the problem is here.",
                "I think the problem is here.",
            ),
            ("en", "We we need to to fix this.", "We need to fix this."),
            ("en", "I, I, I think so.", "I think so."),
            ("en", "Um. Um. Okay.", "Okay."),
            ("en", "I like it.", "I like it."),
            ("en", "Do you know the way?", "Do you know the way?"),
            (
                "de",
                "Ähm, ich glaube, äh, das ist gut.",
                "Ich glaube, das ist gut.",
            ),
            ("de", "Ääh, das ist halt so.", "Das ist halt so."),
            (
                "de",
                "Ähhm, wir treffen uns um drei Uhr.",
                "Wir treffen uns um drei Uhr.",
            ),
            ("de", "Ich ich ich weiß nicht.", "Ich weiß nicht."),
            ("de", "Das das ist gut.", "Das das ist gut."),
            ("de", "Halt! Stopp.", "Halt! Stopp."),
            ("de", "Hm, öhm, na ja.", "Na ja."),
            ("de", "Äh-äh, so nicht.", "Äh-äh, so nicht."),
            ("de", "Hmm, also, ähm, ja.", "Also, ja."),
            (
                "de",
                "Um ehrlich zu sein, nein.",
                "Um ehrlich zu sein, nein.",
            ),
        ];
        for (language, input, expected) in rows {
            assert_eq!(clean(input, Some(language)), expected, "{input}");
        }
    }

    #[test]
    fn language_fillers_apply_only_in_their_language() {
        let text = "Um, so uh I think, äh, we go.";
        assert_eq!(clean(text, Some("en")), "So I think, äh, we go.");
        assert_eq!(clean(text, Some("de")), "Um, so I think, we go.");
        // An unknown language gets only the sounds that are a word nowhere.
        assert_eq!(clean(text, None), "Um, so I think, äh, we go.");
        assert_eq!(clean(text, Some("auto")), clean(text, None));
        assert_eq!(clean(text, Some("ja")), clean(text, None));
        // Regional and upper-case codes are their language.
        assert_eq!(clean(text, Some("en-US")), clean(text, Some("en")));
        assert_eq!(clean(text, Some("DE_at")), clean(text, Some("de")));
    }

    #[test]
    fn held_sounds_are_their_filler() {
        for filler in [
            "Ummm", "Uum", "UMMMM", "Hmmmm", "Hhm", "Mmmm", "Uhhh", "Ehhm",
        ] {
            let text = format!("{filler}, let me see.");
            assert_eq!(clean(&text, Some("en")), "Let me see.", "{filler}");
        }
        for filler in ["Ääh", "Ähhh", "Ähhm", "Äähmm", "Öhh"] {
            let text = format!("{filler}, das geht.");
            assert_eq!(clean(&text, Some("de")), "Das geht.", "{filler}");
        }
    }

    #[test]
    fn real_words_are_not_held_sounds() {
        // Only vowels, h and m stretch: "err" is a word, "er" a filler.
        for text in [
            "To err is human.",
            "It is 5 mm wide.",
            "Summer is here.",
            "The hum of the fridge.",
            "Hummus and ham.",
            "Ohm's law.",
            "Ahead, the man.",
            "Uhr und Ehre.",
        ] {
            assert_eq!(clean(text, Some("en")), text, "{text}");
            assert_eq!(clean(text, Some("de")), text, "{text}");
        }
        // Letters an entry already doubles may be held longer, not shorter.
        let f = strings(&["mmm", "errr"]);
        assert_eq!(remove_filler_words("mm mmmm err errrr ok", &f), "mm err ok");
    }

    #[test]
    fn hyphenated_interjections_stay_whole() {
        for text in [
            "Uh-huh, right.",
            "Mm-hmm, yes.",
            "Uh-uh, no.",
            "Äh-äh, nein.",
        ] {
            assert_eq!(clean(text, Some("en")), text, "{text}");
            assert_eq!(clean(text, Some("de")), text, "{text}");
        }
        // Listed, they go as one word.
        let mut c = config();
        c.filler_words = strings(&["uh-huh", "mm-hmm"]);
        let cleanup = Cleanup::new(&c, Some("en"));
        assert_eq!(clean_transcript("Uh-huh, right.", &cleanup), "Right.");
        assert_eq!(clean_transcript("So, mm-hmm, yes.", &cleanup), "So, yes.");
    }

    #[test]
    fn repeated_words_collapse() {
        for (input, expected) in [
            ("I I I think so.", "I think so."),
            ("I, I, I think so.", "I think so."),
            ("the the problem", "the problem"),
            ("We we need to to fix this.", "We need to fix this."),
            ("It was was.", "It was."),
            ("Go to to, the end", "Go to, the end"),
            ("(the the) end", "(the) end"),
            ("don't don't do it", "don't do it"),
            // A filler between repeats goes first.
            ("I um I uh I think", "I think"),
        ] {
            assert_eq!(clean(input, Some("en")), expected, "{input}");
        }
        assert_eq!(clean("Ich ich ich weiß.", Some("de")), "Ich weiß.");
        assert_eq!(clean("Je je je sais.", Some("fr")), "Je sais.");
        for kept in [
            "Stop. Stop.",
            "Yes! yes",
            "Room 10 10.",
            "the, (the end)",
            "Uh-huh uh-huh",
            "one two one two",
        ] {
            assert_eq!(clean(kept, Some("en")), kept, "{kept}");
        }
    }

    #[test]
    fn doubles_that_are_correct_speech_stay() {
        assert_eq!(
            clean("He had had enough.", Some("en")),
            "He had had enough."
        );
        assert_eq!(
            clean("I know that that is true.", Some("en")),
            "I know that that is true."
        );
        assert_eq!(
            clean("Die Frau, die die Zeitung liest.", Some("de")),
            "Die Frau, die die Zeitung liest."
        );
        // A stutter on such a word stays as well, unless said three times.
        assert_eq!(clean("Das das ist gut.", Some("de")), "Das das ist gut.");
        assert_eq!(clean("Das das das ist gut.", Some("de")), "Das ist gut.");
        assert_eq!(
            clean("He had had had enough.", Some("en")),
            "He had enough."
        );
        // Each language keeps its own doubles.
        assert_eq!(clean("He had had enough.", Some("de")), "He had enough.");
    }

    #[test]
    fn doubles_are_collapsed_only_where_a_keep_list_exists() {
        for (language, text) in [
            (Some("fr"), "Nous nous sommes vus."),
            (Some("fr"), "Vous vous trompez."),
            (Some("nl"), "Ik denk dat dat goed is."),
            (None, "Ik denk dat dat goed is."),
            (None, "He had had enough."),
            (None, "Das das ist gut."),
            (Some("en"), "What it is is a mess."),
            (Some("en"), "Turn it on on Monday."),
            (Some("en"), "Hand it in in time."),
        ] {
            assert_eq!(clean(text, language), text, "{text}");
        }
        assert_eq!(clean("Ik ik ik denk.", Some("nl")), "Ik denk.");
        assert_eq!(clean("Ik ik ik denk.", None), "Ik denk.");
        // A configured, even empty, list opts the language in.
        let mut c = config();
        c.repeats.keep = lists(&[("nl", &[])]);
        let nl = Cleanup::new(&c, Some("nl"));
        assert_eq!(clean_transcript("Ik ik denk.", &nl), "Ik denk.");
    }

    #[test]
    fn doubles_joined_by_a_comma_need_three() {
        for (language, text) in [
            ("en", "When I got there, there was nobody."),
            ("en", "I told you, you should go."),
            ("en", "If you can, can you send it?"),
            ("de", "Ich nehme den, den du empfohlen hast."),
        ] {
            assert_eq!(clean(text, Some(language)), text, "{text}");
        }
        assert_eq!(clean("I, I, I think so.", Some("en")), "I think so.");
        assert_eq!(clean("I, I think so.", Some("en")), "I, I think so.");
        assert_eq!(clean("I I, I think so.", Some("en")), "I think so.");
    }

    #[test]
    fn spelled_out_numbers_are_never_collapsed() {
        for (language, text) in [
            ("en", "Call nine one one."),
            ("en", "Call nine one one one."),
            ("de", "Eins eins zwei."),
            ("fr", "Un un deux."),
        ] {
            assert_eq!(clean(text, Some(language)), text, "{text}");
        }
    }

    #[test]
    fn abbreviations_and_units_are_not_fillers() {
        for (language, text) in [
            ("en", "We went to the ER last night."),
            ("en", "A 100 Ah battery."),
            ("en", "A 5 um gap."),
            ("en", "The HM Treasury report."),
            ("de", "The HM Treasury report."),
        ] {
            assert_eq!(clean(text, Some(language)), text, "{text}");
        }
        assert_eq!(clean("The, UMMMM, report.", Some("en")), "The, report.");
        assert_eq!(clean("At 10, um, noon.", Some("en")), "At 10, noon.");
        assert_eq!(
            clean("It costs 50 uh dollars.", Some("en")),
            "It costs 50 dollars."
        );
        assert_eq!(
            clean("Ich komme um 3 äh morgen.", Some("de")),
            "Ich komme um 3 morgen."
        );
    }

    #[test]
    fn repeat_threshold_and_switch_come_from_the_config() {
        let mut c = config();
        c.repeats.min = 3;
        let cleanup = Cleanup::new(&c, Some("en"));
        assert_eq!(clean_transcript("the the end", &cleanup), "the the end");
        assert_eq!(clean_transcript("I I I think", &cleanup), "I think");
        assert_eq!(clean_transcript("He had had had it", &cleanup), "He had it");
        c.repeats.enabled = false;
        let cleanup = Cleanup::new(&c, Some("en"));
        assert_eq!(clean_transcript("I I I think", &cleanup), "I I I think");
        // A configured keep list replaces the language's.
        let mut c = config();
        c.repeats.keep = lists(&[("en", &["very"])]);
        let cleanup = Cleanup::new(&c, Some("en"));
        assert_eq!(
            clean_transcript("very very good", &cleanup),
            "very very good"
        );
        assert_eq!(clean_transcript("he had had it", &cleanup), "he had it");
        assert_eq!(
            clean_transcript("Das das", &Cleanup::new(&c, Some("de"))),
            "Das das"
        );
    }

    #[test]
    fn ambiguous_fillers_go_only_when_added() {
        let text = "It was, like, really good, you know. Halt! I mean it.";
        assert_eq!(clean(text, Some("en")), text);
        let mut c = config();
        c.fillers.extra = lists(&[("en", &["like", "you know", "I mean"]), ("de", &["halt"])]);
        let en = Cleanup::new(&c, Some("en"));
        assert_eq!(
            clean_transcript(text, &en),
            "It was, really good. Halt! It."
        );
        let de = Cleanup::new(&c, Some("de"));
        assert_eq!(
            clean_transcript("Das ist halt so, like.", &de),
            "Das ist so, like."
        );
    }

    #[test]
    fn configured_lists_replace_or_extend_the_tiers() {
        let mut c = config();
        c.fillers.universal = Some(strings(&["hm"]));
        c.fillers.languages = lists(&[("en", &["um"])]);
        c.filler_words = strings(&["basically"]);
        let en = Cleanup::new(&c, Some("en"));
        assert_eq!(
            clean_transcript("Uh, um, hmm, basically er done.", &en),
            "Uh, er done."
        );
        // Words listed in text.filler_words go in every language, even with
        // the built-in fillers switched off.
        c.fillers.enabled = false;
        for language in [Some("en"), Some("de"), None] {
            let cleanup = Cleanup::new(&c, language);
            assert_eq!(
                clean_transcript("Um, hmm, basically done.", &cleanup),
                "Um, hmm, done."
            );
        }
    }

    #[test]
    fn built_in_lists_apply_by_default() {
        let defaults = TextConfig::default();
        let unknown = Cleanup::new(&defaults, None);
        for filler in UNIVERSAL_FILLERS {
            assert_eq!(
                clean_transcript(&format!("so {filler} this works"), &unknown),
                "so this works",
                "{filler}"
            );
            assert_eq!(clean_transcript(filler, &unknown), "", "{filler}");
        }
        for (language, fillers) in LANGUAGE_FILLERS {
            let cleanup = Cleanup::new(&defaults, Some(language));
            for filler in *fillers {
                let text = format!("so {filler} this works");
                assert_eq!(
                    clean_transcript(&text, &cleanup),
                    "so this works",
                    "{filler}"
                );
                // Elsewhere it may be a word.
                assert_eq!(clean_transcript(&text, &unknown), text, "{filler}");
            }
        }
        for (language, words) in KEEP_DOUBLES {
            let cleanup = Cleanup::new(&defaults, Some(language));
            for word in *words {
                let text = format!("so {word} {word} works");
                assert_eq!(clean_transcript(&text, &cleanup), text, "{word}");
                assert_eq!(clean_transcript(&text, &unknown), text, "{word}");
            }
        }
        // Ordinary speech is left alone, repeats are collapsed.
        let speech = "Please send the report by Friday.";
        assert_eq!(clean_transcript(speech, &unknown), speech);
        assert_eq!(clean_transcript("I I I think", &unknown), "I think");
    }
}
