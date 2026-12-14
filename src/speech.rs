//! Helpers that turn VAD segments into the audio handed to a model, and
//! split long recordings into chunks a model can take. Pure functions.

use std::ops::Range;

use crate::audio::MODEL_RATE;

/// Shortest chunk when speech is cut at pauses, in seconds: models leave out
/// words or return nothing for much shorter pieces.
pub const MIN_CHUNK_SECS: u32 = 5;
/// Real audio decoded on each side of a chunk cut at pauses, in seconds.
/// Without it, a model may drop the last word before a cut.
pub const CONTEXT_SECS: u32 = 2;
/// Longest stretch of a chunk's own part, in milliseconds, that the words it
/// keeps may leave without a word. VAD cuts every longer silence out of the
/// audio, so in speech-only audio a longer stretch means the model skipped
/// speech it was given: Parakeet v3 now and then leaves out about 10 s of
/// one context window, which the same audio cut a second earlier or later
/// does not.
pub const MAX_WORD_GAP_MS: i64 = 2500;

/// A place where VAD removed the silence between two pieces of speech: the
/// natural place to cut when the audio has to be chunked.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pause {
    /// Offset in the speech-only audio, in samples.
    pub at: usize,
    /// Samples of silence removed there.
    pub len: usize,
}

/// Speech-only audio plus the places where separate segments were joined.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct SpeechAudio {
    pub samples: Vec<f32>,
    pub pauses: Vec<Pause>,
}

impl SpeechAudio {
    /// Use the whole recording as one piece of speech (VAD disabled).
    pub fn whole(samples: Vec<f32>) -> SpeechAudio {
        SpeechAudio {
            samples,
            pauses: Vec::new(),
        }
    }
}

/// Clamp segments to the buffer, sort them and merge the ones that touch or overlap.
pub fn merge_segments(segments: &[Range<usize>], len: usize) -> Vec<Range<usize>> {
    let mut clamped: Vec<Range<usize>> = segments
        .iter()
        .map(|s| s.start.min(len)..s.end.min(len))
        .filter(|s| s.start < s.end)
        .collect();
    clamped.sort_by_key(|s| s.start);
    let mut merged: Vec<Range<usize>> = Vec::with_capacity(clamped.len());
    for seg in clamped {
        match merged.last_mut() {
            Some(last) if seg.start <= last.end => last.end = last.end.max(seg.end),
            _ => merged.push(seg),
        }
    }
    merged
}

/// Keep only the speech segments of `samples`, concatenated.
pub fn extract_speech(samples: &[f32], segments: &[Range<usize>]) -> SpeechAudio {
    let merged = merge_segments(segments, samples.len());
    let mut out = SpeechAudio::default();
    let mut previous_end = None;
    for seg in merged {
        if let Some(end) = previous_end {
            out.pauses.push(Pause {
                at: out.samples.len(),
                len: seg.start - end,
            });
        }
        previous_end = Some(seg.end);
        out.samples.extend_from_slice(&samples[seg]);
    }
    out
}

/// Split `total` samples into chunks of at most `max` samples, cutting at the
/// latest pause that fits and falling back to a hard cut inside long speech.
///
/// No chunk is shorter than `min_len` samples (as long as `total` is not, and
/// `max` is at least twice that): a cut that would leave less at the end is
/// moved back, because models reject or mis-transcribe very short audio.
pub fn plan_chunks(
    total: usize,
    pauses: &[Pause],
    max: usize,
    min_len: usize,
) -> Vec<Range<usize>> {
    if total == 0 {
        return Vec::new();
    }
    if max == 0 || total <= max {
        return vec![0..total];
    }
    let mut chunks = Vec::new();
    let mut start = 0;
    while total - start > max {
        let limit = start + max;
        // This chunk and what follows it both keep at least `min_len` samples.
        let earliest = start + min_len.max(1);
        let latest = limit.min(total.saturating_sub(min_len));
        let end = if earliest <= latest {
            pauses
                .iter()
                .map(|p| p.at)
                .filter(|b| (earliest..=latest).contains(b))
                .max()
                .unwrap_or(latest)
        } else {
            limit
        };
        chunks.push(start..end);
        start = end;
    }
    chunks.push(start..total);
    chunks
}

/// How speech is cut at pauses for a model that takes audio of any length.
/// All lengths in samples.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PauseCuts {
    /// Preferred chunk length.
    pub target: usize,
    /// Longest chunk: where no pause fits, the cut is made inside speech.
    pub max: usize,
    /// Shortest chunk.
    pub min: usize,
}

impl PauseCuts {
    /// Speech up to this length stays in one piece: cutting it would hardly
    /// shorten it, at the cost of a cut.
    pub fn split_above(&self) -> usize {
        (self.target + self.min).min(self.max)
    }
}

/// How well a pause suits a cut for a chunk that starts at `start`: a
/// longer pause is better (up to a second), and so is one near the target.
/// Running over the target costs twice as much as stopping short of it.
/// This is Handy's rule for cutting long recordings.
pub(crate) fn cut_score(pause: &Pause, start: usize, target: usize) -> f64 {
    let secs = |n: usize| n as f64 / MODEL_RATE as f64;
    let goal = start + target;
    let distance = if pause.at > goal {
        0.1 * secs(pause.at - goal)
    } else {
        0.05 * secs(goal - pause.at)
    };
    secs(pause.len).min(1.0) - distance
}

/// Split `total` samples of speech at pauses into chunks of about
/// `cuts.target`, each between `cuts.min` and `cuts.max` long. Where no
/// pause fits, the cut is made at `cuts.max`, or halfway through the rest
/// when that would leave a chunk shorter than `cuts.min`. Speech no longer
/// than [`PauseCuts::split_above`] is one chunk.
pub fn plan_pause_chunks(total: usize, pauses: &[Pause], cuts: &PauseCuts) -> Vec<Range<usize>> {
    if total == 0 {
        return Vec::new();
    }
    let min = cuts.min.max(1);
    let mut chunks = Vec::new();
    let mut start = 0;
    while total - start > cuts.split_above().max(1) {
        // This chunk and the rest after it both keep at least `min`.
        let earliest = start + min;
        let latest = (start + cuts.max).min(total.saturating_sub(min));
        let best = pauses
            .iter()
            .filter(|p| p.at >= earliest && p.at <= latest)
            .max_by(|a, b| {
                cut_score(a, start, cuts.target)
                    .total_cmp(&cut_score(b, start, cuts.target))
                    .then(a.at.cmp(&b.at))
            });
        let end = match best {
            Some(pause) => pause.at,
            None if start + cuts.max.max(1) + min <= total => start + cuts.max.max(1),
            None => start + ((total - start) / 2).max(1),
        };
        chunks.push(start..end);
        start = end;
    }
    chunks.push(start..total);
    chunks
}

/// `chunk` widened by up to `context` samples of the neighbouring audio on
/// each side, within `total`.
pub fn with_context(chunk: &Range<usize>, total: usize, context: usize) -> Range<usize> {
    chunk.start.saturating_sub(context)..chunk.end.saturating_add(context).min(total)
}

/// A word of a transcript with its time, in milliseconds from the start of
/// the audio it was decoded from.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct TimedWord {
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
}

/// The words a chunk keeps when it was decoded with context: those whose
/// midpoint lies in the chunk's own part `own` of the `total` samples.
/// `window_start` is where the decoded audio started. A word in the context
/// belongs to the neighbouring chunk, which keeps it, so every word is kept
/// exactly once; the first and the last chunk also keep words that stick out
/// at the outer edges.
pub fn own_words<'a>(
    words: &'a [TimedWord],
    window_start: usize,
    own: &Range<usize>,
    total: usize,
) -> impl Iterator<Item = &'a str> + 'a {
    kept_words(words, window_start, own, total).map(|w| w.text.as_str())
}

/// The timed words behind [`own_words`].
fn kept_words<'a>(
    words: &'a [TimedWord],
    window_start: usize,
    own: &Range<usize>,
    total: usize,
) -> impl Iterator<Item = &'a TimedWord> + 'a {
    let (own, window_start) = (own.clone(), window_start as i64);
    let rate = i64::from(MODEL_RATE);
    words
        .iter()
        .filter(move |w| {
            // In samples, rounded down: (start + end) / 2 ms.
            let mid = window_start + (w.start_ms + w.end_ms) * rate / 2000;
            (own.start == 0 || mid >= own.start as i64)
                && (own.end >= total || mid < own.end as i64)
        })
        .filter(|w| !w.text.trim().is_empty())
}

/// Whether the words a chunk keeps (see [`own_words`]) leave more than
/// [`MAX_WORD_GAP_MS`] of its own part `own` without a word: at its start,
/// between two words or at its end. Only meaningful for speech-only audio.
pub fn skips_speech(
    words: &[TimedWord],
    window_start: usize,
    own: &Range<usize>,
    total: usize,
) -> bool {
    // A sample offset in milliseconds from the start of the decoded window.
    let ms = |at: usize| at.saturating_sub(window_start) as i64 * 1000 / i64::from(MODEL_RATE);
    let mut covered = ms(own.start);
    for w in kept_words(words, window_start, own, total) {
        if w.start_ms - covered > MAX_WORD_GAP_MS {
            return true;
        }
        covered = covered.max(w.end_ms);
    }
    ms(own.end) - covered > MAX_WORD_GAP_MS
}

/// Why a run lost speech it was given, `None` when it did not: it came back
/// empty, or `skips_speech` says its words leave a long stretch of speech
/// without a word (asked only when the run returned text).
pub fn lost_speech(text: &str, skips_speech: impl FnOnce() -> bool) -> Option<&'static str> {
    if text.trim().is_empty() {
        Some("came back empty")
    } else if skips_speech() {
        Some("skipped speech")
    } else {
        None
    }
}

/// Why one run over a whole recording of `total` samples, decoded without
/// VAD, is to be decoded again on the speech VAD finds in it (`speech`,
/// segments of the recording), `None` when it is kept: [`lost_speech`],
/// where a run with timed `words` skipped speech when they leave more than
/// [`MAX_WORD_GAP_MS`] of the speech without a word, as [`skips_speech`]
/// judges a chunk of speech-only audio. Without `words` only an empty run
/// is decoded again. A recording without speech never is.
pub fn recording_lost_speech(
    text: &str,
    words: Option<&[TimedWord]>,
    speech: &[Range<usize>],
    total: usize,
) -> Option<&'static str> {
    let speech = merge_segments(speech, total);
    if speech.is_empty() {
        return None;
    }
    lost_speech(text, || {
        words.is_some_and(|words| {
            let in_speech = words_in_speech(words, &speech);
            let len = speech.iter().map(|s| s.len()).sum();
            skips_speech(&in_speech, 0, &(0..len), len)
        })
    })
}

/// `words` timed in a recording, timed instead in the speech-only audio cut
/// from it (`speech`, merged segments): what lies outside the speech takes
/// no time.
fn words_in_speech(words: &[TimedWord], speech: &[Range<usize>]) -> Vec<TimedWord> {
    let rate = i64::from(MODEL_RATE);
    let in_speech = |ms: i64| {
        let at = (ms.max(0) * rate / 1000) as usize;
        let offset: usize = speech
            .iter()
            .map(|s| at.clamp(s.start, s.end) - s.start)
            .sum();
        offset as i64 * 1000 / rate
    };
    words
        .iter()
        .map(|w| TimedWord {
            start_ms: in_speech(w.start_ms),
            end_ms: in_speech(w.end_ms),
            text: w.text.clone(),
        })
        .collect()
}

pub fn spaceless_script(c: char) -> bool {
    matches!(c,
        '\u{0E00}'..='\u{0EFF}'
        | '\u{1000}'..='\u{109F}'
        | '\u{1780}'..='\u{17FF}'
        | '\u{3000}'..='\u{30FF}'
        | '\u{3400}'..='\u{4DBF}'
        | '\u{4E00}'..='\u{9FFF}'
        | '\u{F900}'..='\u{FAFF}'
        | '\u{FF00}'..='\u{FFEF}')
}

/// Append `next` to `out`, keeping the model's own spacing; a space is added
/// only between two pieces that carry none and are not written without spaces.
pub fn join_text(out: &mut String, next: &str) {
    if next.is_empty() {
        return;
    }
    if let (Some(last), Some(first)) = (out.chars().next_back(), next.chars().next()) {
        if !last.is_whitespace()
            && !first.is_whitespace()
            && !spaceless_script(last)
            && !spaceless_script(first)
        {
            out.push(' ');
        }
    }
    out.push_str(next);
}

/// Pad very short audio with trailing silence; several models reject or
/// mis-transcribe clips shorter than about a second.
pub fn pad_to_min(mut samples: Vec<f32>, min_len: usize) -> Vec<f32> {
    if !samples.is_empty() && samples.len() < min_len {
        samples.resize(min_len, 0.0);
    }
    samples
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Pauses at these offsets, of no length.
    fn at(offsets: &[usize]) -> Vec<Pause> {
        offsets.iter().map(|&at| Pause { at, len: 0 }).collect()
    }

    #[test]
    fn merges_overlapping_and_clamps() {
        assert_eq!(
            merge_segments(&[20..30, 0..10, 8..15, 15..18, 90..500, 300..400], 100),
            vec![0..18, 20..30, 90..100]
        );
        assert!(merge_segments(&[], 100).is_empty());
        assert!(merge_segments(&[5..5, 200..300], 100).is_empty());
    }

    #[test]
    fn extracts_speech_and_records_joins() {
        let samples: Vec<f32> = (0..10).map(|i| i as f32).collect();
        let s = extract_speech(&samples, &[1..3, 6..9]);
        assert_eq!(s.samples, vec![1.0, 2.0, 6.0, 7.0, 8.0]);
        assert_eq!(s.pauses, vec![Pause { at: 2, len: 3 }]);

        let s = extract_speech(&samples, &[2..4]);
        assert_eq!(s.samples, vec![2.0, 3.0]);
        assert!(s.pauses.is_empty());

        assert_eq!(extract_speech(&samples, &[]), SpeechAudio::default());
    }

    #[test]
    fn short_audio_is_one_chunk() {
        assert_eq!(plan_chunks(100, &at(&[40]), 100, 0), vec![0..100]);
        assert_eq!(plan_chunks(100, &at(&[40]), 0, 0), vec![0..100]);
        assert!(plan_chunks(0, &at(&[]), 10, 0).is_empty());
        // Shorter than the minimum: still one chunk; the caller pads it.
        assert_eq!(plan_chunks(30, &at(&[]), 100, 50), vec![0..30]);
    }

    #[test]
    fn chunks_cut_at_pauses() {
        assert_eq!(
            plan_chunks(250, &at(&[60, 90, 140, 200]), 100, 0),
            vec![0..90, 90..140, 140..200, 200..250]
        );
    }

    #[test]
    fn hard_cut_when_no_pause_fits() {
        assert_eq!(
            plan_chunks(250, &at(&[]), 100, 0),
            vec![0..100, 100..200, 200..250]
        );
        assert_eq!(
            plan_chunks(250, &at(&[230]), 100, 0),
            vec![0..100, 100..200, 200..250]
        );
        // A pause exactly at the limit is used; unsorted, repeated and
        // out-of-range pauses do no harm.
        assert_eq!(
            plan_chunks(150, &at(&[100]), 100, 0),
            vec![0..100, 100..150]
        );
        assert_eq!(
            plan_chunks(250, &at(&[200, 90, 90, 0, 250, 900]), 100, 0),
            vec![0..90, 90..190, 190..250]
        );
    }

    #[test]
    fn chunks_cover_everything_without_overlap() {
        let offsets = [37, 120, 121, 480, 733, 900];
        for max in [1, 50, 99, 333, 1000] {
            let chunks = plan_chunks(1000, &at(&offsets), max, 0);
            assert_eq!(chunks.first().unwrap().start, 0);
            assert_eq!(chunks.last().unwrap().end, 1000);
            for pair in chunks.windows(2) {
                assert_eq!(pair[0].end, pair[1].start);
            }
            assert!(chunks.iter().all(|c| c.len() <= max && !c.is_empty()));
        }
    }

    #[test]
    fn no_chunk_is_shorter_than_the_minimum() {
        // A hard cut at the limit would leave 10 samples; the cut moves back.
        assert_eq!(
            plan_chunks(1010, &at(&[]), 1000, 100),
            vec![0..910, 910..1010]
        );
        // A pause is used when both sides of it are long enough.
        assert_eq!(
            plan_chunks(1500, &at(&[30, 990]), 1000, 100),
            vec![0..990, 990..1500]
        );
        assert_eq!(
            plan_chunks(1050, &at(&[30, 990]), 1000, 100),
            vec![0..950, 950..1050]
        );

        let offsets = [5, 995, 1005, 1995, 2040];
        for total in [1001, 1099, 1100, 1101, 1999, 2000, 2001, 2050, 5000] {
            for cuts in [&offsets[..], &offsets[..0]] {
                let chunks = plan_chunks(total, &at(cuts), 1000, 100);
                assert_eq!(chunks.first().unwrap().start, 0);
                assert_eq!(chunks.last().unwrap().end, total);
                for pair in chunks.windows(2) {
                    assert_eq!(pair[0].end, pair[1].start);
                }
                assert!(
                    chunks.iter().all(|c| (100..=1000).contains(&c.len())),
                    "{total}: {chunks:?}"
                );
            }
        }
        // A limit below twice the minimum cannot keep it; the cuts stay hard.
        assert_eq!(
            plan_chunks(25, &at(&[]), 10, 8),
            vec![0..10, 10..20, 20..25]
        );
    }

    /// Samples in `secs` seconds.
    fn s(secs: f64) -> usize {
        (secs * MODEL_RATE as f64).round() as usize
    }

    fn pause(at: f64, len: f64) -> Pause {
        Pause {
            at: s(at),
            len: s(len),
        }
    }

    /// Chunks between whole seconds.
    fn secs(chunks: &[(f64, f64)]) -> Vec<Range<usize>> {
        chunks.iter().map(|&(a, b)| s(a)..s(b)).collect()
    }

    /// Values of the tests' own, not the configured ones.
    const CUTS: PauseCuts = PauseCuts {
        target: 10 * MODEL_RATE as usize,
        max: 16 * MODEL_RATE as usize,
        min: 3 * MODEL_RATE as usize,
    };

    #[test]
    fn speech_up_to_target_plus_minimum_stays_whole() {
        assert_eq!(CUTS.split_above(), s(13.0));
        // Never above the maximum.
        let tight = PauseCuts {
            max: s(11.0),
            ..CUTS
        };
        assert_eq!(tight.split_above(), s(11.0));

        let pauses = [pause(4.0, 1.0), pause(9.0, 1.0)];
        assert_eq!(
            plan_pause_chunks(s(13.0), &pauses, &CUTS),
            secs(&[(0.0, 13.0)])
        );
        assert_eq!(plan_pause_chunks(s(2.0), &[], &CUTS), secs(&[(0.0, 2.0)]));
        assert!(plan_pause_chunks(0, &pauses, &CUTS).is_empty());
        assert_eq!(plan_pause_chunks(s(13.0) + 1, &pauses, &CUTS).len(), 2);
    }

    #[test]
    fn cuts_at_the_pause_nearest_the_target() {
        // From 0 the target is 10 s: 9 s is as near as 11 s, and stopping
        // short costs less than running over.
        let pauses = [
            pause(9.0, 0.5),
            pause(11.0, 0.5),
            pause(21.0, 0.5),
            pause(33.0, 0.5),
        ];
        assert_eq!(
            plan_pause_chunks(s(40.0), &pauses, &CUTS),
            secs(&[(0.0, 9.0), (9.0, 21.0), (21.0, 33.0), (33.0, 40.0)])
        );
    }

    #[test]
    fn a_long_pause_beats_a_short_one_nearer_the_target() {
        let pauses = [pause(9.0, 0.3), pause(12.0, 1.5), pause(13.0, 0.3)];
        assert_eq!(
            plan_pause_chunks(s(20.0), &pauses, &CUTS),
            secs(&[(0.0, 12.0), (12.0, 20.0)])
        );
        // Up to a second; beyond it only the distance counts.
        let pauses = [pause(11.0, 1.0), pause(12.0, 9.0)];
        assert_eq!(
            plan_pause_chunks(s(20.0), &pauses, &CUTS),
            secs(&[(0.0, 11.0), (11.0, 20.0)])
        );
    }

    #[test]
    fn hard_cut_at_the_maximum_without_a_pause() {
        assert_eq!(
            plan_pause_chunks(s(40.0), &[], &CUTS),
            secs(&[(0.0, 16.0), (16.0, 32.0), (32.0, 40.0)])
        );
        // Pauses too early, too late or leaving too little at the end are
        // not used.
        let pauses = [pause(2.0, 1.0), pause(17.0, 1.0), pause(18.5, 1.0)];
        assert_eq!(
            plan_pause_chunks(s(20.0), &pauses, &CUTS),
            secs(&[(0.0, 16.0), (16.0, 20.0)])
        );
    }

    #[test]
    fn a_hard_cut_leaving_too_little_goes_halfway() {
        // After 16 s, 14 s remain: a cut at the maximum would leave 0.
        assert_eq!(
            plan_pause_chunks(s(30.0), &[], &CUTS),
            secs(&[(0.0, 16.0), (16.0, 23.0), (23.0, 30.0)])
        );
        assert_eq!(
            plan_pause_chunks(s(14.0), &[], &CUTS),
            secs(&[(0.0, 7.0), (7.0, 14.0)])
        );
    }

    #[test]
    fn pause_chunks_cover_everything_within_the_limits() {
        let mut pauses = Vec::new();
        let mut x = 0.7;
        while x < 200.0 {
            pauses.push(pause(x, (x * 7.0) % 1.3));
            x += 0.4 + (x * 13.0) % 9.0;
        }
        for total in [14.0, 16.5, 19.0, 26.0, 31.9, 47.0, 99.0, 200.0] {
            for list in [&pauses[..], &pauses[..0], &pauses[..3]] {
                let chunks = plan_pause_chunks(s(total), list, &CUTS);
                assert_eq!(chunks.first().unwrap().start, 0);
                assert_eq!(chunks.last().unwrap().end, s(total));
                for pair in chunks.windows(2) {
                    assert_eq!(pair[0].end, pair[1].start);
                }
                assert!(
                    chunks
                        .iter()
                        .all(|c| (CUTS.min..=CUTS.max).contains(&c.len())),
                    "{total}: {chunks:?}"
                );
            }
        }
    }

    #[test]
    fn context_stays_within_the_audio() {
        assert_eq!(with_context(&(10..20), 100, 5), 5..25);
        assert_eq!(with_context(&(3..20), 100, 5), 0..25);
        assert_eq!(with_context(&(80..98), 100, 5), 75..100);
        assert_eq!(with_context(&(0..100), 100, 5), 0..100);
    }

    fn word(start: f64, end: f64, text: &str) -> TimedWord {
        TimedWord {
            start_ms: (start * 1000.0) as i64,
            end_ms: (end * 1000.0) as i64,
            text: text.to_string(),
        }
    }

    #[test]
    fn a_chunk_keeps_the_words_centred_in_its_own_part() {
        // Own part 10-20 s of 40 s, decoded from 8 s to 22 s.
        let words = [
            word(0.5, 1.0, "before"),
            word(1.7, 2.2, "straddles-start"),
            word(1.8, 2.4, " first,"),
            word(6.0, 6.5, "middle"),
            word(11.5, 12.1, "last."),
            word(11.8, 12.4, "straddles-end"),
            word(6.6, 6.9, "  "),
            word(13.0, 13.5, "after"),
        ];
        let kept: Vec<&str> = own_words(&words, s(8.0), &(s(10.0)..s(20.0)), s(40.0)).collect();
        assert_eq!(kept, vec![" first,", "middle", "last."]);

        // The first and last chunk keep what sticks out at the outer edge.
        let edge = [word(0.0, 0.1, "start"), word(14.0, 14.5, "end")];
        let kept: Vec<&str> = own_words(&edge, 0, &(0..s(10.0)), s(10.0)).collect();
        assert_eq!(kept, vec!["start", "end"]);
    }

    /// Words of 0.5 s every 0.7 s from `from` to `to` seconds; the last one
    /// ends at `to`.
    fn speech(from: f64, to: f64) -> Vec<TimedWord> {
        let mut words = Vec::new();
        let mut t = from;
        while t + 0.5 < to {
            words.push(word(t, t + 0.5, "w"));
            t += 0.7;
        }
        words.push(word(to - 0.5, to, "w"));
        words
    }

    /// Seconds of a gap just over and just under the longest allowed one.
    fn gaps() -> (f64, f64) {
        let max = MAX_WORD_GAP_MS as f64 / 1000.0;
        (max + 0.3, max - 0.3)
    }

    #[test]
    fn steady_speech_skips_nothing() {
        // Own part 10-30 s of 60 s, decoded from 8 s to 32 s: window times.
        let own = s(10.0)..s(30.0);
        assert!(!skips_speech(&speech(0.0, 24.0), s(8.0), &own, s(60.0)));
        // The first and last chunk, decoded with context on one side only.
        let (first, last) = (0..s(20.0), s(20.0)..s(40.0));
        assert!(!skips_speech(&speech(0.0, 22.0), 0, &first, s(40.0)));
        assert!(!skips_speech(&speech(0.0, 22.0), s(18.0), &last, s(40.0)));
    }

    #[test]
    fn a_gap_inside_the_own_part_is_skipped_speech() {
        let (long, short) = gaps();
        let own = s(10.0)..s(30.0);
        for (gap, skipped) in [(long, true), (short, false)] {
            // Window times: the own part is 2-22 s.
            let mut words = speech(0.0, 10.0);
            words.extend(speech(10.0 + gap, 24.0));
            assert_eq!(
                skips_speech(&words, s(8.0), &own, s(60.0)),
                skipped,
                "gap of {gap}s"
            );
        }
    }

    #[test]
    fn a_gap_at_either_end_of_the_own_part_is_skipped_speech() {
        let (long, short) = gaps();
        let own = s(10.0)..s(30.0);
        for (gap, skipped) in [(long, true), (short, false)] {
            // Nothing at the start of the own part (2 s in the window); the
            // words before it are the previous chunk's.
            let late = speech(2.0 + gap, 24.0);
            let mut words = vec![word(0.2, 0.7, "before"), word(1.0, 1.5, "before")];
            words.extend(late);
            assert_eq!(skips_speech(&words, s(8.0), &own, s(60.0)), skipped);
            // Nothing at its end (22 s); the words after it are the next chunk's.
            let mut words = speech(0.0, 22.0 - gap);
            words.extend([word(22.5, 23.0, "after"), word(23.2, 23.7, "after")]);
            assert_eq!(skips_speech(&words, s(8.0), &own, s(60.0)), skipped);
        }
        // No word at all, or only blank ones.
        assert!(skips_speech(&[], s(8.0), &own, s(60.0)));
        let blank = [word(5.0, 5.5, " "), word(15.0, 15.5, "")];
        assert!(skips_speech(&blank, s(8.0), &own, s(60.0)));
    }

    #[test]
    fn words_owned_by_neighbours_do_not_fill_a_gap() {
        let (long, _) = gaps();
        let own = s(10.0)..s(30.0);
        // Steady speech in the context on both sides, but the own part (2-22 s
        // in the window) has a hole at its start and at its end.
        let mut words = speech(0.0, 2.0);
        words.extend(speech(2.0 + long, 22.0 - long));
        words.extend(speech(22.0, 24.0));
        assert!(skips_speech(&words, s(8.0), &own, s(60.0)));
        // Words only in the own part are enough: the context is the
        // neighbours' to fill.
        assert!(!skips_speech(&speech(2.0, 22.0), s(8.0), &own, s(60.0)));
    }

    #[test]
    fn a_run_lost_speech_when_empty_or_skipping_speech() {
        assert_eq!(lost_speech(" ", || unreachable!()), Some("came back empty"));
        assert_eq!(lost_speech("text", || true), Some("skipped speech"));
        assert_eq!(lost_speech("text", || false), None);
    }

    #[test]
    fn a_whole_recording_without_speech_is_never_decoded_again() {
        let total = s(12.0);
        for segments in [vec![], vec![s(13.0)..s(14.0)], vec![s(5.0)..s(5.0)]] {
            assert_eq!(recording_lost_speech("", None, &segments, total), None);
            assert_eq!(recording_lost_speech("", Some(&[]), &segments, total), None);
        }
    }

    #[test]
    fn a_whole_recording_that_came_back_empty_is_decoded_again() {
        let segments = [s(0.5)..s(11.5)];
        for words in [None, Some(&[][..])] {
            assert_eq!(
                recording_lost_speech(" ", words, &segments, s(12.0)),
                Some("came back empty")
            );
        }
    }

    #[test]
    fn silence_between_the_speech_is_no_skipped_speech() {
        // Speech at 1-5 s and 11-15 s of 16 s, every word of it heard: the
        // 6 s without a word are silence.
        let segments = [s(1.0)..s(5.0), s(11.0)..s(15.0)];
        let mut words = speech(1.0, 5.0);
        words.extend(speech(11.0, 15.0));
        assert_eq!(
            recording_lost_speech("text", Some(&words), &segments, s(16.0)),
            None
        );
        // Without word times a run with text is kept.
        assert_eq!(
            recording_lost_speech("text", None, &segments, s(16.0)),
            None
        );
    }

    #[test]
    fn a_long_stretch_of_speech_without_a_word_is_skipped_speech() {
        let (long, short) = gaps();
        for (gap, lost) in [(long, Some("skipped speech")), (short, None)] {
            // Speech at 1-12 s, split by a pause at 5-6 s; nothing heard of
            // the speech that ends the first segment and starts the second.
            let segments = [s(1.0)..s(5.0), s(6.0)..s(12.0)];
            let mut words = speech(1.0, 5.0 - gap / 2.0);
            words.extend(speech(6.0 + gap / 2.0, 12.0));
            assert_eq!(
                recording_lost_speech("text", Some(&words), &segments, s(13.0)),
                lost,
                "gap of {gap}s"
            );
            // Nothing heard of the first sentence.
            let words = speech(1.0 + gap, 12.0);
            assert_eq!(
                recording_lost_speech("text", Some(&words), &segments, s(13.0)),
                lost,
                "gap of {gap}s at the start"
            );
            // Nor of the last.
            let words = speech(1.0, 12.0 - gap);
            assert_eq!(
                recording_lost_speech("text", Some(&words), &segments, s(13.0)),
                lost,
                "gap of {gap}s at the end"
            );
        }
    }

    fn joined(pieces: &[&str]) -> String {
        let mut out = String::new();
        for p in pieces {
            join_text(&mut out, p);
        }
        out.trim().to_string()
    }

    #[test]
    fn pieces_are_joined_as_the_model_spaced_them() {
        assert_eq!(joined(&["hello", "world."]), "hello world.");
        assert_eq!(joined(&[" hello", " world."]), "hello world.");
        assert_eq!(joined(&["hello ", "world."]), "hello world.");
        assert_eq!(joined(&["今日", "は", "良い"]), "今日は良い");
        assert_eq!(
            joined(&["今日は良い天気です", "明日は"]),
            "今日は良い天気です明日は"
        );
        assert_eq!(joined(&["안녕", "하세요"]), "안녕 하세요");
    }

    #[test]
    fn owned_words_join_with_and_without_spaces() {
        let bare = [word(0.0, 0.2, "hello"), word(0.3, 0.5, "world.")];
        assert_eq!(
            joined(&own_words(&bare, 0, &(0..s(1.0)), s(1.0)).collect::<Vec<_>>()),
            "hello world."
        );
        let unspaced = [word(0.0, 0.2, "今日"), word(0.3, 0.4, "は")];
        assert_eq!(
            joined(&own_words(&unspaced, 0, &(0..s(1.0)), s(1.0)).collect::<Vec<_>>()),
            "今日は"
        );
    }

    #[test]
    fn words_decoded_twice_in_the_context_are_kept_once() {
        // One word every 0.7 s, each 0.5 s long, over 60 s of speech.
        let total = s(60.0);
        let all: Vec<TimedWord> = (0..85)
            .map(|i| {
                let t = i as f64 * 0.7;
                word(t, t + 0.5, &format!("w{i}"))
            })
            .collect();
        let pauses = [pause(9.6, 0.4), pause(22.1, 0.6), pause(37.0, 0.5)];
        let chunks = plan_pause_chunks(total, &pauses, &CUTS);
        assert!(chunks.len() > 2);
        let mut joined = Vec::new();
        for chunk in &chunks {
            let window = with_context(chunk, total, s(2.0));
            // What the model returns for the window: every word in it, even
            // partly, timed from the window's start.
            let heard: Vec<TimedWord> = all
                .iter()
                .filter(|w| s(w.end_ms as f64 / 1000.0) > window.start)
                .filter(|w| s(w.start_ms as f64 / 1000.0) < window.end)
                .map(|w| TimedWord {
                    start_ms: (w.start_ms - (window.start * 1000 / MODEL_RATE as usize) as i64)
                        .max(0),
                    end_ms: w.end_ms - (window.start * 1000 / MODEL_RATE as usize) as i64,
                    text: w.text.clone(),
                })
                .collect();
            joined.extend(own_words(&heard, window.start, chunk, total).map(str::to_string));
        }
        let expected: Vec<String> = all.iter().map(|w| w.text.clone()).collect();
        assert_eq!(joined, expected);
    }

    #[test]
    fn pads_only_short_non_empty_audio() {
        assert_eq!(pad_to_min(vec![1.0; 3], 5), vec![1.0, 1.0, 1.0, 0.0, 0.0]);
        assert_eq!(pad_to_min(vec![1.0; 7], 5).len(), 7);
        assert!(pad_to_min(Vec::new(), 5).is_empty());
    }
}
