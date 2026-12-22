//! Model catalog (the GGUF models Handy offers, plus the models the
//! configuration defines under `models.custom`), model references from the
//! config, and resumable downloads from Hugging Face.

use std::collections::BTreeMap;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use ureq::ResponseExt;

use crate::config::{expand_tilde, plain_http_host, CustomModel};

/// Slimmed copy of Handy's catalog, embedded at build time.
const CATALOG_JSON: &str = include_str!("../assets/catalog.json");

/// Silero VAD weights (MIT), shipped inside the binary so VAD works offline.
const SILERO_VAD: &[u8] = include_bytes!("../assets/silero-vad-v6.2-F32.gguf");
const SILERO_VAD_FILE: &str = "silero-vad-v6.2-F32.gguf";

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct CatalogFile {
    pub filename: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct ModelCapabilities {
    pub streaming: bool,
    pub translate: bool,
    pub language_detection: bool,
    pub timestamps: bool,
}

#[derive(Debug, Clone, Deserialize, PartialEq)]
pub struct CatalogModel {
    pub id: String,
    pub name: String,
    pub description: String,
    pub repository: String,
    pub revision: String,
    pub license: String,
    pub family: String,
    pub parameters: String,
    pub languages: Vec<String>,
    pub capabilities: ModelCapabilities,
    /// Default quantization.
    pub quant: String,
    /// `asr`, `vad`, `langid`, `diarize` or `turn` (end-of-turn detection).
    pub role: String,
    /// Shown in Handy's main model list (as opposed to "all models").
    pub curated: bool,
    pub files: BTreeMap<String, CatalogFile>,
    /// Defined in the configuration (`models.custom`) rather than shipped.
    #[serde(skip)]
    pub custom: bool,
}

impl CatalogModel {
    /// Where `file` of this model is stored. A configured model gets a
    /// directory of its own: its file names (`ggml-model.bin`) need not be
    /// unique across repositories.
    pub fn file_path(&self, models_dir: &Path, file: &CatalogFile) -> PathBuf {
        if self.custom {
            models_dir.join(&self.id).join(&file.filename)
        } else {
            models_dir.join(&file.filename)
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub struct Catalog {
    pub models: Vec<CatalogModel>,
}

/// How a profile names its model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelRef {
    /// Catalog id with an optional quantization (`whisper-small:Q5_K_M`).
    Catalog { id: String, quant: Option<String> },
    /// A model file on disk (custom GGUF, whisper.cpp `.bin`, ...).
    Path(PathBuf),
}

impl ModelRef {
    pub fn parse(text: &str) -> ModelRef {
        let t = text.trim();
        let lower = t.to_ascii_lowercase();
        if t.contains('/')
            || t.starts_with('~')
            || t.starts_with('.')
            || lower.ends_with(".gguf")
            || lower.ends_with(".bin")
        {
            return ModelRef::Path(expand_tilde(Path::new(t)));
        }
        match t.split_once(':') {
            Some((id, quant)) if !quant.is_empty() => ModelRef::Catalog {
                id: id.to_string(),
                quant: Some(quant.to_string()),
            },
            _ => ModelRef::Catalog {
                id: t.trim_end_matches(':').to_string(),
                quant: None,
            },
        }
    }
}

/// Where to fetch a missing model from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadSource {
    pub url: String,
    pub size: u64,
    pub sha256: String,
}

/// A model reference resolved to a file path.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModel {
    /// What the user wrote, normalized (`whisper-small:Q8_0` or the path).
    pub label: String,
    pub path: PathBuf,
    /// `None` for plain file paths.
    pub download: Option<DownloadSource>,
}

impl ResolvedModel {
    pub fn is_present(&self) -> bool {
        self.path.is_file()
    }
}

impl Catalog {
    pub fn embedded() -> Catalog {
        serde_json::from_str(CATALOG_JSON).expect("embedded catalog is valid JSON")
    }

    /// The catalog plus the models of `models.custom`, which profiles and
    /// `diktat models` then name like any other.
    pub fn with_custom(mut self, custom: &BTreeMap<String, CustomModel>) -> Result<Catalog> {
        for (id, entry) in custom {
            let model =
                custom_model(id, entry).with_context(|| format!("models.custom: `{id}`"))?;
            if let Some(other) = self.find(id) {
                if other.custom {
                    bail!("models.custom: `{id}` and `{}` are the same id", other.id);
                }
                bail!("models.custom: `{id}` is a catalog model; give this one another id");
            }
            self.models.push(model);
        }
        Ok(self)
    }

    pub fn find(&self, id: &str) -> Option<&CatalogModel> {
        self.models.iter().find(|m| m.id.eq_ignore_ascii_case(id))
    }

    /// Speech-to-text models, curated ones first.
    pub fn asr_models(&self, include_all: bool) -> Vec<&CatalogModel> {
        self.models
            .iter()
            .filter(|m| m.role == "asr" && (include_all || m.curated))
            .collect()
    }

    pub fn resolve(
        &self,
        reference: &ModelRef,
        models_dir: &Path,
        hf_endpoint: &str,
    ) -> Result<ResolvedModel> {
        match reference {
            ModelRef::Path(path) => Ok(ResolvedModel {
                label: path.display().to_string(),
                path: path.clone(),
                download: None,
            }),
            ModelRef::Catalog { id, quant } => {
                let model = self.find(id).ok_or_else(|| {
                    let hints = self.suggestions(id);
                    if hints.is_empty() {
                        anyhow!(
                            "unknown model `{id}` (see `diktat models list --all`; \
                             other Hugging Face models can be added under `models.custom`)"
                        )
                    } else {
                        anyhow!(
                            "unknown model `{id}`; did you mean {}? (other Hugging Face \
                             models can be added under `models.custom`)",
                            hints.join(", ")
                        )
                    }
                })?;
                if model.role != "asr" {
                    bail!(
                        "model `{}` is a {} model, not a speech-to-text model",
                        model.id,
                        model.role
                    );
                }
                let quant_name = quant.as_deref().unwrap_or(&model.quant);
                let (quant_key, file) = model
                    .files
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case(quant_name))
                    .ok_or_else(|| {
                        anyhow!(
                            "model `{}` has no `{quant_name}` file (available: {})",
                            model.id,
                            model.files.keys().cloned().collect::<Vec<_>>().join(", ")
                        )
                    })?;
                // Shipped entries are always verified; a model the user
                // defined may leave out what is not known.
                if !model.custom && (file.size == 0 || !is_sha256(&file.sha256)) {
                    bail!(
                        "catalog entry `{}:{quant_key}` has no size or SHA-256 checksum, \
                         so its download cannot be verified",
                        model.id
                    );
                }
                Ok(ResolvedModel {
                    label: format!("{}:{}", model.id, quant_key),
                    path: model.file_path(models_dir, file),
                    download: Some(DownloadSource {
                        url: format!(
                            "{}/{}/resolve/{}/{}",
                            hf_endpoint.trim_end_matches('/'),
                            model.repository,
                            model.revision,
                            file.filename
                        ),
                        size: file.size,
                        sha256: file.sha256.clone(),
                    }),
                })
            }
        }
    }

    fn suggestions(&self, id: &str) -> Vec<String> {
        let needle = id.to_ascii_lowercase();
        let first = needle
            .split(['-', '_', '.'])
            .next()
            .unwrap_or("")
            .to_string();
        self.models
            .iter()
            .filter(|m| m.role == "asr")
            .filter(|m| {
                let mid = m.id.to_ascii_lowercase();
                mid.contains(&needle) || (first.len() >= 3 && mid.contains(&first))
            })
            .take(6)
            .map(|m| format!("`{}`", m.id))
            .collect()
    }
}

/// 64 hexadecimal digits.
fn is_sha256(text: &str) -> bool {
    text.len() == 64 && text.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Letters, digits, `.`, `_` and `-`: safe in a file name and in a URL path.
fn is_plain_name(text: &str) -> bool {
    !text.is_empty()
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
}

/// A `models.custom` entry as a catalog model.
fn custom_model(id: &str, entry: &CustomModel) -> Result<CatalogModel> {
    let parsed = ModelRef::parse(id);
    let named = matches!(&parsed, ModelRef::Catalog { id: i, quant: None } if i == id);
    if !is_plain_name(id) || !named {
        bail!(
            "ids may only contain letters, digits, `.`, `_` and `-`, and must not \
             look like a file name (`.bin`, `.gguf`)"
        );
    }
    let repository = entry.repository.trim();
    match repository.split_once('/') {
        Some((owner, name)) if is_plain_name(owner) && is_plain_name(name) => {}
        _ => bail!("repository `{repository}` is not a Hugging Face repository (`owner/name`)"),
    }
    let revision = entry.revision.trim();
    if !is_plain_name(revision) {
        bail!("revision `{revision}` is not a branch, tag or commit id");
    }
    if entry.files.is_empty() {
        bail!("`files` lists no file");
    }

    let mut files = BTreeMap::new();
    for (quant, file) in &entry.files {
        let filename = file.filename.trim();
        if !is_plain_name(quant) {
            bail!(
                "quantization `{quant}`: names may only contain letters, digits, `.`, `_` and `-`"
            );
        }
        // Profiles name quantizations without regard to case.
        if files.keys().any(|k: &String| k.eq_ignore_ascii_case(quant)) {
            bail!("quantization `{quant}` is listed twice");
        }
        if !is_plain_name(filename) || filename.starts_with('.') {
            bail!("{quant}: `{filename}` is not a file name in the repository's top directory");
        }
        if files.values().any(|f: &CatalogFile| f.filename == filename) {
            bail!("{quant}: `{filename}` is listed twice");
        }
        if file.size == Some(0) {
            bail!("{quant}: size is 0");
        }
        let sha256 = file
            .sha256
            .as_deref()
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        if file.sha256.is_some() && !is_sha256(&sha256) {
            bail!("{quant}: sha256 must be 64 hexadecimal digits");
        }
        let file = CatalogFile {
            filename: filename.to_string(),
            size: file.size.unwrap_or(0),
            sha256,
        };
        files.insert(quant.clone(), file);
    }

    let keys = || files.keys().cloned().collect::<Vec<_>>().join(", ");
    let quant = match &entry.quant {
        Some(wanted) => files
            .keys()
            .find(|k| k.eq_ignore_ascii_case(wanted.trim()))
            .cloned()
            .ok_or_else(|| anyhow!("quant `{wanted}` is not one of `files` ({})", keys()))?,
        None if files.len() == 1 => files.keys().next().cloned().unwrap_or_default(),
        None => bail!(
            "`quant` must name the default of several files ({})",
            keys()
        ),
    };

    Ok(CatalogModel {
        id: id.to_string(),
        name: id.to_string(),
        description: format!("{repository} (models.custom)"),
        repository: repository.to_string(),
        revision: revision.to_string(),
        license: String::new(),
        family: String::new(),
        parameters: String::new(),
        languages: Vec::new(),
        capabilities: ModelCapabilities {
            streaming: false,
            translate: false,
            language_detection: false,
            timestamps: false,
        },
        quant,
        role: "asr".to_string(),
        curated: true,
        files,
        custom: true,
    })
}

/// Write the bundled Silero VAD model into `models_dir` (once) and return its path.
pub fn ensure_vad_model(models_dir: &Path) -> Result<PathBuf> {
    let path = models_dir.join(SILERO_VAD_FILE);
    let up_to_date = fs::metadata(&path)
        .map(|m| m.len() == SILERO_VAD.len() as u64)
        .unwrap_or(false);
    if !up_to_date {
        fs::create_dir_all(models_dir)
            .with_context(|| format!("cannot create {}", models_dir.display()))?;
        let tmp = models_dir.join(format!("{SILERO_VAD_FILE}.tmp{}", std::process::id()));
        fs::write(&tmp, SILERO_VAD).with_context(|| format!("cannot write {}", tmp.display()))?;
        fs::rename(&tmp, &path)?;
    }
    Ok(path)
}

pub fn sha256_file(path: &Path) -> Result<String> {
    let mut file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect())
}

/// Download progress in percent; `None` while the total size is unknown.
pub fn percent(done: u64, total: u64) -> Option<u64> {
    done.saturating_mul(100).checked_div(total)
}

/// `human_size` of a download whose size may be unknown (0).
pub fn download_size(bytes: u64) -> String {
    if bytes == 0 {
        "size unknown".to_string()
    } else {
        human_size(bytes)
    }
}

pub fn human_size(bytes: u64) -> String {
    const MB: f64 = 1_000_000.0;
    let b = bytes as f64;
    if b >= 1000.0 * MB {
        format!("{:.1} GB", b / (1000.0 * MB))
    } else {
        format!("{:.0} MB", b / MB)
    }
}

/// Download `source` to `dest`, resuming a partial `.part` file when the size
/// is known (otherwise starting over) and verifying the SHA-256 before the file
/// is moved into place. `progress(done, total)` is called at most a few times
/// per second.
pub fn download(
    source: &DownloadSource,
    dest: &Path,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<()> {
    if source.sha256.is_empty() {
        if let Some(host) = plain_http_host(&source.url) {
            bail!(
                "not downloading {}: over plain http:// from {host} a file without a sha256 \
                 cannot be trusted; add its sha256 to models.custom, or use an https:// \
                 models.hf_endpoint",
                source.url
            );
        }
    }
    if let Some(dir) = dest.parent() {
        fs::create_dir_all(dir).with_context(|| format!("cannot create {}", dir.display()))?;
    }
    let mut part = dest.as_os_str().to_owned();
    part.push(".part");
    let part = PathBuf::from(part);

    let mut have = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
    if source.size == 0 || have > source.size {
        // Without a known size a leftover cannot be checked against the
        // server's file, and one larger than the file is from a different
        // file; start over.
        fs::remove_file(&part).ok();
        have = 0;
    }

    if source.size == 0 || have < source.size {
        have = fetch(source, &part, have, progress)?;
    }

    if source.size > 0 && have != source.size {
        bail!(
            "download of {} is incomplete ({have} of {} bytes); re-run to resume",
            source.url,
            source.size
        );
    }
    let actual = sha256_file(&part)?;
    if source.sha256.is_empty() {
        log::warn!(
            "{} was not verified: its models.custom entry has no sha256. To pin this file, add \
             sha256: {actual}",
            source.url
        );
    } else {
        if !actual.eq_ignore_ascii_case(&source.sha256) {
            fs::remove_file(&part).ok();
            bail!(
                "checksum mismatch for {} (expected {}, got {actual}); the partial file was removed",
                source.url,
                source.sha256
            );
        }
    }
    fs::rename(&part, dest)
        .with_context(|| format!("cannot move download into place at {}", dest.display()))?;
    Ok(())
}

/// Request `source` from byte `have` on and append it to `part`. Returns the
/// size of `part` afterwards.
fn fetch(
    source: &DownloadSource,
    part: &Path,
    mut have: u64,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<u64> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(20)))
        // A redirect must not lead from https:// to http://.
        .https_only(
            source
                .url
                .get(..8)
                .is_some_and(|scheme| scheme.eq_ignore_ascii_case("https://")),
        )
        .save_redirect_history(true)
        .timeout_recv_response(Some(Duration::from_secs(60)))
        .http_status_as_error(false)
        .build()
        .into();
    let mut request = agent.get(&source.url);
    if have > 0 {
        request = request.header("Range", format!("bytes={have}-"));
    }
    let response = request
        .call()
        .with_context(|| format!("download of {} failed", source.url))?;
    if source.sha256.is_empty() {
        let mut hops = response.get_redirect_history().into_iter().flatten();
        if let Some(host) = hops.find_map(|uri| plain_http_host(&uri.to_string())) {
            bail!(
                "not downloading {}: it redirects to plain http:// on {host}, where a file \
                 without a sha256 cannot be trusted; add its sha256 to models.custom",
                source.url
            );
        }
    }
    let status = response.status().as_u16();
    let mut file = match status {
        206 => OpenOptions::new().append(true).open(part)?,
        200 => {
            have = 0;
            File::create(part)?
        }
        other => bail!("download of {} failed: HTTP {other}", source.url),
    };
    let mut reader = response.into_body().into_reader();
    let mut buf = vec![0u8; 256 * 1024];
    let mut last_report = Instant::now();
    progress(have, source.size);
    loop {
        let n = reader.read(&mut buf).with_context(|| {
            format!(
                "download of {} was interrupted (re-run to resume)",
                source.url
            )
        })?;
        if n == 0 {
            break;
        }
        if source.size > 0 && have + n as u64 > source.size {
            drop(file);
            fs::remove_file(part).ok();
            bail!(
                "download of {} sent more than the model's {} bytes; the partial file was removed",
                source.url,
                source.size
            );
        }
        file.write_all(&buf[..n])?;
        have += n as u64;
        if last_report.elapsed() >= Duration::from_millis(500) {
            last_report = Instant::now();
            progress(have, source.size);
        }
    }
    file.flush()?;
    progress(have, source.size);
    Ok(have)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    /// A stand-in catalog, so that these tests do not depend on what the
    /// shipped one happens to list.
    const TEST_CATALOG: &str = r#"{"models": [
      {"id": "talk-small", "name": "Talk Small", "description": "small and quick",
       "repository": "org/talk-small-gguf", "revision": "rev1", "license": "MIT",
       "family": "talk", "parameters": "39M", "languages": ["en", "de"],
       "capabilities": {"streaming": false, "translate": true,
                        "languageDetection": true, "timestamps": false},
       "quant": "Q8_0", "role": "asr", "curated": true,
       "files": {"Q8_0": {"filename": "talk-small-Q8_0.gguf", "size": 1000, "sha256": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"},
                 "Q5_K_M": {"filename": "talk-small-Q5_K_M.gguf", "size": 700, "sha256": "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"}}},
      {"id": "talk-large", "name": "Talk Large", "description": "large and slow",
       "repository": "org/talk-large-gguf", "revision": "rev2", "license": "MIT",
       "family": "talk", "parameters": "1550M", "languages": ["en"],
       "capabilities": {"streaming": false, "translate": false,
                        "languageDetection": false, "timestamps": false},
       "quant": "F16", "role": "asr", "curated": false,
       "files": {"F16": {"filename": "talk-large-F16.gguf", "size": 3000, "sha256": "cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc"}}},
      {"id": "hush-vad", "name": "Hush", "description": "voice activity detection",
       "repository": "org/hush-gguf", "revision": "rev3", "license": "MIT",
       "family": "hush", "parameters": "1M", "languages": [],
       "capabilities": {"streaming": true, "translate": false,
                        "languageDetection": false, "timestamps": false},
       "quant": "F32", "role": "vad", "curated": false,
       "files": {"F32": {"filename": "hush-F32.gguf", "size": 10, "sha256": "dddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddddd"}}}
    ]}"#;

    fn catalog() -> Catalog {
        serde_json::from_str(TEST_CATALOG).unwrap()
    }

    fn resolve(reference: &str, endpoint: &str) -> Result<ResolvedModel> {
        catalog().resolve(&ModelRef::parse(reference), Path::new("/models"), endpoint)
    }

    #[test]
    fn a_shipped_entry_that_cannot_be_verified_is_never_downloaded() {
        for broken in [r#""sha256": "aaaa""#, r#""sha256": """#] {
            let text = TEST_CATALOG.replace(&format!(r#""sha256": "{}""#, "aa".repeat(32)), broken);
            let catalog: Catalog = serde_json::from_str(&text).unwrap();
            let err = catalog
                .resolve(&ModelRef::parse("talk-small"), Path::new("/m"), "https://h")
                .unwrap_err()
                .to_string();
            assert!(err.contains("cannot be verified"), "{err}");
        }
        let text = TEST_CATALOG.replace(r#""size": 1000"#, r#""size": 0"#);
        let catalog: Catalog = serde_json::from_str(&text).unwrap();
        assert!(catalog
            .resolve(&ModelRef::parse("talk-small"), Path::new("/m"), "https://h")
            .is_err());
    }

    #[test]
    fn embedded_catalog_is_well_formed() {
        let c = Catalog::embedded();
        let curated = c.asr_models(false);
        let all = c.asr_models(true);
        assert!(!curated.is_empty() && all.len() >= curated.len());

        let mut ids = BTreeSet::new();
        let mut filenames = BTreeSet::new();
        for m in &c.models {
            assert!(ids.insert(m.id.to_ascii_lowercase()), "id {} twice", m.id);
            assert!(!m.repository.is_empty(), "{}: repository", m.id);
            assert!(!m.revision.is_empty(), "{}: revision", m.id);
            assert!(m.files.contains_key(&m.quant), "{}: default quant", m.id);
            for f in m.files.values() {
                // One file name, one model: files of all models share a directory.
                assert!(filenames.insert(&f.filename), "{} twice", f.filename);
                assert!(f.size > 0 && f.filename.ends_with(".gguf"), "{}", m.id);
                let hex = f.sha256.bytes().all(|b| b.is_ascii_hexdigit());
                assert!(f.sha256.len() == 64 && hex, "{}: checksum", m.id);
            }
            // Ids are found whatever their case.
            let found = c.find(&m.id.to_ascii_uppercase()).map(|f| &f.id);
            assert_eq!(found, Some(&m.id));
        }
    }

    #[test]
    fn every_embedded_speech_model_resolves_to_a_download() {
        let c = Catalog::embedded();
        let dir = Path::new("/models");
        for m in c.asr_models(true) {
            for (quant, file) in &m.files {
                let reference = ModelRef::parse(&format!("{}:{}", m.id, quant));
                let r = c.resolve(&reference, dir, "https://hub.test/").unwrap();
                assert_eq!(r.label, format!("{}:{}", m.id, quant));
                assert_eq!(r.path, dir.join(&file.filename));
                let d = r.download.unwrap();
                assert!(d.url.starts_with("https://hub.test/"), "{}", d.url);
                assert!(d.url.ends_with(&file.filename), "{}", d.url);
                assert_eq!((d.size, &d.sha256), (file.size, &file.sha256));
            }
            // Without a quantization the model's default is used.
            let r = c.resolve(&ModelRef::parse(&m.id), dir, "x").unwrap();
            assert_eq!(r.path, dir.join(&m.files[&m.quant].filename));
        }
    }

    #[test]
    fn lists_speech_models_only_and_curated_ones_on_request() {
        let c = catalog();
        let ids = |all: bool| {
            let models = c.asr_models(all);
            models.iter().map(|m| m.id.clone()).collect::<Vec<_>>()
        };
        assert_eq!(ids(false), ["talk-small"]);
        assert_eq!(ids(true), ["talk-small", "talk-large"]);
        assert_eq!(c.find("TALK-Large").unwrap().id, "talk-large");
        assert!(c.find("talk").is_none());
    }

    #[test]
    fn parses_model_references() {
        assert_eq!(
            ModelRef::parse("whisper-small"),
            ModelRef::Catalog {
                id: "whisper-small".into(),
                quant: None
            }
        );
        assert_eq!(
            ModelRef::parse(" parakeet-tdt-0.6b-v3:Q5_K_M "),
            ModelRef::Catalog {
                id: "parakeet-tdt-0.6b-v3".into(),
                quant: Some("Q5_K_M".into())
            }
        );
        // A trailing colon names no quantization.
        assert_eq!(
            ModelRef::parse("whisper-small:"),
            ModelRef::Catalog {
                id: "whisper-small".into(),
                quant: None
            }
        );
        assert_eq!(
            ModelRef::parse("/opt/models/custom.gguf"),
            ModelRef::Path("/opt/models/custom.gguf".into())
        );
        assert_eq!(
            ModelRef::parse("ggml-small.bin"),
            ModelRef::Path("ggml-small.bin".into())
        );
        assert_eq!(
            ModelRef::parse("./models/x"),
            ModelRef::Path("./models/x".into())
        );
        assert_eq!(
            ModelRef::parse("Custom.GGUF"),
            ModelRef::Path("Custom.GGUF".into())
        );
        assert!(matches!(ModelRef::parse("~/m/x.gguf"), ModelRef::Path(p) if !p.starts_with("~")));
    }

    #[test]
    fn resolves_catalog_models() {
        let r = resolve("talk-small", "https://hub.example/").unwrap();
        assert_eq!(r.label, "talk-small:Q8_0");
        assert_eq!(r.path, Path::new("/models/talk-small-Q8_0.gguf"));
        assert!(!r.is_present());
        let d = r.download.unwrap();
        assert_eq!(
            d.url,
            "https://hub.example/org/talk-small-gguf/resolve/rev1/talk-small-Q8_0.gguf"
        );
        assert_eq!((d.size, d.sha256), (1000, "aa".repeat(32)));

        // Id and quantization are matched whatever their case; a mirror
        // endpoint replaces the host.
        let r = resolve("Talk-Small:q5_k_m", "http://mirror").unwrap();
        assert_eq!(r.label, "talk-small:Q5_K_M");
        assert_eq!(r.path, Path::new("/models/talk-small-Q5_K_M.gguf"));
        let d = r.download.unwrap();
        assert!(d.url.starts_with("http://mirror/org/"), "{}", d.url);
        assert_eq!((d.size, d.sha256), (700, "bb".repeat(32)));
    }

    #[test]
    fn resolve_errors_are_helpful() {
        let message = |reference: &str| resolve(reference, "x").unwrap_err().to_string();
        let err = message("talk-smal");
        assert!(err.contains("did you mean"), "{err}");
        assert!(err.contains("`talk-small`"), "{err}");
        let err = message("zzz");
        assert!(err.contains("unknown model `zzz`"), "{err}");
        assert!(err.contains("models list --all"), "{err}");
        let err = message("talk-small:Q99");
        assert!(err.contains("available: Q5_K_M, Q8_0"), "{err}");
        let err = message("hush-vad");
        assert!(err.contains("is a vad model"), "{err}");
        assert!(err.contains("not a speech-to-text model"), "{err}");
        // Other kinds of model are not offered as a correction either.
        let err = message("hush");
        assert!(!err.contains("hush-vad"), "{err}");
    }

    #[test]
    fn path_models_resolve_to_themselves() {
        let r = resolve("/x/custom.gguf", "x").unwrap();
        assert_eq!(r.label, "/x/custom.gguf");
        assert_eq!(r.path, Path::new("/x/custom.gguf"));
        assert!(r.download.is_none());
        assert!(!r.is_present());

        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("mine.gguf");
        fs::write(&file, b"weights").unwrap();
        let r = resolve(file.to_str().unwrap(), "x").unwrap();
        assert!(r.is_present());
    }

    /// `models.custom` as written in a configuration file.
    fn custom(yaml: &str) -> BTreeMap<String, CustomModel> {
        serde_yaml_ng::from_str(yaml).unwrap()
    }

    const CUSTOM: &str = r#"
talk-de:
  repository: someone/talk-de-ggml
  revision: abc123
  quant: Q5_0
  files:
    F16: {filename: ggml-model.bin, size: 2000, sha256: EE}
    Q5_0: {filename: ggml-model-q5_0.bin}
"#;

    /// `CUSTOM` with `sha256: EE` replaced by a valid checksum.
    fn custom_entries() -> BTreeMap<String, CustomModel> {
        custom(&CUSTOM.replace("EE", &"Ee".repeat(32)))
    }

    #[test]
    fn configured_models_resolve_like_catalog_models() {
        let c = catalog().with_custom(&custom_entries()).unwrap();
        let resolve = |reference: &str, endpoint: &str| {
            c.resolve(&ModelRef::parse(reference), Path::new("/models"), endpoint)
        };

        // The default quantization, from the model's own directory.
        let r = resolve("talk-de", "https://hub.example/").unwrap();
        assert_eq!(r.label, "talk-de:Q5_0");
        assert_eq!(r.path, Path::new("/models/talk-de/ggml-model-q5_0.bin"));
        let d = r.download.unwrap();
        assert_eq!(
            d.url,
            "https://hub.example/someone/talk-de-ggml/resolve/abc123/ggml-model-q5_0.bin"
        );
        // Size and checksum were left out: nothing to check them against.
        assert_eq!((d.size, d.sha256.as_str()), (0, ""));

        // Another quantization, whatever the case; the checksum is kept in
        // lower case.
        let r = resolve("TALK-DE:f16", "http://mirror").unwrap();
        assert_eq!(r.label, "talk-de:F16");
        assert_eq!(r.path, Path::new("/models/talk-de/ggml-model.bin"));
        let d = r.download.unwrap();
        assert!(d.url.starts_with("http://mirror/someone/"), "{}", d.url);
        assert_eq!((d.size, d.sha256), (2000, "ee".repeat(32)));

        let err = resolve("talk-de:Q8_0", "x").unwrap_err().to_string();
        assert!(err.contains("available: F16, Q5_0"), "{err}");
        // Catalog models are unchanged.
        let r = resolve("talk-small", "x").unwrap();
        assert_eq!(r.path, Path::new("/models/talk-small-Q8_0.gguf"));
    }

    #[test]
    fn configured_models_are_listed_and_suggested() {
        let c = catalog().with_custom(&custom_entries()).unwrap();
        let curated: Vec<&str> = c.asr_models(false).iter().map(|m| m.id.as_str()).collect();
        assert_eq!(curated, ["talk-small", "talk-de"]);
        let model = c.find("talk-de").unwrap();
        assert!(model.custom && model.files.contains_key(&model.quant));
        assert!(!c.find("talk-small").unwrap().custom);

        let err = c
            .resolve(&ModelRef::parse("talk-d"), Path::new("/m"), "x")
            .unwrap_err()
            .to_string();
        assert!(err.contains("`talk-de`"), "{err}");
    }

    #[test]
    fn a_single_file_needs_no_default_quantization() {
        let entries = custom(
            "solo:\n  repository: o/n\n  revision: main\n  files:\n    q8: {filename: m.gguf}\n",
        );
        let c = catalog().with_custom(&entries).unwrap();
        let r = c
            .resolve(&ModelRef::parse("solo"), Path::new("/m"), "x")
            .unwrap();
        assert_eq!(r.label, "solo:q8");
        assert_eq!(r.path, Path::new("/m/solo/m.gguf"));
    }

    #[test]
    fn configured_ids_must_be_new() {
        let message = |yaml: &str| {
            let err = catalog().with_custom(&custom(yaml)).unwrap_err();
            format!("{err:#}")
        };
        let entry = "\n  repository: o/n\n  revision: main\n  files: {F16: {filename: m.bin}}\n";
        // No silent override of a catalog model, whatever the case and role.
        for id in ["talk-small", "Talk-Small", "hush-vad"] {
            let e = message(&format!("{id}:{entry}"));
            assert!(e.contains(&format!("`{id}` is a catalog model")), "{e}");
        }
        // Ids are matched without regard to case, so these are one model.
        let e = message(&format!("Mine:{entry}mine:{entry}"));
        assert!(e.contains("are the same id"), "{e}");
    }

    #[test]
    fn configured_models_are_checked() {
        let cases = [
            // Ids a profile would read as a file path, or that are no file name.
            ("my.bin", "must not look like a file name"),
            ("a/b", "may only contain"),
            ("..", "must not look like a file name"),
            ("a:b", "may only contain"),
        ];
        for (id, expected) in cases {
            let yaml = format!(
                "\"{id}\":\n  repository: o/n\n  revision: main\n  files: {{F16: {{filename: m.bin}}}}\n"
            );
            let e = format!("{:#}", catalog().with_custom(&custom(&yaml)).unwrap_err());
            assert!(e.contains(&format!("models.custom: `{id}`")), "{e}");
            assert!(e.contains(expected), "{id}: {e}");
        }

        let cases = [
            ("repository: noslash", "not a Hugging Face repository"),
            ("repository: a/b/c", "not a Hugging Face repository"),
            ("repository: \"a b/c\"", "not a Hugging Face repository"),
            ("revision: \"\"", "not a branch, tag or commit"),
            ("revision: ../x", "not a branch, tag or commit"),
            ("files: {}", "lists no file"),
            ("files: {F16: {filename: ../m.bin}}", "not a file name"),
            ("files: {F16: {filename: sub/m.bin}}", "not a file name"),
            ("files: {F16: {filename: .m.bin}}", "not a file name"),
            (
                "files: {\"F 16\": {filename: m.bin}}",
                "quantization `F 16`",
            ),
            (
                "files: {F16: {filename: m.bin}, Q8: {filename: m.bin}}",
                "listed twice",
            ),
            (
                "files: {F16: {filename: m.bin}, f16: {filename: n.bin}}",
                "quantization `f16` is listed twice",
            ),
            ("files: {F16: {filename: m.bin, size: 0}}", "size is 0"),
            (
                "files: {F16: {filename: m.bin, sha256: abc}}",
                "64 hexadecimal",
            ),
            (
                "files: {F16: {filename: m.bin}, Q8: {filename: q.bin}}",
                "`quant` must name the default of several files (F16, Q8)",
            ),
            (
                "quant: Q4\n  files: {F16: {filename: m.bin}}",
                "quant `Q4` is not one of `files` (F16)",
            ),
        ];
        let valid = [
            "repository: o/n",
            "revision: main",
            "files: {F16: {filename: m.bin}}",
        ];
        for (setting, expected) in cases {
            // The valid entry with one setting replaced.
            let key = setting.split(':').next().unwrap();
            let mut lines: Vec<&str> = valid
                .iter()
                .copied()
                .filter(|v| !v.starts_with(key) && !(key == "quant" && v.starts_with("files")))
                .collect();
            lines.push(setting);
            let yaml = format!("m:\n  {}\n", lines.join("\n  "));
            let e = format!("{:#}", catalog().with_custom(&custom(&yaml)).unwrap_err());
            assert!(e.contains("models.custom: `m`"), "{e}");
            assert!(e.contains(expected), "{setting}: {e}");
        }
    }

    #[test]
    fn unknown_models_point_to_the_configuration() {
        let err = resolve("zzz", "x").unwrap_err().to_string();
        assert!(err.contains("models.custom"), "{err}");
        let err = resolve("talk-smal", "x").unwrap_err().to_string();
        assert!(err.contains("models.custom"), "{err}");
    }

    #[test]
    fn vad_model_is_written_once_and_repaired() {
        let dir = tempfile::tempdir().unwrap();
        let models = dir.path().join("nested/models");
        let path = ensure_vad_model(&models).unwrap();
        assert_eq!(fs::read(&path).unwrap(), SILERO_VAD);
        // A second call keeps the file; a damaged file is written again.
        assert_eq!(ensure_vad_model(&models).unwrap(), path);
        fs::write(&path, b"broken").unwrap();
        ensure_vad_model(&models).unwrap();
        assert_eq!(fs::read(&path).unwrap(), SILERO_VAD);
        // No temporary file is left next to it.
        assert_eq!(fs::read_dir(&models).unwrap().count(), 1);
    }

    #[test]
    fn bundled_vad_model_is_the_file_the_catalog_describes() {
        // Found by its file name, the one thing the code itself fixes.
        let c = Catalog::embedded();
        let entry = c
            .models
            .iter()
            .flat_map(|m| m.files.values())
            .find(|f| f.filename == SILERO_VAD_FILE)
            .expect("the catalog lists the bundled VAD file");
        assert_eq!(entry.size, SILERO_VAD.len() as u64);
        let dir = tempfile::tempdir().unwrap();
        let path = ensure_vad_model(dir.path()).unwrap();
        assert_eq!(sha256_file(&path).unwrap(), entry.sha256);
    }

    #[test]
    fn sha256_of_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("abc");
        fs::write(&path, b"abc").unwrap();
        assert_eq!(
            sha256_file(&path).unwrap(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert!(sha256_file(&dir.path().join("missing")).is_err());
    }

    #[test]
    fn percentages() {
        assert_eq!(percent(50, 200), Some(25));
        assert_eq!(percent(200, 200), Some(100));
        assert_eq!(percent(5, 0), None);
    }

    #[test]
    fn human_sizes() {
        assert_eq!(human_size(269_000_000), "269 MB");
        assert_eq!(human_size(1_668_000_000), "1.7 GB");
        assert_eq!(human_size(999_400_000), "999 MB");
        assert_eq!(human_size(0), "0 MB");
        assert_eq!(download_size(0), "size unknown");
        assert_eq!(download_size(269_000_000), "269 MB");
    }
}
