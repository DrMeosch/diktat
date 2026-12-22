//! LLM post-processing through any OpenAI-compatible chat-completions API
//! (OpenAI, OpenRouter, LiteLLM, Ollama, llama.cpp server, vLLM, ...).

use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

use crate::config::PostProcessSpec;
use crate::pipeline::PostProcessor;

/// Placeholder for the transcript inside a prompt.
pub const PLACEHOLDER: &str = "${output}";

/// Build the chat-completions request body.
///
/// A prompt containing `${output}` becomes a single user message with the
/// transcript substituted. Otherwise the prompt is the system message and the
/// transcript the user message.
pub fn build_request(spec: &PostProcessSpec, transcript: &str) -> Value {
    let messages = if spec.prompt.contains(PLACEHOLDER) {
        json!([{ "role": "user", "content": spec.prompt.replace(PLACEHOLDER, transcript) }])
    } else {
        json!([
            { "role": "system", "content": spec.prompt },
            { "role": "user", "content": transcript },
        ])
    };
    let mut body = json!({
        "model": spec.model,
        "messages": messages,
        "stream": false,
    });
    if let Some(t) = spec.temperature {
        body["temperature"] = json!(t);
    }
    body
}

/// The message of an OpenAI-style error response (`{"error": {"message"}}`).
fn api_error(response: &Value) -> Option<String> {
    let error = response.get("error")?;
    let message = error.get("message").or(Some(error))?.as_str()?;
    Some(message.to_string())
}

/// Pull the assistant text out of a chat-completions response.
pub fn extract_content(response: &Value) -> Result<String> {
    if let Some(error) = response.get("error") {
        match api_error(response) {
            Some(message) => bail!("API error: {message}"),
            None => {
                log::debug!("API error: {error}");
                bail!("API error without a message");
            }
        }
    }
    let content = &response["choices"][0]["message"]["content"];
    let text = match content {
        Value::String(s) => s.clone(),
        // Some servers return a list of content parts.
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => bail!("unexpected response: no choices[0].message.content"),
    };
    Ok(clean_reply(&text))
}

/// Remove reasoning blocks and wrapping the model was not asked for.
pub fn clean_reply(text: &str) -> String {
    let mut out = text.to_string();
    for (open, close) in [("<think>", "</think>"), ("<thinking>", "</thinking>")] {
        while let Some(start) = out.find(open) {
            match out[start..].find(close) {
                Some(end) => out.replace_range(start..start + end + close.len(), ""),
                // Unterminated block: everything after it is reasoning.
                None => out.truncate(start),
            }
        }
    }
    let mut t = out.trim();
    // Models like to echo the tags from the default prompt.
    if let Some(inner) = t
        .strip_prefix("<transcript>")
        .and_then(|r| r.strip_suffix("</transcript>"))
    {
        t = inner.trim();
    }
    t.to_string()
}

pub fn endpoint(base_url: &str) -> String {
    format!("{}/chat/completions", base_url.trim_end_matches('/'))
}

/// Real HTTP client.
#[derive(Debug, Default, Clone)]
pub struct HttpLlm;

impl PostProcessor for HttpLlm {
    fn post_process(&self, spec: &PostProcessSpec, transcript: &str) -> Result<String> {
        let mut config = ureq::Agent::config_builder()
            .timeout_global(Some(spec.timeout))
            .http_status_as_error(false);
        // ureq takes a proxy from the environment, also for this machine.
        // Traffic to a local endpoint must never leave it.
        if spec.remote_host().is_none() {
            config = config.proxy(None);
        }
        let agent: ureq::Agent = config.build().into();
        let url = endpoint(&spec.base_url);
        let mut request = agent.post(&url).header("Content-Type", "application/json");
        if let Some(key) = &spec.api_key {
            request = request.header("Authorization", format!("Bearer {key}"));
        }
        let mut response = request
            .send_json(build_request(spec, transcript))
            .with_context(|| format!("request to {url} failed"))?;
        let status = response.status().as_u16();
        let body = response
            .body_mut()
            .read_to_string()
            .with_context(|| format!("cannot read response from {url}"))?;
        let parsed: Option<Value> = serde_json::from_str(&body).ok();
        if !(200..300).contains(&status) {
            // Only the API's own error message: gateways often repeat the
            // request, and with it the transcript, in their error pages.
            log::debug!("{url} returned HTTP {status}: {body}");
            match parsed.as_ref().and_then(api_error) {
                Some(message) => bail!("{url} returned HTTP {status}: {message}"),
                None => bail!("{url} returned HTTP {status}"),
            }
        }
        let parsed = parsed.ok_or_else(|| anyhow!("{url} did not return JSON"))?;
        extract_content(&parsed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn spec(prompt: &str) -> PostProcessSpec {
        PostProcessSpec {
            provider: "p".into(),
            base_url: "http://localhost:1/v1".into(),
            api_key: None,
            model: "test-model".into(),
            prompt: prompt.into(),
            timeout: Duration::from_secs(2),
            temperature: None,
            multi_line: false,
        }
    }

    #[test]
    fn placeholder_prompt_is_one_user_message() {
        let body = build_request(&spec("Fix: ${output} -- end"), "helo wrld");
        assert_eq!(body["model"], "test-model");
        assert_eq!(body["stream"], false);
        assert_eq!(body["messages"].as_array().unwrap().len(), 1);
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "Fix: helo wrld -- end");
        assert!(body.get("temperature").is_none());
    }

    #[test]
    fn plain_prompt_is_system_plus_user() {
        let mut s = spec("Rewrite formally.");
        s.temperature = Some(0.0);
        let body = build_request(&s, "hi there");
        assert_eq!(body["messages"][0]["role"], "system");
        assert_eq!(body["messages"][0]["content"], "Rewrite formally.");
        assert_eq!(body["messages"][1]["role"], "user");
        assert_eq!(body["messages"][1]["content"], "hi there");
        assert_eq!(body["temperature"], 0.0);
    }

    #[test]
    fn extracts_string_and_part_content() {
        let v = json!({"choices": [{"message": {"role": "assistant", "content": " Hello. \n"}}]});
        assert_eq!(extract_content(&v).unwrap(), "Hello.");
        let v = json!({"choices": [{"message": {"content": [
            {"type": "text", "text": "Hel"}, {"type": "text", "text": "lo"}]}}]});
        assert_eq!(extract_content(&v).unwrap(), "Hello");
    }

    #[test]
    fn reports_api_errors_and_bad_shapes() {
        let v = json!({"error": {"message": "invalid api key", "type": "auth"}});
        assert!(extract_content(&v)
            .unwrap_err()
            .to_string()
            .contains("invalid api key"));
        assert!(extract_content(&json!({"choices": []})).is_err());
        assert!(extract_content(&json!({})).is_err());
    }

    #[test]
    fn reply_cleanup() {
        assert_eq!(clean_reply("<think>hmm\nok</think>\n\nHello."), "Hello.");
        assert_eq!(clean_reply("A<think>x</think>B<think>y</think>C"), "ABC");
        assert_eq!(clean_reply("Hello <think>never closed"), "Hello");
        assert_eq!(clean_reply("<transcript>\nHi.\n</transcript>"), "Hi.");
        assert_eq!(clean_reply("  plain  "), "plain");
    }

    #[test]
    fn endpoint_joins_cleanly() {
        assert_eq!(endpoint("http://h/v1"), "http://h/v1/chat/completions");
        assert_eq!(endpoint("http://h/v1/"), "http://h/v1/chat/completions");
    }
}
