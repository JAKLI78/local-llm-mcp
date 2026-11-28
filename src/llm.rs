use crate::db::{Job, Outcome};
use serde_json::{json, Value};
use std::time::Duration;

/// Files go before the prompt, each fenced and labelled with its path.
pub fn user_message(files: &[(String, String)], prompt: &str) -> String {
    let mut user = String::new();
    for (path, content) in files {
        user.push_str(&format!("File: {path}\n```\n{content}\n```\n\n"));
    }
    user.push_str(prompt);
    user
}

/// Rejects a request whose prompt plus answer room would not fit the model's context, using the
/// server's own tokenizer (byte counts vary ~2-4x per token by content). If the server can't be
/// asked, the check is skipped and an oversized job fails when it runs.
pub fn check_fits(base_url: &str, text: &str, answer_room: u64) -> Result<(), String> {
    let base = base_url.trim_end_matches('/');
    let agent = ureq::AgentBuilder::new().timeout(Duration::from_secs(30)).build();
    let ask = || -> Result<(u64, u64), ureq::Error> {
        let props: Value = agent.get(&format!("{base}/props")).call()?.into_json()?;
        let tokens: Value = agent.post(&format!("{base}/tokenize")).send_json(json!({"content": text}))?.into_json()?;
        let n_ctx = props["default_generation_settings"]["n_ctx"].as_u64().unwrap_or(u64::MAX);
        Ok((tokens["tokens"].as_array().map_or(0, |t| t.len() as u64), n_ctx))
    };
    let Ok((used, n_ctx)) = ask() else { return Ok(()) };
    if used + answer_room > n_ctx {
        return Err(format!(
            "prompt is {used} tokens; model context is {n_ctx} and {answer_room} are kept for the answer. \
             Send fewer or smaller files (split large logs into parts, or pre-filter them with grep)."
        ));
    }
    Ok(())
}

/// Qwen3.6 model-card sampling as (temperature, top_p, presence_penalty); top_k 20 and min_p 0 in
/// every mode. The card gives code its own preset only with thinking; without it, code just drops the
/// presence penalty, since code repeats tokens on purpose.
fn sampling(think: bool, code: bool) -> (f64, f64, f64) {
    match (think, code) {
        (true, false) => (1.0, 0.95, 1.5),
        (true, true) => (0.6, 0.95, 0.0),
        (false, false) => (0.7, 0.8, 1.5),
        (false, true) => (0.7, 0.8, 0.0),
    }
}

pub struct Client {
    agent: ureq::Agent,
    url: String,
}

impl Client {
    pub fn new(base_url: &str, timeout: Duration) -> Self {
        Client {
            agent: ureq::AgentBuilder::new().timeout(timeout).build(),
            url: format!("{}/v1/chat/completions", base_url.trim_end_matches('/')),
        }
    }

    /// Runs one job against llama-server; every failure becomes an `error` outcome.
    pub fn run(&self, job: &Job) -> Outcome {
        match self.chat(job) {
            Ok(o) => o,
            Err(e) => Outcome {
                result: None,
                reasoning: None,
                error: Some(e),
                prompt_tokens: None,
                completion_tokens: None,
            },
        }
    }

    fn chat(&self, job: &Job) -> Result<Outcome, String> {
        let mut messages = Vec::new();
        if let Some(s) = &job.system {
            messages.push(json!({"role": "system", "content": s}));
        }
        messages.push(json!({"role": "user", "content": user_message(&job.files, &job.prompt)}));
        let think = job.params["think"] != false;
        let (temperature, top_p, presence_penalty) = sampling(think, job.params["code"] == true);
        let mut body = json!({
            "messages": messages, "stream": false,
            "temperature": temperature, "top_p": top_p, "top_k": 20, "min_p": 0.0,
            "presence_penalty": presence_penalty,
        });
        for key in ["temperature", "max_tokens"] {
            if let Some(v) = job.params.get(key) {
                body[key] = v.clone();
            }
        }
        if !think {
            body["chat_template_kwargs"] = json!({"enable_thinking": false});
        }

        let resp: Value = match self.agent.post(&self.url).send_json(body) {
            Ok(r) => r.into_json().map_err(|e| format!("bad response from llama-server: {e}"))?,
            Err(ureq::Error::Status(code, r)) => {
                let text = r.into_string().unwrap_or_default();
                return Err(format!("llama-server HTTP {code}: {text}"));
            }
            Err(e) => return Err(format!("cannot reach llama-server: {e}")),
        };

        let choice = &resp["choices"][0];
        let msg = &choice["message"];
        let text = |v: &Value| v.as_str().filter(|s| !s.is_empty()).map(str::to_string);
        let result = text(&msg["content"]);
        // Thinking models can spend the whole budget reasoning and never answer.
        let error = (result.is_none() && choice["finish_reason"] == "length")
            .then(|| "hit max_tokens before answering (budget spent on reasoning); raise max_tokens".to_string());
        Ok(Outcome {
            result: Some(result.unwrap_or_default()),
            reasoning: text(&msg["reasoning_content"]),
            error,
            prompt_tokens: resp["usage"]["prompt_tokens"].as_i64(),
            completion_tokens: resp["usage"]["completion_tokens"].as_i64(),
        })
    }
}
