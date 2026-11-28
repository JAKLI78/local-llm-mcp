use crate::db::{self, Field, Scope};
use crate::llm;
use crate::Config;
use serde_json::{json, Value};
use std::io::{BufRead, Read, Write};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const MAX_WAIT_SECS: u64 = 600;
/// Context kept free for the answer (and reasoning) when the caller sets no max_tokens.
const ANSWER_ROOM: u64 = 16384;

/// Sent at initialize; Claude Code puts it in its system prompt so it knows when delegating pays off.
const INSTRUCTIONS: &str = "\
local-llm runs a local Qwen3.6-35B-A3B model (llama.cpp, ~30 tokens/s, 150k context). It is free but weaker than you. \
Delegate to it to save your tokens when the work is large and easy to check:
- Reading, summarizing or searching big files and logs: pass absolute paths in `files`; never paste file content into `prompt`. \
Logs and dense text run ~2 bytes per token, so a ~270 KB log is about the limit; split or grep larger ones first.
- Long boilerplate, test scaffolding, first drafts, translations, bulk mechanical text edits.
Do not delegate: small tasks (writing the prompt costs as much as doing it), hard reasoning or design, \
security-sensitive code, or anything needing tools or multi-step exploration (the model has no tools).
How: set `think: false` for simple or mechanical jobs (seconds instead of minutes); leave thinking on for tricky ones. Set `code: true` when the job writes code. \
submit_task returns at once, so keep working and call get_result later (wait_seconds to block). \
Always verify the output before using it. Past jobs: list_history (word search) and get_task.";

fn tools(max_files_bytes: usize) -> Value {
    json!([
        {
            "name": "submit_task",
            "description": "Send a prompt to the local Qwen model (llama.cpp). Returns a job id immediately; fetch the answer with get_result.",
            "inputSchema": {"type": "object", "required": ["prompt"], "properties": {
                "prompt": {"type": "string"},
                "system": {"type": "string", "description": "Optional system prompt"},
                "temperature": {"type": "number"},
                "max_tokens": {"type": "integer"},
                "think": {"type": "boolean", "default": true, "description": "false = skip reasoning, answer directly (much faster)"},
                "code": {"type": "boolean", "default": false, "description": "true = sampling for writing code (lower temperature with thinking, no repetition penalty)"},
                "files": {"type": "array", "items": {"type": "string"}, "description": format!("Absolute paths of regular text files the model should read; sent before the prompt so you don't paste their content. {max_files_bytes} bytes total max.")},
                "session_id": {"type": "string", "description": "Override the Claude Code session this job is filed under"}
            }}
        },
        {
            "name": "get_result",
            "description": "Get the status and result of a job. Set wait_seconds to block until it finishes (max 600).",
            "inputSchema": {"type": "object", "required": ["id"], "properties": {
                "id": {"type": "integer"},
                "wait_seconds": {"type": "integer", "default": 0}
            }}
        },
        {
            "name": "list_history",
            "description": "List past jobs, newest first or ranked by word match. FTS5 syntax in `words`: plain words are ANDed, \"exact phrase\", prefix*, OR, NOT.",
            "inputSchema": {"type": "object", "properties": {
                "words": {"type": "string"},
                "in": {"type": "string", "enum": ["prompt", "result", "both"], "default": "prompt"},
                "session": {"type": "string", "description": "'current' (default), 'all', or a session id"},
                "status": {"type": "string", "enum": ["pending", "running", "done", "error"]},
                "limit": {"type": "integer", "default": 20},
                "offset": {"type": "integer", "default": 0}
            }}
        },
        {
            "name": "list_sessions",
            "description": "List Claude Code sessions that have jobs in the history, most recent first.",
            "inputSchema": {"type": "object", "properties": {"limit": {"type": "integer", "default": 20}}}
        },
        {
            "name": "get_task",
            "description": "Get the full stored record of a historical job: prompt, system, params, result, reasoning, tokens, timings.",
            "inputSchema": {"type": "object", "required": ["id"], "properties": {"id": {"type": "integer"}}}
        }
    ])
}

pub fn serve(cfg: Arc<Config>, wake: Sender<()>) {
    let out = Arc::new(Mutex::new(std::io::stdout()));
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(&line) {
            Ok(v) => v,
            Err(e) => {
                send(&out, json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": e.to_string()}}));
                continue;
            }
        };
        let Some(id) = msg.get("id").cloned() else { continue }; // notifications need no reply
        let method = msg["method"].as_str().unwrap_or("");
        match method {
            "initialize" => {
                let version = msg["params"]["protocolVersion"].as_str().unwrap_or("2025-06-18");
                reply(&out, id, json!({
                    "protocolVersion": version,
                    "capabilities": {"tools": {}},
                    "instructions": INSTRUCTIONS,
                    "serverInfo": {"name": "local-llm", "version": env!("CARGO_PKG_VERSION")}
                }));
            }
            "ping" => reply(&out, id, json!({})),
            "tools/list" => reply(&out, id, json!({"tools": tools(cfg.max_files_bytes)})),
            "tools/call" => {
                // Own thread per call so a waiting get_result doesn't stall parallel calls.
                let (out, cfg, wake) = (out.clone(), cfg.clone(), wake.clone());
                let params = msg["params"].clone();
                std::thread::spawn(move || {
                    let name = params["name"].as_str().unwrap_or("");
                    let (text, is_error) = match call(&cfg, &wake, name, &params["arguments"]) {
                        Ok(v) => (serde_json::to_string_pretty(&v).unwrap(), false),
                        Err(e) => (e, true),
                    };
                    reply(&out, id, json!({"content": [{"type": "text", "text": text}], "isError": is_error}));
                });
            }
            _ => send(&out, json!({"jsonrpc": "2.0", "id": id, "error": {"code": -32601, "message": format!("unknown method {method}")}})),
        }
    }
}

fn reply(out: &Mutex<std::io::Stdout>, id: Value, result: Value) {
    send(out, json!({"jsonrpc": "2.0", "id": id, "result": result}));
}

fn send(out: &Mutex<std::io::Stdout>, v: Value) {
    let mut o = out.lock().unwrap();
    let _ = writeln!(o, "{v}");
    let _ = o.flush();
}

/// Reads the job's files at submit time, so a bad path fails the call and history keeps what the model saw.
fn read_files(paths: &Value, max_bytes: usize) -> Result<Vec<(String, String)>, String> {
    let paths = match paths {
        Value::Null => return Ok(Vec::new()),
        Value::Array(p) => p,
        _ => return Err("`files` must be an array of absolute paths".into()),
    };
    let mut files = Vec::new();
    let mut total = 0;
    for p in paths {
        let path = p.as_str().ok_or("`files` entries must be strings")?;
        if !path.starts_with('/') {
            return Err(format!("`files` path must be absolute: {path}"));
        }
        let meta = std::fs::metadata(path).map_err(|e| format!("cannot read {path}: {e}"))?;
        // Devices, pipes and /proc files report no real size and may never end.
        if !meta.is_file() {
            return Err(format!("`files` must be regular files: {path}"));
        }
        let too_big = || format!("`files` exceed {max_bytes} bytes total (at {path})");
        let room = max_bytes.checked_sub(total).filter(|r| meta.len() <= *r as u64).ok_or_else(too_big)?;
        // Bounded read: a file that grew since the size check can't push past the cap.
        let mut bytes = Vec::new();
        std::fs::File::open(path)
            .and_then(|f| f.take(room as u64 + 1).read_to_end(&mut bytes))
            .map_err(|e| format!("cannot read {path}: {e}"))?;
        if bytes.len() > room {
            return Err(too_big());
        }
        total += bytes.len();
        let text = String::from_utf8(bytes).map_err(|_| format!("{path} is not UTF-8 text"))?;
        files.push((path.to_string(), text));
    }
    Ok(files)
}

fn call(cfg: &Config, wake: &Sender<()>, name: &str, a: &Value) -> Result<Value, String> {
    let conn = db::open(&cfg.db_path).map_err(|e| format!("database error: {e}"))?;
    let dberr = |e: rusqlite::Error| format!("database error: {e}");
    let int = |k: &str, default: i64| a[k].as_i64().unwrap_or(default).max(0);
    let job_id = || a["id"].as_i64().ok_or("`id` (integer) is required");

    match name {
        "submit_task" => {
            let prompt = a["prompt"].as_str().filter(|s| !s.trim().is_empty()).ok_or("`prompt` is required")?;
            let session = a["session_id"].as_str().or(cfg.session_id.as_deref());
            let mut params = json!({});
            for k in ["temperature", "max_tokens", "think", "code"] {
                if !a[k].is_null() {
                    params[k] = a[k].clone();
                }
            }
            let files = read_files(&a["files"], cfg.max_files_bytes)?;
            let text = format!("{}{}", a["system"].as_str().unwrap_or(""), llm::user_message(&files, prompt));
            llm::check_fits(&cfg.url, &text, a["max_tokens"].as_u64().unwrap_or(ANSWER_ROOM))?;
            let id = db::insert_job(&conn, session, a["system"].as_str(), prompt, &params, &files).map_err(dberr)?;
            let _ = wake.send(());
            Ok(json!({"id": id, "status": "pending", "session_id": session}))
        }
        "get_result" => {
            let id = job_id()?;
            let deadline = Instant::now() + Duration::from_secs((int("wait_seconds", 0) as u64).min(MAX_WAIT_SECS));
            loop {
                let job = db::get_job(&conn, id).map_err(dberr)?.ok_or(format!("no job with id {id}"))?;
                let finished = matches!(job["status"].as_str(), Some("done" | "error"));
                if finished || Instant::now() >= deadline {
                    return Ok(json!({"id": id, "status": job["status"], "result": job["result"], "error": job["error"]}));
                }
                std::thread::sleep(Duration::from_millis(500));
            }
        }
        "get_task" => {
            let id = job_id()?;
            db::get_job(&conn, id).map_err(dberr)?.ok_or(format!("no job with id {id}"))
        }
        "list_history" => {
            let scope = match a["session"].as_str().unwrap_or("current") {
                "all" => Scope::All,
                "current" => match cfg.session_id.as_deref() {
                    Some(s) => Scope::Session(s),
                    None => Scope::All,
                },
                s => Scope::Session(s),
            };
            let field = match a["in"].as_str().unwrap_or("prompt") {
                "prompt" => Field::Prompt,
                "result" => Field::Result,
                "both" => Field::Both,
                other => return Err(format!("`in` must be prompt, result or both, got {other}")),
            };
            let words = a["words"].as_str().filter(|w| !w.trim().is_empty());
            let rows = db::list_jobs(&conn, scope, words, field, a["status"].as_str(), int("limit", 20).min(200), int("offset", 0))
                .map_err(|e| match e {
                    // FTS5 reports query syntax problems as plain SQLite errors.
                    rusqlite::Error::SqliteFailure(_, Some(m)) if words.is_some() => format!("invalid `words` query: {m}"),
                    e => dberr(e),
                })?;
            Ok(json!(rows))
        }
        "list_sessions" => Ok(json!(db::list_sessions(&conn, int("limit", 20).min(200)).map_err(dberr)?)),
        _ => Err(format!("unknown tool {name}")),
    }
}
