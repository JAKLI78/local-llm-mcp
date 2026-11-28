mod db;
mod llm;
mod mcp;

use std::sync::{mpsc, Arc};
use std::time::Duration;

pub struct Config {
    pub db_path: String,
    pub session_id: Option<String>,
    pub url: String,
    pub max_files_bytes: usize,
}

/// Picks up jobs from this and other sessions sharing the DB; one request at a time.
fn worker(cfg: Arc<Config>, client: llm::Client, wake: mpsc::Receiver<()>) {
    let conn = db::open(&cfg.db_path).expect("open database");
    loop {
        let job = db::requeue_orphans(&conn).and_then(|_| db::claim_next(&conn));
        match job {
            Ok(Some(job)) => {
                let outcome = client.run(&job);
                if let Err(e) = db::finish_job(&conn, job.id, &outcome) {
                    eprintln!("local-llm: failed to store result of job {}: {e}", job.id);
                }
            }
            Ok(None) => {
                if let Err(mpsc::RecvTimeoutError::Disconnected) = wake.recv_timeout(Duration::from_secs(2)) {
                    return;
                }
            }
            Err(e) => {
                eprintln!("local-llm: database error: {e}");
                std::thread::sleep(Duration::from_secs(2));
            }
        }
    }
}

/// Settings from `~/.config/local-llm/config.json` (`{"host": "...", "port": N, "max_files_bytes": N}`):
/// the llama-server URL and the `files` size cap. A missing file or key falls back to
/// 127.0.0.1:8080 and 1 MB.
fn load_config(home: &str) -> Result<(String, usize), String> {
    let path = format!("{home}/.config/local-llm/config.json");
    let cfg: serde_json::Value = match std::fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str(&text).map_err(|e| format!("{path}: invalid JSON: {e}"))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => serde_json::Value::Null,
        Err(e) => return Err(format!("{path}: {e}")),
    };
    let host = match &cfg["host"] {
        serde_json::Value::Null => "127.0.0.1",
        v => v.as_str().filter(|h| !h.is_empty()).ok_or(format!("{path}: \"host\" must be a non-empty string"))?,
    };
    let port = match &cfg["port"] {
        serde_json::Value::Null => 8080,
        v => v.as_u64().filter(|p| (1..=65535).contains(p)).ok_or(format!("{path}: \"port\" must be 1-65535"))?,
    };
    let max_files_bytes = match &cfg["max_files_bytes"] {
        serde_json::Value::Null => 1 << 20,
        v => v.as_u64().filter(|n| *n > 0).ok_or(format!("{path}: \"max_files_bytes\" must be a positive integer"))?,
    };
    Ok((format!("http://{host}:{port}"), max_files_bytes as usize))
}

fn main() {
    let env = |k: &str| std::env::var(k).ok().filter(|v| !v.is_empty());
    let home = env("HOME").expect("HOME not set");
    let db_path = env("LLM_DB").unwrap_or_else(|| {
        let dir = format!("{home}/.local/share/local-llm");
        std::fs::create_dir_all(&dir).expect("create data directory");
        format!("{dir}/history.db")
    });
    let (url, max_files_bytes) = match load_config(&home) {
        Ok((url, max)) => (env("LLM_URL").unwrap_or(url), max),
        Err(e) => {
            eprintln!("local-llm: {e}");
            std::process::exit(1);
        }
    };
    let timeout = env("LLM_TIMEOUT").and_then(|t| t.parse().ok()).unwrap_or(1800);

    // Fail fast on a bad DB path instead of inside the worker thread.
    if let Err(e) = db::open(&db_path) {
        eprintln!("local-llm: cannot open {db_path}: {e}");
        std::process::exit(1);
    }

    let cfg = Arc::new(Config { db_path, session_id: env("CLAUDE_CODE_SESSION_ID"), url: url.clone(), max_files_bytes });
    let (tx, rx) = mpsc::channel();
    let client = llm::Client::new(&url, Duration::from_secs(timeout));
    let wcfg = cfg.clone();
    std::thread::spawn(move || worker(wcfg, client, rx));
    mcp::serve(cfg, tx);
}
