use rusqlite::{params, Connection, OptionalExtension, Row};
use serde_json::{json, Value};

const SCHEMA: &str = "
CREATE TABLE IF NOT EXISTS jobs(
  id INTEGER PRIMARY KEY,
  created_at TEXT NOT NULL DEFAULT (datetime('now')),
  started_at TEXT, finished_at TEXT,
  session_id TEXT,
  worker_pid INTEGER,
  status TEXT NOT NULL CHECK(status IN ('pending','running','done','error')),
  system TEXT, prompt TEXT NOT NULL,
  files TEXT,               -- JSON [{path, content}] snapshot taken at submit
  params TEXT,
  result TEXT, reasoning TEXT, error TEXT,
  prompt_tokens INTEGER, completion_tokens INTEGER
);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status, id);
CREATE INDEX IF NOT EXISTS jobs_session ON jobs(session_id, id);
CREATE VIRTUAL TABLE IF NOT EXISTS jobs_fts USING fts5(
  prompt, result, content='jobs', content_rowid='id', tokenize='unicode61 remove_diacritics 2'
);
CREATE TRIGGER IF NOT EXISTS jobs_ai AFTER INSERT ON jobs BEGIN
  INSERT INTO jobs_fts(rowid, prompt, result) VALUES (new.id, new.prompt, new.result);
END;
CREATE TRIGGER IF NOT EXISTS jobs_ad AFTER DELETE ON jobs BEGIN
  INSERT INTO jobs_fts(jobs_fts, rowid, prompt, result) VALUES ('delete', old.id, old.prompt, old.result);
END;
CREATE TRIGGER IF NOT EXISTS jobs_au AFTER UPDATE OF prompt, result ON jobs BEGIN
  INSERT INTO jobs_fts(jobs_fts, rowid, prompt, result) VALUES ('delete', old.id, old.prompt, old.result);
  INSERT INTO jobs_fts(rowid, prompt, result) VALUES (new.id, new.prompt, new.result);
END;
";

pub fn open(path: &str) -> rusqlite::Result<Connection> {
    let conn = Connection::open(path)?;
    conn.busy_timeout(std::time::Duration::from_secs(5))?;
    conn.execute_batch("PRAGMA journal_mode=WAL; PRAGMA cache_size=-512;")?;
    conn.execute_batch(SCHEMA)?;
    // Databases created before `files` existed.
    let has_files: bool =
        conn.query_row("SELECT count(*) FROM pragma_table_info('jobs') WHERE name='files'", [], |r| r.get(0))?;
    if !has_files {
        conn.execute_batch("ALTER TABLE jobs ADD COLUMN files TEXT")?;
    }
    Ok(conn)
}

pub struct Job {
    pub id: i64,
    pub system: Option<String>,
    pub prompt: String,
    pub params: Value,
    /// (path, content) pairs sent to the model ahead of the prompt.
    pub files: Vec<(String, String)>,
}

pub struct Outcome {
    pub result: Option<String>,
    pub reasoning: Option<String>,
    pub error: Option<String>,
    pub prompt_tokens: Option<i64>,
    pub completion_tokens: Option<i64>,
}

pub fn insert_job(
    conn: &Connection,
    session_id: Option<&str>,
    system: Option<&str>,
    prompt: &str,
    params: &Value,
    files: &[(String, String)],
) -> rusqlite::Result<i64> {
    let files = (!files.is_empty())
        .then(|| json!(files.iter().map(|(p, c)| json!({"path": p, "content": c})).collect::<Vec<_>>()).to_string());
    conn.execute(
        "INSERT INTO jobs(session_id, status, system, prompt, params, files) VALUES (?1, 'pending', ?2, ?3, ?4, ?5)",
        params![session_id, system, prompt, params.to_string(), files],
    )?;
    Ok(conn.last_insert_rowid())
}

/// Atomically moves the oldest pending job to running, so concurrent servers never run it twice.
pub fn claim_next(conn: &Connection) -> rusqlite::Result<Option<Job>> {
    conn.query_row(
        "UPDATE jobs SET status='running', started_at=datetime('now'), worker_pid=?1
         WHERE id=(SELECT id FROM jobs WHERE status='pending' ORDER BY id LIMIT 1)
         RETURNING id, system, prompt, params, files",
        [std::process::id()],
        |r| {
            let params: Option<String> = r.get(3)?;
            let files: Vec<(String, String)> = stored_files(r.get(4)?)
                .iter()
                .map(|f| (f["path"].as_str().unwrap_or("").into(), f["content"].as_str().unwrap_or("").into()))
                .collect();
            Ok(Job {
                id: r.get(0)?,
                system: r.get(1)?,
                prompt: r.get(2)?,
                params: params.and_then(|p| serde_json::from_str(&p).ok()).unwrap_or(Value::Null),
                files,
            })
        },
    )
    .optional()
}

pub fn finish_job(conn: &Connection, id: i64, o: &Outcome) -> rusqlite::Result<()> {
    let status = if o.error.is_some() { "error" } else { "done" };
    conn.execute(
        "UPDATE jobs SET status=?2, finished_at=datetime('now'), result=?3, reasoning=?4, error=?5,
         prompt_tokens=?6, completion_tokens=?7 WHERE id=?1",
        params![id, status, o.result, o.reasoning, o.error, o.prompt_tokens, o.completion_tokens],
    )?;
    Ok(())
}

/// Re-queues running jobs whose worker process no longer exists (crashed or exited session).
pub fn requeue_orphans(conn: &Connection) -> rusqlite::Result<usize> {
    let mut stmt = conn.prepare("SELECT id, worker_pid FROM jobs WHERE status='running'")?;
    let running: Vec<(i64, Option<i64>)> =
        stmt.query_map([], |r| Ok((r.get(0)?, r.get(1)?)))?.collect::<Result<_, _>>()?;
    let mut n = 0;
    for (id, pid) in running {
        let alive = pid.is_some_and(|p| std::path::Path::new(&format!("/proc/{p}")).exists());
        if !alive {
            n += conn.execute(
                "UPDATE jobs SET status='pending', started_at=NULL, worker_pid=NULL
                 WHERE id=?1 AND status='running' AND worker_pid IS ?2",
                params![id, pid],
            )?;
        }
    }
    Ok(n)
}

fn stored_files(json: Option<String>) -> Vec<Value> {
    json.and_then(|j| serde_json::from_str::<Vec<Value>>(&j).ok()).unwrap_or_default()
}

fn full_row(r: &Row) -> rusqlite::Result<Value> {
    let params: Option<String> = r.get("params")?;
    // Paths and sizes only: echoing file contents back would cost the caller the tokens it saved.
    let files: Vec<Value> = stored_files(r.get("files")?)
        .iter()
        .map(|f| json!({"path": f["path"], "bytes": f["content"].as_str().map_or(0, str::len)}))
        .collect();
    Ok(json!({
        "id": r.get::<_, i64>("id")?,
        "session_id": r.get::<_, Option<String>>("session_id")?,
        "status": r.get::<_, String>("status")?,
        "created_at": r.get::<_, String>("created_at")?,
        "started_at": r.get::<_, Option<String>>("started_at")?,
        "finished_at": r.get::<_, Option<String>>("finished_at")?,
        "system": r.get::<_, Option<String>>("system")?,
        "prompt": r.get::<_, String>("prompt")?,
        "files": files,
        "params": params.and_then(|p| serde_json::from_str::<Value>(&p).ok()),
        "result": r.get::<_, Option<String>>("result")?,
        "reasoning": r.get::<_, Option<String>>("reasoning")?,
        "error": r.get::<_, Option<String>>("error")?,
        "prompt_tokens": r.get::<_, Option<i64>>("prompt_tokens")?,
        "completion_tokens": r.get::<_, Option<i64>>("completion_tokens")?,
    }))
}

pub fn get_job(conn: &Connection, id: i64) -> rusqlite::Result<Option<Value>> {
    conn.query_row("SELECT * FROM jobs WHERE id=?1", [id], full_row).optional()
}

pub enum Scope<'a> {
    All,
    Session(&'a str),
}

pub enum Field {
    Prompt,
    Result,
    Both,
}

pub fn list_jobs(
    conn: &Connection,
    scope: Scope,
    words: Option<&str>,
    field: Field,
    status: Option<&str>,
    limit: i64,
    offset: i64,
) -> rusqlite::Result<Vec<Value>> {
    let session = match scope {
        Scope::All => None,
        Scope::Session(s) => Some(s),
    };
    // FTS5 column filter: `{prompt} : (<user query>)` restricts every term to that column.
    let fts = words.map(|w| match field {
        Field::Prompt => format!("{{prompt}} : ({w})"),
        Field::Result => format!("{{result}} : ({w})"),
        Field::Both => w.to_string(),
    });
    let snippet_col = match field {
        Field::Result => 1,
        _ => -1,
    };
    let sql = if fts.is_some() {
        format!(
            "SELECT j.id, j.session_id, j.created_at, j.status,
               substr(j.prompt, 1, 200), substr(j.result, 1, 200),
               snippet(jobs_fts, {snippet_col}, '[', ']', '…', 12)
             FROM jobs_fts JOIN jobs j ON j.id = jobs_fts.rowid
             WHERE jobs_fts MATCH ?1 AND (?2 IS NULL OR j.session_id=?2) AND (?3 IS NULL OR j.status=?3)
             ORDER BY bm25(jobs_fts) LIMIT ?4 OFFSET ?5"
        )
    } else {
        "SELECT id, session_id, created_at, status, substr(prompt, 1, 200), substr(result, 1, 200), NULL
         FROM jobs WHERE ?1 IS NULL AND (?2 IS NULL OR session_id=?2) AND (?3 IS NULL OR status=?3)
         ORDER BY id DESC LIMIT ?4 OFFSET ?5"
            .to_string()
    };
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map(params![fts, session, status, limit, offset], |r| {
        Ok(json!({
            "id": r.get::<_, i64>(0)?,
            "session_id": r.get::<_, Option<String>>(1)?,
            "created_at": r.get::<_, String>(2)?,
            "status": r.get::<_, String>(3)?,
            "prompt": r.get::<_, String>(4)?,
            "result": r.get::<_, Option<String>>(5)?,
            "match": r.get::<_, Option<String>>(6)?,
        }))
    })?;
    rows.collect()
}

pub fn list_sessions(conn: &Connection, limit: i64) -> rusqlite::Result<Vec<Value>> {
    let mut stmt = conn.prepare(
        "SELECT session_id, count(*), min(created_at), max(created_at) FROM jobs
         GROUP BY session_id ORDER BY max(id) DESC LIMIT ?1",
    )?;
    let rows = stmt.query_map([limit], |r| {
        Ok(json!({
            "session_id": r.get::<_, Option<String>>(0)?,
            "jobs": r.get::<_, i64>(1)?,
            "first": r.get::<_, String>(2)?,
            "last": r.get::<_, String>(3)?,
        }))
    })?;
    rows.collect()
}
