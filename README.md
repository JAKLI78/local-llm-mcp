# local-llm

An MCP server that lets Claude Code hand work to a local model running in
[llama.cpp](https://github.com/ggml-org/llama.cpp)'s `llama-server`, and keeps a searchable history of
every prompt and result.

It is built to stay out of the model's way: one ~1.8 MB Rust binary, ~4–5 MB of RAM, no daemon, no
port. Claude Code starts it over stdio, and the history lives in one SQLite file.

```
Claude Code ──stdio (MCP)──▶ local-llm ──HTTP──▶ llama-server (/v1/chat/completions)
                                │
                                └─ ~/.local/share/local-llm/history.db (SQLite)
```

## Build and register

Requires Rust (`cargo`). SQLite is compiled in, so nothing else is needed.

```sh
cargo build --release
claude mcp add --scope user local-llm -- ~/Projects/local-llm/target/release/local-llm
```

Restart Claude Code; `/mcp` should list `local-llm` as connected. After rebuilding, restart Claude Code
again to pick up the new binary.

## Configuration

The llama-server address is read from `~/.config/local-llm/config.json`:

```json
{
  "host": "127.0.0.1",
  "port": 8080,
  "max_files_bytes": 1048576
}
```

`max_files_bytes` caps the total size of `files` per job. A missing file or key falls back to
`127.0.0.1:8080` and 1 MB. An invalid file makes the server exit with a
message naming the problem (shown by `claude mcp get local-llm`). Changes apply on the next Claude Code
start.

Environment variables (optional, e.g. `claude mcp add -e LLM_TIMEOUT=3600 ...`):

| Variable | Default | Meaning |
|---|---|---|
| `LLM_URL` | from config file | Full base URL, e.g. `http://10.0.0.5:8080`; overrides `host`/`port` (the config file is still read for `max_files_bytes`) |
| `LLM_DB` | `~/.local/share/local-llm/history.db` | History database path |
| `LLM_TIMEOUT` | `1800` | Seconds before a single model request is abandoned |

## Running llama-server

The service does not start the model. Run it yourself, for example:

```sh
./llama-server -m Qwen_Qwen3.6-35B-A3B-Q4_K_M.gguf \
  --cache-type-k q8_0 --cache-type-v q4_0 -fa on \
  -ngl 99 --n-cpu-moe 41 --device CUDA0 \
  -c 150000 --parallel 1 -t 6 -b 2048 -ub 2048 \
  --spec-type draft-mtp --spec-draft-n-max 2 \
  --chat-template-file chat_template.jinja
```

`--parallel 1` matches the service, which sends one request at a time, and saves VRAM. The K cache is
q8_0 because keys lose more quality than values when quantized; V stays q4_0 to fit VRAM. Sampling flags
are not needed: the service sends sampling with every request (see `code` below). `think: false`
needs a chat template that honours `enable_thinking` (the Qwen templates do).

### Speed (RTX 3060 Laptop 6 GB, i5-11400H, all experts in RAM)

| | Speed | Main knob |
|---|---|---|
| Writing | ~30 t/s | CPU-bound; `-t` = physical cores |
| Prompt reading | ~500 t/s at `-ub 2048` (~300 at 1024) | `-b`/`-ub`: expert weights cross PCIe once per batch, so bigger batches read faster |

- A bigger `-ub` needs more VRAM; `-c 150000` is what fits with `-ub 2048` and a q8_0 K cache (5.5 of
  6 GB at peak). Too much gives `CUDA error: the resource allocation failed` on the first request. The same happens with
  `--n-cpu-moe 40` on 6 GB.
- llama-server keeps the last prompt cached, and the service sends files before the question, so
  further questions about the same files skip re-reading them (seconds instead of minutes). Ask them back
  to back; with `--parallel 1` only the last prompt is kept.
- Thinking dominates job time (a 9-line function took 17k reasoning tokens, 8.5 min); `think: false`
  answered the same prompt in 4.5 s.

## Tools

| Tool | Arguments | Returns |
|---|---|---|
| `submit_task` | `prompt`, `system?`, `files?`, `think?`, `code?`, `temperature?`, `max_tokens?`, `session_id?` | Job id, immediately |
| `get_result` | `id`, `wait_seconds?` (0–600) | Status, result or error; waits for completion if asked |
| `list_history` | `words?`, `in?`, `session?`, `status?`, `limit?`, `offset?` | Job summaries with a match snippet |
| `list_sessions` | `limit?` | Claude Code sessions with job counts and first/last activity |
| `get_task` | `id` | Full record: prompt, system, params, file list, result, reasoning, tokens, timings |

- **`files`** — absolute paths of regular UTF-8 text files (no devices, pipes or directories), up to
  `max_files_bytes` total. Reads are capped, so a file that grows or misreports its size can't exceed it. The service reads them at submit time and
  sends them before the prompt, so Claude passes paths instead of pasting content. A copy is stored with
  the job; `get_task` shows only paths and sizes. At submit the request is also counted with
  llama-server's tokenizer and rejected if it would not fit the context with 16k tokens (or
  `max_tokens`) left for the answer. Logs run ~2 bytes per token, so ~270 KB is about the limit at
  `-c 150000`. If llama-server is down, the check is skipped.
- **`think: false`** — skips the model's reasoning. Simple jobs finish in seconds instead of minutes, at
  some cost in quality. Default is thinking on. If thinking uses up `max_tokens` before an answer, the job
  ends with an error saying so.
- **Sampling** — each request sends the Qwen3.6 model-card preset for its mode, so llama-server's own
  sampling flags don't matter: thinking 1.0 temp / 0.95 top_p / 1.5 presence penalty; `code: true` with
  thinking 0.6 / 0.95 / 0; no thinking 0.7 / 0.8 / 1.5 (`code: true` drops presence to 0). top_k 20, min_p 0
  throughout. `temperature` overrides the preset's.
- **Sessions** — each job is tagged with the submitting session (`CLAUDE_CODE_SESSION_ID`).
  `list_history` shows the current session by default; `session: "all"` or a session id looks wider.
- **`words`** — SQLite FTS5 search, case- and accent-insensitive: words are ANDed; also `"exact phrase"`,
  `prefix*`, `OR`, `NOT`. `in` is `prompt` (default), `result` or `both`. Matches are ranked best first.

On start the server also sends Claude Code usage instructions (when delegating pays off, when it does
not), so Claude can decide on its own; saying "use the local model" always works.

## Behaviour

- Jobs are saved before they run. If a Claude Code session exits mid-job, the next server to start picks
  the job up again (running jobs are tied to the worker's PID).
- Several Claude Code sessions can share one history database; a job never runs twice.
- Jobs run one at a time, oldest first.
- Errors from llama-server (down, HTTP error, timeout) end the job with `status: "error"` and the message.

## Database

`jobs` holds one row per job; `jobs_fts` is the full-text index over `prompt` and `result`, kept in sync
by triggers. Inspect it directly with `sqlite3 ~/.local/share/local-llm/history.db`. Older databases gain
new columns automatically on start.

## Source

| File | Contents |
|---|---|
| `src/main.rs` | Config, worker thread |
| `src/mcp.rs` | MCP protocol over stdio, tool definitions, file reading |
| `src/db.rs` | SQLite schema, job queue, history queries |
| `src/llm.rs` | llama-server client |
