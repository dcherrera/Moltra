# Moltra — HTTP API Reference

The server speaks HTTP/1.1 over TCP. Every response carries
`Access-Control-Allow-Origin: *` and `Connection: close`. No authentication.
All bodies are JSON unless noted (SSE for streaming).

---

## Routes

| Method | Path | Handler | Audience |
|--------|------|---------|----------|
| `GET` | `/` | health | client / operator |
| `OPTIONS` | `*` | CORS preflight | client |
| `GET` | `/v1/models` | list models | client |
| `POST` | `/v1/chat/completions` | chat completion | client |
| `POST` | `/v1/embeddings` | text embeddings | client |
| `POST` | `/v1/audio/transcriptions` | speech to text | client |
| `POST`, `DELETE` | `/v1/audio/transcriptions/sessions…` | live speech to text (push audio, read the text so far) | client |
| `POST` | `/v1/audio/generations` | songs from a music model | client |
| `POST` | `/v1/audio/speech` | narration from a speech model | client |
| `GET` | `/v1/audio/voices` | a speech model's preset voices | client |
| `POST` | `/v1/audio/voices/encode` | a cloned voice file from a reference clip | client |
| `POST` | `/v1/frames/interpolations` | in-betweens of two keyframes | client |
| `GET` | `/admin/models` | list live model instances | operator |
| `POST` | `/admin/models/load` | load a model | operator |
| `POST` | `/admin/models/unload` | unload a model | operator |
| `GET` | `/admin/dies` | die status | operator |
| `POST` | `/admin/session/export` | export a session's state as a blob | operator |
| `POST` | `/session/restore` | restore a session from a blob | client |
| `POST` | `/session/release` | free a session's slot | client |
| `GET` | `/session/estimate` | warm-restore vs re-prefill time estimate | client |
| `GET` | `/session/watch` | hold a session alive while connected | client |

Any other path → `404 {"error":{"message":"unknown route","type":"not_found","code":null}}`.

### Request bodies

Every route takes a body with `Content-Length` or `Transfer-Encoding: chunked` (chunk extensions and
trailers are dropped); `Expect: 100-continue` gets the interim `100` first. The body is held in host RAM
while its request runs.

| Status | `type` | When |
|--------|--------|------|
| 413 | `payload_too_large` | Body over `--max-body-mb` / `MOLTRA_MAX_BODY_MB` (default 512 MiB); a chunked body is refused as soon as a chunk would cross it |
| 400 | `invalid_request_error` | Malformed chunked framing, or a `Transfer-Encoding` that does not end in `chunked` |
| 501 | `not_implemented` | A transfer coding other than `chunked` (e.g. `gzip, chunked`) |
| 408 | `request_timeout` | No byte for `MOLTRA_READ_TIMEOUT_MS` (default 60 s) while the request is read |

---

## GET /

Health check. Always 200.

**Response:**
```json
{"service":"moltra","status":"ok","backend":"cuda",
 "build":"5d818bfd1c9a","accelerator":true,"dies_visible":8}
```

| Field | Type | Meaning |
|-------|------|---------|
| `backend` | string | The accelerator backend this binary was COMPILED with: `cuda`, `tt`, `metal`, `cpu`. Compile-time constant, not a probe. |
| `build` | string | Commit this binary was built from (`-dirty` when the tree was not clean), or `unknown`. |
| `accelerator` | bool | False means every forward pass in this process runs on the host CPU, whatever the flags say. |
| `dies_visible` | int | Dies the die manager holds (`pn_dm_count()`). `0` on a CUDA build means no driver / no card / empty `CUDA_VISIBLE_DEVICES`. |

The cheapest route on the server is also the one that answers "what am I
running?" — see [`GET /v1/models`](#backend--build--what-this-binary-actually-is)
for why that question needed an endpoint at all.

---

## OPTIONS \*

CORS preflight. Always 200 with `{}` body.

---

## GET /v1/models

**Serve's own endpoint** (`openai_chat.c:oai_handle_models`, `serve_command.c:dispatch`):
same-name replica slots (multi-die LB copies) are deduplicated — clients see one
logical id per served name. The response does **not** include `live` or `free_slots`.

**Response — 200:**
```json
{
  "object": "list",
  "backend": "cuda",
  "build": "5d818bfd1c9a",
  "data": [
    {
      "id": "my-model",
      "object": "model",
      "created": 0,
      "owned_by": "moltra",
      "max_sessions": 4,
      "max_concurrent": 4,
      "context_window": 32000,
      "tool_choice_required_with_thinking": true,
      "think_history": ["as_sent"],
      "graphs": {"live": 30, "total": 40, "failed": 0,
                 "ineligible": 10, "pending": 0},
      "attention": {"ondie": 10, "host": 0, "total": 10}
    }
  ]
}
```

| Field | Type | Meaning |
|-------|------|---------|
| `backend` | string | **Top-level.** The accelerator backend this binary was COMPILED with: `cuda`, `tt`, `metal` or `cpu`. Compile-time constant, not a probe. |
| `build` | string | **Top-level.** The commit this binary was built from (`-dirty` suffixed when the tree was not clean), or `unknown`. |
| `id` | string | The routing key for `model` on a completion |
| `max_sessions` | int | RESIDENCY: how many conversations may hold KV at once |
| `max_concurrent` | int | CONCURRENCY: how many requests this model ACTUALLY decodes at once — the **served** value (`bs_get_load` capacity), not the configured cap. See below. |
| `context_window` | int | **Per-session context window in tokens** — see below. Omitted when unknown. |
| `tool_choice_required_with_thinking` | bool | `true` when `tool_choice: "required"` may be sent with thinking on: the think block is unconstrained and the turn ends in a parsed tool call (the think-gated grammar models ORNITH_JSON and QWEN_XML; `false` for MiniCPM's attribute dialect, which no grammar models, and for every model when `MOLTRA_TOOL_GRAMMAR=0`). |
| `think_history` | array | The request `think_history` values this model honours. Always present. `as_sent` on every backend; `drop_last` where a turn-start state is kept (CUDA batched turn checkpoints; the single-user qwen35 path's turn snapshot; the TT card's band checkpoint). |
| `graphs` | object | **CUDA-graph residency** — see below. Omitted when the model has no graph slots. |
| `attention` | object | **Attention-path residency** — see below. Omitted until the forward has reached an attention layer. |
| `capabilities` | array | What the model serves beyond chat: `"transcription"` (`POST /v1/audio/transcriptions`), `"music"` (`POST /v1/audio/generations`), `"speech"` (text to speech, `POST /v1/audio/speech`), `"voice_clone"` (`POST /v1/audio/voices/encode`), `"interpolation"` (`POST /v1/frames/interpolations`). Omitted for a model with none. |

### `backend` / `build` — what this binary actually is

Top-level on the response, not per-model, because it is a property of the
process: the accelerator backend it was **compiled** with (`cuda`, `tt`, `metal`,
`cpu`) and the commit it came from.

Compile-time constant, deliberately — not a runtime probe. A serve whose binary
has no CUDA compiled in cannot use a GPU whatever the driver reports, and the
completion text is identical either way, so nothing downstream can detect it
from the output.

The same values are on `GET /` (plus `dies_visible`), and out of band from
`moltra --backend`, which prints one lowercase token for a deploy script to
assert against.

### `max_concurrent` — the SERVED number, not the configured cap

`max_concurrent` on `/v1/models` is what the model actually decodes at once
(`bs_get_load`'s capacity), which is **not** always what `--max-concurrent` asked
for. It reads `1` whenever there is no batch scheduler — no CUDA compiled in,
`QWEN35_BATCH_SLOTS` off, `bs_create` failed — and it drops below the cap when
the memory-pressure ladder clamps the slot count.

Same argument as `context_window` below: a client sizes its in-flight requests
from this number, so advertising a cap the serve cannot honour (e.g. `2` with no
scheduler, which turns every second concurrent chat into a `429`) is worse than
advertising nothing.

Operators still get the configured value: `/admin/models` carries **both**, as
`max_concurrent` (served) and `max_concurrent_configured` (asked for). Seeing
them differ is the signal.

### `context_window` — the advertised window

`context_window` is the window a client may actually plan a prompt against, in
tokens. It is the **effective** window (`pn_effective_ctx_window`): the operator's
`--ctx-cap` **after** the reactive memory ladder's runtime clamp — *not* the
configured cap, and not the model's theoretical maximum.

That distinction is the whole point of the field. Publishing the configured cap
while admission enforces a smaller one hands the client a prefill the serve then
rejects — on a K80 that rejection lands after minutes of cold-prefill TTFT, and it
lands mid-task.

Two properties clients depend on:

- **It is the same number a completion reports as `usage.kv_cap`.** The model list
  is the client's INITIAL plan; `kv_cap` is the LIVE truth on every turn. A client
  that reads both needs no polling and no extra endpoint to notice a mid-session
  clamp.
- **It is additive and omitted when unknown.** A plain OpenAI-compatible client
  ignores the extra key; a client that reads it never sees a `0` it has to
  special-case. An absent field means *undetected*; a client should fall back to
  a conservative window rather than guess.

Field name: Moltra emits `context_window`. Clients that detect the window from
other servers' spellings (`context_length`, `max_model_len`, `n_ctx`, ...) need
to accept this one.

### `graphs` — CUDA-graph residency

Each layer of the hybrid stack can hold a captured CUDA graph that collapses its
~13-30 kernel launches into one replay. Across 40 layers those graphs are worth
about 1.8 ms/step. A capture that **fails** falls back to the direct kernel body
and produces **correct output** — so losing them costs only speed, silently.
This object is the only surface that reports it.

| Key | Meaning |
|-----|---------|
| `live` | Slots holding a captured graph right now |
| `total` | Slots the forward has actually reached (see below) |
| `failed` | Attempted and did not stick — **the only value that is a fault** |
| `ineligible` | Gated out; this model never captures. **Not a fault.** |
| `pending` | Eligible, warming up, no attempt yet |
| `gave_up` | Subset of `failed` whose bounded retry budget is spent (omitted when 0) |

**`ineligible` is normal.** The captured path requires the grouped MoE kernel,
which requires Q3_K expert tensors. A Q5_K_M model reports `live 0 / total 40 /
ineligible 40 / failed 0` — correct behaviour, zero exposure, and also zero of
the +4%. Read `failed`, not `live/total`, to decide whether something is wrong.

**`total` counts only exercised slots.** A serve decoding batched never touches
its single-token graph slots, so those are not reported as missing graphs.

A failed capture is retried on a bounded backoff and only stops after the budget
is spent, so a transient `failed` on one read that is `live` on the next is the
system self-healing, not a flapping metric.

### `attention` — on-die vs host-softmax residency

The same argument as `graphs`, only much sharper. Each full-attention layer
normally runs the on-die flash kernels. When it cannot it falls back to host-side
causal GQA softmax on the serve host's CPU — the exact wall this engine was built
to escape (it was 87.5% of an 8k prefill; moving attention on-die took that
prefill from 26 minutes to 3.82). The fallback returns the **same tokens**, logs
nothing per step, and on the depth bench costs **13.02 -> 1.22 tok/s** (K=2,
depth 4096) — and it worsens with context, because host softmax is O(context)
per layer per token. Without
this object a user simply waits, and nothing anywhere says why.

| Key | Meaning |
|-----|---------|
| `ondie` | Attention layers running the on-die flash kernels right now. |
| `host` | Layers on the host-softmax fallback — **any non-zero value is a fault** |
| `total` | Layers the forward has actually reached (same rule as `graphs.total`) |
| `gave_up` | Layers whose KV-ring allocation spent its retry budget (omitted when 0) |
| `impossible` | Subset of `gave_up`: the rings cannot fit this die at all (omitted when 0) |

`ondie + host == total`. Unlike `graphs`, there is no benign state here: `host >
0` always means this model is serving degraded, and the `reasons` histogram on
`/admin/models` says why. The two common causes are a per-slot KV-ring allocation
that did not fit (lower `--ctx-cap` or `--max-sessions`) and a session that has
run past the KV window, which wraps the ring.

A ring allocation that fails is retried on a bounded backoff, so a `host` reading
that clears on the next poll is the system self-healing. `gave_up` is the number
that should page someone.

No error cases (returns an empty `data` array when nothing is loaded).

**Router's `/v1/models`** (`registry.c:reg_models_json`) is a different shape: it
aggregates across live serve instances and adds `live` (count of live instances serving
that id) and `free_slots` (summed across live replicas). Do not conflate the two.

The router also emits `context_window`, aggregated the only honest way: the
**minimum** across that model_id's live replicas (a dispatch may land on any of
them), and **omitted entirely** if any live replica has not reported one. Serve
instances report their window on both `/registry/register` and every
`/registry/heartbeat`, because the ladder can move it at runtime.

---

## POST /v1/chat/completions

OpenAI-compatible chat completion. Supports streaming (SSE) and non-streaming.
Includes reasoning (`<think>…</think>` split) and tool-call support.

### Request headers

| Header | Required | Effect |
|--------|----------|--------|
| `Content-Type: application/json` | no | Not checked; the body is parsed as JSON regardless. |
| `X-Session-Id: <sid>` | no | Prefix-cache session key. A body key (`session_id`, `prompt_cache_key`, `promptCacheKey`) takes precedence. opencode sends this header on every request. |
| `X-Moltra-Replica: <N>` | no | Replica (copy) of the model to bind a new session to. The body's `replica` takes precedence. The old name `X-Pantheon-Replica` still works; with both, `X-Moltra-Replica` wins. See [Replicas](#replicas). |

### Request body

```json
{
  "model": "my-model",
  "messages": [
    {"role": "system", "content": "..."},
    {"role": "user",   "content": "hello"}
  ],
  "temperature":  0.7,
  "top_p":        0.95,
  "top_k":        40,
  "max_tokens":   1024,
  "stop":         ["<|im_end|>"],
  "stream":       false,
  "tools":        [...],
  "tool_choice":  "auto",
  "session_id":   "abc123"
}
```

| Field | Type | Default | Notes |
|-------|------|---------|-------|
| `model` | string | — | Routing key. With one loaded model, any value (or absent) routes to it. With multiple models, must match a served name exactly; unknown → 404. |
| `messages` | array | *required* | Non-empty array of `{role, content}`. Roles: `system`, `user`, `assistant`, `tool`; a missing role is treated as `user`. `content` must be a string — any other type (e.g. an array of content parts) is read as empty. |
| `messages[].reasoning_content` | string | unset | Assistant turns only. The reasoning this serve returned for that turn; replayed into the prompt so a session can resume from its prefix cache. |
| `messages[].tool_calls` | array | unset | Assistant turns only. Rendered back into the prompt in the model's tool dialect. |
| `temperature` | float | `0.7` | `<= 0` is greedy argmax. |
| `top_p` | float | `0.95` | Nucleus sampling. |
| `top_k` | int | `40` | Top-K sampling. |
| `max_tokens` | int | `1024` | Max completion tokens. `0` or negative → `512`. Clamped to 1048576. |
| `max_completion_tokens` | int | `1024` | Alias; `max_tokens` wins if both are present. |
| `stop` | string or array | unset | Stop strings. |
| `stream` | bool | `false` | `true` → SSE (`text/event-stream`). |
| `stream_options.include_usage` | bool | `false` | Streaming only: send a terminal `usage` chunk before `[DONE]`. When the serve runs with `--stream-include-usage` (or `PN_STREAM_INCLUDE_USAGE=1`) the default is `true`; an explicit value in the request always wins. |
| `seed` | number | unset | Makes sampling reproducible. With `n` > 1, choice *i* uses `seed + i`. |
| `presence_penalty` | float | `0` | Clamped to [-2, 2]. |
| `frequency_penalty` | float | `0` | Clamped to [-2, 2]. |
| `logit_bias` | object | unset | `{"<token id>": bias}`; bias clamped to [-100, 100]. Non-numeric keys or values are skipped. |
| `logprobs` | bool | `false` | Return per-token log-probabilities (`choices[].logprobs.content[]`, with `token`, `logprob`, `bytes`). |
| `top_logprobs` | int | `0` | Alternatives per token; clamped to [0, 20]. |
| `n` | int | `1` | Number of completions. Each is a full separate decode (only the first uses the session's prefix cache). Capped at 8; a larger `n` returns 8 and sets `n_status: "capped_to_8"`. |
| `response_format` | object | `{"type":"text"}` | `json_object` constrains the answer to valid JSON. `json_schema` gets the same JSON constraint but the schema's shape is **not** enforced. See `response_format_status` below. |
| `enable_thinking` | bool | unset | Think-style templates: `true` opens a think block, `false` prefills a closed one. Absent → the `MOLTRA_NO_THINK` env decides. |
| `think_history` | string | unset | What the session's KV holds of earlier think blocks. `as_sent`: the KV must equal this request as rendered — the batched ladder skips every warm rung and resumes at the system-prefix snapshot (or cold); the single-user cache and the TT card checkpoint never resume past the request's first think block. `drop_last` (advertised where built): the client dropped the last turn's think block; the request resumes at that turn's start (batched: the turn checkpoint, when its KV is exactly the request's prefix; single-user: the turn snapshot saved at the start of the last request that carried `think_history`; TT: the card's band checkpoint, which a `think_history` request keeps at or below its turn start, ≤ 31 tokens back), else as `as_sent` (usage `resume` says which). Unknown values are ignored (logged once). Advertised per model in `GET /v1/models`. |
| `reasoning_budget` | int | per-model | Force `</think>` after N reasoning tokens. Overrides the model's `--reasoning-budget`; `0` or negative disables it. `max_reasoning_tokens` is an alias (`reasoning_budget` wins). The cap run keeps the model's `--reasoning-reserve` of `max_tokens` for the answer and closes on a line end near the cap (see `--reasoning-budget`). |
| `tools` | array | unset | OpenAI-format tool definitions. Rendered into a system turn in the model's tool dialect (below). Ignored when `tool_choice` is `"none"`. |
| `tool_choice` | string or object | `"auto"` | `"none"` disables tools. `"required"` forces a call: the grammar is armed by default (`MOLTRA_TOOL_GRAMMAR=0` opts out). With thinking on the think block is unconstrained and the call is compelled from `</think>` (models advertising `tool_choice_required_with_thinking`). `{"type":"function","function":{"name":"X"}}` is enforced only when `MOLTRA_TOOL_GRAMMAR=1`; otherwise it behaves like `"auto"`. |
| `session_id` | string | unset | Prefix-cache session key (overrides `X-Session-Id`). Enables delta prefill on later turns of the same session. |
| `prompt_cache_key` / `promptCacheKey` | string | unset | Aliases for `session_id` (OpenAI's name; opencode's camelCase body field). Order: `session_id`, `prompt_cache_key`, `promptCacheKey`, then the `X-Session-Id` header. |
| `replica` | int >= 1 | unset | Replica to bind a new session to (overrides `X-Moltra-Replica`). Absent → the least busy replica. See [Replicas](#replicas). |

### Replicas

One model name may be loaded several times (copies on different dies, possibly
with different load options). Each copy has a number, `replica` in
`GET /admin/models` (Moltra Local: the same number as its loaded list).

- A new session (its first request, prewarm included) binds to the copy the
  request names, and only to it. A copy that is not loaded is
  `404 replica_not_found`; a copy with no free session slot is
  `429 model_at_session_capacity` whose message names the model and the copy.
  Neither is ever re-routed to another copy, and the refused session stays
  unbound, so a retry may name another copy.
- A session already bound keeps its copy (its KV lives there); a later request
  naming another copy is served by the bound one, and the response header says so.
- No `replica` = the least busy copy, as before.
- `sessions_used` in `GET /admin/models` (and Moltra Local's
  `GET /local/models/loaded`) counts the sessions bound to each copy.
- Every response after routing (JSON, SSE and errors) carries
  `X-Moltra-Replica: <serving copy>` and the same value as `X-Pantheon-Replica`.
- `/session/restore` and `/session/watch` bind sessions too and take the same
  pin (`replica` body field / `?replica=N` query, or the header).

### Tool calling

Tools are rendered into a system turn (merged with a leading `system` message)
in the dialect the routed model emits. The dialect is chosen from the model name
and architecture (`tool_calling.c:tc_dialect_for_model`), not from the GGUF chat
template:

| Dialect | Used for | Call syntax |
|---------|----------|-------------|
| Qwen3-Coder XML | default | `<tool_call><function=NAME><parameter=KEY>VALUE</parameter></function></tool_call>` |
| MiniCPM XML | Llama-arch models whose template adds BOS (MiniCPM5) | `<function name="NAME"><param name="KEY">VALUE</param>…` |
| JSON | served names starting `ornith` | fenced or bare `{"function"\|"name": NAME, "arguments": {…}}` |

The model's output is parsed into OpenAI `tool_calls`, with arguments typed from
each tool's JSON schema. `MOLTRA_TOOL_GRAMMAR` decides which requests are
grammar-constrained:

| Value | Constrained requests |
|-------|----------------------|
| unset (default) | `tool_choice: "required"` only — after reasoning, the output is one well-formed call to an offered tool, arguments typed and `required` keys present. Everything else decodes **unconstrained**. |
| `1` | every request with tools: `"auto"` masks once a call opener appears; `"required"` and a named function compel a call. |
| `0` | none — `"required"` is unconstrained too. |

On the Tenstorrent serve a `"required"` turn keeps speculative decoding: drafts
are checked against the grammar and the output equals non-speculative
constrained decoding. On a `"required"` turn (every dialect, single-user and
batched) an end token is refused before the call opens and, inside the call,
allowed only where the call can still be closed; the serve then appends the
closing text. Any other call the model started but did not finish is left
out of `tool_calls` and reported in `tool_call_error` (`code`, optional
`function`, `parameter`, `message`) on the choice.

`tools` and `response_format` cannot both constrain one decode: when the request
carries tools, tools win and `response_format_status` is `"ignored_tools_present"`.

### Non-streaming response — 200

```json
{
  "id": "chatcmpl-a1b2c3d4",
  "object": "chat.completion",
  "created": 1720000000,
  "model": "my-model",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "Hello!",
      "reasoning_content": "...",
      "tool_calls": [...]
    },
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 7,
    "total_tokens": 19,
    "prompt_tokens_details": {"cached_tokens": 0},
    "kv_used": 12,
    "kv_cap": 32000,
    "resume": "cold",
    "prefill_tokens": 12,
    "timings": {
      "prompt_n": 12, "prompt_ms": 31.2,
      "prompt_per_token_ms": 2.6, "prompt_per_second": 384.6,
      "predicted_n": 7, "predicted_ms": 175.0,
      "predicted_per_token_ms": 25.0, "predicted_per_second": 40.0
    }
  }
}
```

- `reasoning_content` — the text inside a `<think>…</think>` block; present only
  when non-empty. Only think-style chat templates with thinking on produce it.
  Non-think templates (plain ChatML such as SmolLM2, Mistral, Phi-3) return the
  whole answer as `content`.
- `tool_calls` — present when a call was parsed; `finish_reason` is then
  `"tool_calls"`. `content` is `null` for a pure tool call.
- `finish_reason` — `stop`, `length`, `tool_calls`, or `repetition_loop` (the
  decode was stopped because the model was looping; outranks `tool_calls`).
- `logprobs` — on the choice, when requested.
- `prompt_tokens_details.cached_tokens` — prompt tokens reused from the prefix
  cache rather than computed. Always present (`0` on a cold turn).
- `timings` (inside `usage`; non-streaming body and the stream usage chunk) —
  numbers only, llama.cpp's field names. `prompt_n` is the prompt tokens
  actually computed (`prefill_tokens`) and `prompt_ms` the prefill wall time;
  `predicted_n` / `predicted_ms` the generated tokens and the generation wall
  time (from the end of prefill). `*_per_second` is `n / (ms / 1000)`,
  `*_per_token_ms` is `ms / n`; a rate is `0` when its tokens or time are `0`.
  With `n` > 1 the counts and times are summed across choices.
- `kv_used` — this session's KV occupancy in tokens after this turn.
- `kv_cap` — the **effective** per-session context window, the same number
  `GET /v1/models` advertises as `context_window`, re-read every turn. If the
  memory ladder moves the window mid-session, the next completion carries the
  new value. Treat the model list as the initial plan and this as authoritative.
- `resume` — the rung this turn resumed on: `exact` (committed history is a
  prefix), `projection` (the think-elided / reasoning-bearing projection),
  `partial` (an aborted prefill's prefix, or the plain-KV longest-common-prefix
  rewind), `turn_ckpt` (the turn-start checkpoint; on TT the band checkpoint),
  `div_ckpt` (the divergence checkpoint), `sys_prefix` (the system-prefix
  snapshot) or `cold`. Always present, also in the streaming usage chunk.
- `prefill_tokens` — prompt tokens this turn prefilled (`prompt_tokens` minus
  the resume point).
- `session_conflict: true` (inside `usage`) — two conversations are sharing one
  session id, so neither can resume from cache.
- `response_format_status` (top-level, when the request sent `response_format`)
  — `applied`, `schema_downgraded`, `ignored_tools_present`,
  `ignored_unknown_type`, or `not_enforced` (a constraint was armed but the
  output did not close a complete JSON object).
- `n_status` (top-level) — why fewer choices came back than `n` asked for:
  `capped_to_8`, `partial_slot_unavailable`, `partial_generation_failed`.
- `usage` covers the whole request: the prompt is counted once, completion
  tokens are summed across choices.

A prompt longer than the effective window is **refused** with
`context_over_budget` (below); nothing is silently dropped. The
`context_capped` field the writer supports is never set by the current
generation path.

### Streaming response — 200 (SSE)

`Content-Type: text/event-stream`. Each chunk is:

```
data: {"id":"chatcmpl-...", "object":"chat.completion.chunk", "created":...,
       "model":"...", "choices":[{"index":0,"delta":{...},"finish_reason":null}]}

```

Delta fields emitted in order:

1. `{"role":"assistant"}` — first chunk of each choice.
2. `{"reasoning_content":"<fragment>"}` — inside a think block (think-style templates only).
3. `{"content":"<fragment>"}` — answer text. `logprobs` rides the chunk carrying those tokens.
4. Tool-call chunks (when a call was parsed):
   - Opening: `{"tool_calls":[{"index":0,"id":"...","type":"function","function":{"name":"...","arguments":""}}]}`
   - Arguments: `{"tool_calls":[{"index":0,"function":{"arguments":"..."}}]}`
5. Closing chunk: `{"delta":{},"finish_reason":"..."}`. Carries `tool_call_error`
   on the choice and `response_format_status` top-level when applicable.
6. With `stream_options.include_usage` (or the serve-wide `--stream-include-usage` default): a chunk with `"choices":[]` and `usage`, including `timings`.
7. Terminal sentinel: `data: [DONE]`

With `n` > 1 the choices stream one after another, told apart by `choices[].index`.
A client that disconnects aborts the turn and frees its slot.

Errors detected after the stream opened cannot change the status code:
`context_over_budget` is sent as a terminal event
`data: {"error":{"message":"...","type":"context_over_budget","code":null,"kv_used":N,"kv_cap":M}}`
and the stream ends; other generation failures close the choice with
`finish_reason: "stop"`.

### Error responses

| Status | `type` | Condition |
|--------|--------|-----------|
| 400 | `invalid_request_error` | Empty body, malformed JSON, body not an object, `messages` missing or empty, `replica` / `X-Moltra-Replica` not an integer >= 1 |
| 404 | `model_not_found` | Several models loaded and `model` matches none |
| 404 | `replica_not_found` | The requested replica of the model is not loaded (the message lists the loaded ones) |
| 422 | `context_over_budget` | Prompt exceeds the effective per-session window. Not transient: shorten the conversation and retry. Non-streaming: `kv_used`/`kv_cap` are in the message text; streaming: they are fields of the error object. |
| 429 | `server_busy` | Single-user path: a generation is already running on this model. Batched path: all slots busy and the queue full, or 30 s queue wait timed out. `Retry-After` when the scheduler supplies one. |
| 429 | `model_at_session_capacity` | A new `session_id` while every session slot (`max_sessions`) holds a live session. `Retry-After: 30`; the message estimates the re-prefill time. |
| 503 | `no_models_loaded` | No model loaded |
| 503 | `server_memory_constrained` | Host memory pressure: admission refused the prompt, or the queue is full under critical pressure |
| 503 | `server_shutting_down` | Server is draining for shutdown. `Retry-After: 1` when refused at the route. |
| 500 | `server_error` | Generation failed / out of memory |

Source: `openai_chat.c:oai_handle_chat`, `serve_generation.c:sg_run_completion`,
`serve_command.c:dispatch`.

---

## POST /v1/embeddings

OpenAI-compatible text embeddings, from a model whose GGUF declares last-token pooling
(`<arch>.pooling_type` = 3), e.g. Qwen3-Embedding. Load it like any other model:

```sh
moltra serve --model Qwen3-Embedding-0.6B-Q8_0.gguf --name qwen3-embedding-0.6b --ctx-cap 8192
curl -s localhost:8080/v1/embeddings -H 'Content-Type: application/json' \
    -d '{"model":"qwen3-embedding-0.6b","input":["first text","second text"]}'
```

### Request body

| Field | Type | Notes |
|---|---|---|
| `input` | string or array of strings | Required. 1-2048 non-empty strings. Token-id arrays are refused. |
| `model` | string | Routed like chat: with one model loaded any name reaches it (outside gateway mode). |
| `encoding_format` | `"float"` (default) or `"base64"` | `base64` is the vector's little-endian float32 bytes. |
| `dimensions` | integer | Keep the first N components and re-normalise (Matryoshka). Only meaningful for models trained for it; Qwen3-Embedding supports 32-1024. |
| `user` | string | Accepted, ignored. |

### What a vector is

- The final-RMSNorm hidden state of the **last token**, after the tokenizer's EOS is
  appended to the text (what the reference tokenizer does), **L2-normalised**: cosine
  similarity is a plain dot product.
- Dimension: the model's hidden size (1024 for Qwen3-Embedding-0.6B), or `dimensions`.
- Each input runs alone from position 0, so a vector is bit-identical whether the text
  came alone, inside a batch, or in another order.
- Inputs are not altered. Qwen3-Embedding expects **queries** to carry an instruction,
  `Instruct: <task>\nQuery:<query>`, and documents to go in as-is; the client adds it.
- Every input must fit the model's context window (`--ctx-cap`, default the GGUF context
  clamped by host RAM). All inputs are tokenized and checked before any is embedded.
- Runs on the CPU forward. A model placed on accelerator dies answers 400.

### Response — 200

```json
{
  "object": "list",
  "data": [
    {"object": "embedding", "index": 0, "embedding": [-0.0115829874, 0.019742066, "..."]}
  ],
  "model": "qwen3-embedding-0.6b",
  "usage": {"prompt_tokens": 11, "total_tokens": 11}
}
```

Floats are printed with 9 significant digits, so they parse back to the exact float32.
`usage.prompt_tokens` counts every input's tokens, EOS included. Each request writes one
`[usage]` line (`id=embd-…`, `choices` = number of inputs).

A chat request to an embedding model is refused (`400 model_not_supported`): the
embeddings route owns that model's state.

### Error responses

All errors use the OpenAI shape (`error.type`, `error.code`, `error.param`).

| Status | `code` | Condition |
|--------|--------|-----------|
| 400 | `invalid_json` | Body is not a JSON object |
| 400 | `missing_required_parameter` | No `input` |
| 400 | `invalid_input` | Empty string, empty array, more than 2048 inputs |
| 400 | `unsupported_parameter` | Token-id input; `encoding_format` other than `float` / `base64` |
| 400 | `invalid_type` / `invalid_value` | `model` not a string; `dimensions` not an integer in 1..dimension |
| 400 | `context_length_exceeded` | An input has more tokens than the context window (the message names it) |
| 400 | `model_not_supported` | The model is not an embedding model, or is placed on accelerator dies |
| 404 | `model_not_found` | Several models loaded (or gateway mode) and `model` matches none |
| 503 | `no_models_loaded` | No model loaded |
| 503 | `server_shutting_down` | Server is draining |

Source: `openai_embeddings.c`, `embeddings_request.c`, `src/core/embed.c`.

---

## POST /v1/audio/transcriptions

OpenAI-compatible speech to text, from a speech model (one the installed transcription
backend recognises). The body is `multipart/form-data`:

```sh
curl -s localhost:8080/v1/audio/transcriptions -F file=@clip.wav -F model=qwen3-asr-1.7b
curl -sN localhost:8080/v1/audio/transcriptions -F file=@clip.wav -F stream=true
```

### Request fields

| Field | Notes |
|---|---|
| `file` | Required: the audio file part (with a filename). WAV in this version. Up to `PN_AUDIO_MAX_BYTES` (default 25 MB). |
| `model` | Routed like chat: with one model loaded any name reaches it (outside gateway mode). |
| `language` | ISO-639-1 code (`en`, `fr`, `zh`; `yue` Cantonese, `tl`/`fil` Filipino) or the language's English name, any case. Forces that language; absent = detected. |
| `prompt` | Free text that biases the transcript (names, terms). |
| `response_format` | `json` (default), `text` or `verbose_json`. `srt` / `vtt` are refused (no timestamps). |
| `temperature` | `0` only: decoding is greedy. |
| `stream` | `true` for SSE. |
| `timestamp_granularities[]` | Refused: no timestamps. |

Other fields are ignored. One transcription runs at a time per model; a second request
waits for the first. A client sending `Expect: 100-continue` (curl does for bodies past
1 KiB) gets the interim `100 Continue` at once.

### Response — 200

`json`: `{"text":"…","usage":{"type":"duration","seconds":12.480,"output_tokens":41}}`.
`text`: the transcript and a newline, `Content-Type: text/plain`.
`verbose_json`: adds `task` (`"transcribe"`), `language` (lowercase English name, `""`
when no speech was found) and `duration` (seconds); no segments.

`stream=true`: one SSE event per decoded piece,
`data: {"type":"transcript.text.delta","delta":"…"}`, then
`data: {"type":"transcript.text.done","text":"…","usage":{…}}`. An error before the first
piece is a plain HTTP error (below); after it, the stream ends with
`data: {"type":"error","error":{"code":"…"}}`.

Audio with no speech gives `"text":""`. Each request writes one `[usage]` line
(`id=tx-…`, `completion` = text tokens).

`GET /v1/models` and Moltra Local's `GET /local/models/loaded` add
`"capabilities":["transcription"]` to a speech model's row.

### Error responses

| Status | `code` | Condition |
|--------|--------|-----------|
| 400 | `invalid_multipart` | Not `multipart/form-data` with a boundary; truncated or malformed body |
| 400 | `missing_required_parameter` | No `file` part |
| 400 | `invalid_value` | Empty file; bad `response_format`, `stream` or `temperature` value; field too long |
| 400 | `unsupported_value` | `srt` / `vtt`; `temperature` other than 0; a language the model does not speak |
| 400 | `unsupported_parameter` | `timestamp_granularities` |
| 400 | `invalid_audio` | The file is not audio the model reads |
| 400 | `model_not_supported` | The model does not transcribe (or no transcription backend is installed) |
| 404 | `model_not_found` | Several models loaded (or gateway mode) and `model` matches none |
| 413 | `file_too_large` | Body or file over `PN_AUDIO_MAX_BYTES` |
| 503 | `no_models_loaded` | No model loaded |
| 503 | `server_shutting_down` | Server is draining |

Source: `openai_audio.c`, `transcription_request.c`, `multipart.c`.

---

## /v1/audio/transcriptions/sessions (live)

Live speech to text from the same speech model: the client pushes audio as it is captured and gets the transcript
so far back. Moltra's own route (OpenAI has no equivalent); `pn_asr_stream_*` in `moltra.h` underneath.

```sh
id=$(curl -s localhost:8080/v1/audio/transcriptions/sessions -d '{"sample_rate":48000}' | jq -r .id)
curl -s localhost:8080/v1/audio/transcriptions/sessions/$id/audio --data-binary @chunk.pcm   # repeat
curl -s -X POST localhost:8080/v1/audio/transcriptions/sessions/$id/finish
```

| Method | Path | Body → reply |
|---|---|---|
| `POST` | `/v1/audio/transcriptions/sessions` | JSON (below) → `201 {"id","object":"transcription.session","sample_rate","format","mode","interval_s","background"}` |
| `POST` | `…/sessions/{id}/audio` | raw mono PCM at `sample_rate` in `format` → `200 {"text","stable_bytes","updated","audio_s","decoded_s","decode_ms","silence_s","mode"}` |
| `POST` | `…/sessions/{id}/dictate` | `{"start_s":S}` → `200 {"mode":"dictate","audio_s"}` |
| `POST` | `…/sessions/{id}/finish` | — → `200 {"text","language","usage":{"type":"duration","seconds","output_tokens"}}`; the session closes |
| `DELETE` | `…/sessions/{id}` | — → `204` |

Open fields (all optional): `model` (routed like the file route), `language`, `prompt` (as above), `sample_rate`
(8000–192000, default 16000), `format` (`pcm16le` default, `f32le`), `mode` (`dictate` default, `wake`),
`interval_s` (new audio between re-decodes, 0.5–30, default 2), `window_s` (wake, 1–30, default 3),
`background` (`false` default; `true`: decode off the push, below).

- **dictate**: the reference streaming re-feed. Every `interval_s` of new audio the whole session audio is
  re-decoded, the previous output fed as a prefix (none for the first 2 chunks, then it minus its last 5 tokens).
  `text` is the transcript so far; its first `stable_bytes` are the prefix the next re-decode keeps verbatim.
  `updated` is false when the push only buffered. `finish` is an offline decode of all of it (the file route's
  quality), so its text can differ from the last live one.
- **wake**: each `interval_s` decodes only the last `window_s` seconds (no prefix) and older audio is dropped, so an
  armed microphone costs the same each update. `dictate` with `start_s` inside that window (the `audio_s` clock:
  seconds pushed since open) turns the session into a dictation from there.
- **background**: a push never decodes. It queues its audio and answers at once with the last decode's text;
  then, when no decode runs, its request keeps decoding after the answer: the queued audio goes to the stream and
  ONE re-decode catches up to the latest whole chunk (chunks it skipped still count for the prefix rule), again
  while audio comes. A model slower than real time skips updates instead of making the client wait; the live text
  can then differ from the reference loop's, `finish` cannot. `updated` is true when a decode ended since the last
  answer; `decoded_s` says how far `text` reaches (`audio_s - decoded_s` = audio not decoded yet). `dictate` and
  `finish` wait for the decode that runs and take every queued sample first. A failed decode, or audio past the
  longest pass, is answered on the next push (500 / 413). The open reply's `background` is `false` when the
  backend cannot (then every push decodes as below).
- `audio_s` counts every pushed second; `decoded_s` is where the last re-decode's audio ends (same clock);
  `decode_ms` is the push's re-decode time (0 when it buffered);
  `silence_s` is the trailing quiet (100 ms windows under 10 % of the loudest kept one), a hint for end of speech;
  the server never ends a session itself.
- One live session per model. A `dictate` open takes the seat from a `wake` session (one still waiting for its
  word): that session is dropped, its next request is 404, and its client opens again later. A wake open, or a
  dictate open while a dictation holds the seat, is 429. A session idle `PN_AUDIO_SESSION_IDLE_S` (default 60) is dropped; one whose model
  was unloaded or reloaded is gone. Dictation audio is capped at the model's longest pass (about 216 s at
  `--ctx-cap 4096`). Every decode runs under the model's lock, like a file transcription.

| Status | `code` | Condition |
|--------|--------|-----------|
| 400 | `invalid_json` / `invalid_value` | Open body not a JSON object; a bad `format`, `mode`, `language`, rate, interval or window; `dictate` without `start_s` or outside the kept window |
| 400 | `invalid_audio` | A push that is not whole samples |
| 400 | `model_not_supported` | The model does not transcribe (or the backend has no live sessions) |
| 404 | `session_not_found` | No live session with that id (finished, deleted, idle, its model is gone, or a dictation took a wake session's seat) |
| 409 | `session_busy` | Another request is running on the session |
| 413 | `audio_too_long` | The dictation would pass the model's longest pass (the session is kept: finish it) |
| 429 | `session_limit` | The model already has a live session (a dictation, or any session for a wake open) |
| 500 | `server_error` | A decode failed |

Source: `openai_audio_stream.c`, `asr_backend.c`, `qwen3_asr_stream.c`.

---

## POST /v1/audio/generations

A song (style prompt, optional lyrics, length) from a music model (`capabilities: ["music"]` in
`GET /v1/models`). OpenAI has no music route: the shape follows `/v1/images/generations` (JSON in,
`data[]` out) and `/v1/audio/speech` (raw audio out).

```sh
curl -s localhost:8080/v1/audio/generations -H 'Content-Type: application/json' \
    -d '{"prompt":"warm lo-fi hip hop, rhodes, vinyl crackle","lyrics":"[Instrumental]","duration":60,"seed":42}'
```

### Request body

| Field | Type | Default | Notes |
|---|---|---|---|
| `prompt` | string | required | The style / caption. At most 8192 bytes. |
| `model` | string | the loaded music model | Routed like chat: with one model loaded any name reaches it (outside gateway mode). |
| `lyrics` | string | `""` | `""` = instrumental. Structure tags (`[Verse 1]`, `[Chorus]`) are plain text. At most 2048 tokens (413 above). |
| `duration` | number, seconds | the model picks (with a plan) | 10-600. |
| `bpm` | integer | auto | 30-300. |
| `key` | string | auto | `<A-G>[#\|b\|♯\|♭] major\|minor`, e.g. `"F# minor"`. |
| `time_signature` | integer | auto | 2, 3, 4 or 6. |
| `language` | string | auto | The lyrics' language code: `ar az bg bn ca cs da de el en es fa fi fr he hi hr ht hu id is it ja ko la lt ms ne nl no pa pl pt ro ru sa sk sr sv sw ta te th tl tr uk ur vi yue zh`, or `unknown`. |
| `seed` | integer | random | 0 to 2^53 - 1. Same seed + same request = the same song on every target. Song i of `n` uses seed + i. |
| `n` | integer | 1 | 1-4 songs, made one after another. |
| `plan` | bool | true | false skips the planner (metadata + audio codes): faster, the diffusion model works from prompt and lyrics alone. |
| `steps` | integer | the model's | 1-20 diffusion steps. |
| `shift` | integer | the model's | 1, 2 or 3 (timestep schedule). |
| `response_format` | `flac` / `wav` / `mp3` | `flac` | FLAC 16-bit, WAV PCM16, MP3 CBR; 48 kHz stereo. 400 `unsupported_format` when this build has no encoder for it. |
| `output` | `json` / `binary` | `json` | `binary`: the raw file (`Content-Type: audio/flac`, `audio/wav`, `audio/mpeg`); `n` = 1, no `stream`. |
| `stream` | bool | false | SSE progress, below. |

Unknown fields are ignored.

### Response — 200 (json)

```json
{
  "created": 1798090000,
  "data": [
    {"b64_json": "ZkxhQwAA...", "seed": 42, "duration": 60.000, "format": "flac",
     "plan": {"bpm": 84, "time_signature": 4, "key": "A minor", "language": "en"}}
  ],
  "usage": {"audio_seconds": 60.000, "lm_tokens": 352}
}
```

`plan` holds what the song was made with (given or planned); a field the model did not report is
left out. Each request writes one `[usage]` line (`id=mu-…`, `completion` = planner tokens,
`choices` = songs).

### Streaming response — 200 (SSE)

```
event: progress
data: {"step":1,"of":1,"stage":"plan","index":0}

event: progress
data: {"step":3,"of":8,"stage":"diffuse","index":0}

event: done
data: {"created":...,"data":[...],"usage":{...}}
```

`stage` is `plan`, `encode`, `diffuse` or `decode`; `index` is the song (0 .. n-1). A failure after the
stream opened is `event: error` with `data: {"error":{"message","type","code"}}`; a request refused
before any progress gets a plain HTTP error. Closing the connection (any output) cancels at the
next progress report.

One request runs at a time per model; a second waits.

### Error responses

| Status | `code` | Condition |
|--------|--------|-----------|
| 400 | `invalid_json` | Body is not a JSON object |
| 400 | `missing_required_parameter` | No `prompt` |
| 400 | `invalid_value` / `invalid_type` | A field out of range or of the wrong type (`param` names it); `binary` with `n` > 1 or `stream` |
| 400 | `unsupported_format` | This build cannot encode `response_format` |
| 400 | `model_not_supported` | The model does not make music |
| 404 | `model_not_found` | Several models loaded (or gateway mode) and `model` matches none |
| 413 | `lyrics_too_long` | Lyrics over 2048 tokens (the message gives the count) |
| 500 | `server_error` | The generation failed |
| 503 | `no_models_loaded` | No model loaded |
| 503 | `server_shutting_down` | Server is draining |

Source: `openai_music.c`, `music_request.c`.

---

## POST /v1/audio/speech

Narration from a speech model (`capabilities: ["speech"]` in `GET /v1/models`; Kokoro-82M). OpenAI's
shape plus extensions an OpenAI client ignores. Long text is split into sentence chunks; each chunk
is rendered with seed `splitmix64(seed + k)`, so the same request makes the same audio.

```sh
curl -s localhost:8080/v1/audio/speech -H 'Content-Type: application/json' \
    -d '{"input":"Chapter one. It was a bright cold day.","voice":"af_heart","seed":7}' -o out.mp3
```

### Request body

| Field | Type | Default | Notes |
|---|---|---|---|
| `input` | string | required | At most 100,000 characters (413 above). Paragraphs at blank lines. |
| `model` | string | the loaded speech model | Routed like chat. |
| `voice` | string | the model's default | A preset id (`GET /v1/audio/voices`); `"af_bella,af_jessica"` = the mean of the two. |
| `response_format` | `mp3` / `wav` / `flac` / `pcm` | `mp3` | 24 kHz mono. `pcm` = raw s16le. `opus` / `aac`: 400 `unsupported_format`. |
| `speed` | number | 1.0 | 0.5-2.0 (Kokoro: the duration scale). |
| `stream_format` | `audio` / `sse` | none | `audio`: the file as a chunked body, sent as each chunk finishes. `sse`: events, below. |
| `stream` | bool | false | `true` = `stream_format: "sse"`. |
| `seed` | integer | random | 0 to 2^53 - 1; reported back either way. |
| `pause_sentence_ms`, `pause_paragraph_ms` | integer | 300 / 700 | Silence between chunks; -1 = none; at most 10000. |
| `normalize` | bool | the model's (on) | Numbers, dates, units read as words. |
| `lang` | `en-us` / `en-gb` | `en-us` | Lexicon and accent. |
| `voice_data` | string (base64) | none | A voice file, for a model that clones voices; 400 on a preset-voice model. |
| `exaggeration`, `cfg_weight`, `temperature` | number | the model's | For a cloning model; ignored by Kokoro. |

Unknown fields are ignored.

### Response — 200

The encoded file, `Content-Type` `audio/mpeg`, `audio/wav`, `audio/flac` or `audio/pcm`, with
`X-Audio-Duration` (seconds), `X-Synth-Seconds` (compute time) and `X-Seed`. With `stream_format:
"audio"` the same bytes arrive with `Transfer-Encoding: chunked` (a FLAC stream leaves the STREAMINFO
MD5 unset; a WAV stream's header carries the maximum length).

### Streaming response — 200 (SSE)

```
event: progress
data: {"step":1,"of":3,"stage":"synth"}

event: speech.audio.delta
data: {"type":"speech.audio.delta","audio":"<base64 of the next piece of the encoded stream>"}

event: done
data: {"type":"speech.audio.done","format":"mp3","sample_rate":24000,"duration_s":9.120,"chunks":3,
       "seed":7,"usage":{"input_characters":180,"audio_seconds":9.120,"chunks":3,"oov_words":0,"synth_seconds":2.400}}
```

The deltas in order are the whole file. A failure after the stream opened is `event: error` with
`data: {"error":{"message","type","code"}}`; a request refused before the first chunk gets a plain
HTTP error. Closing the connection stops the work at the next chunk (every output mode). One
request runs at a time per model; a second waits. Each request writes one `[usage]` line
(`id=sp-…`, `prompt` = input characters, `completion` = chunks).

### Error responses

| Status | `code` | Condition |
|--------|--------|-----------|
| 400 | `invalid_json` | Body is not a JSON object |
| 400 | `missing_required_parameter` | No `input` |
| 400 | `invalid_value` / `invalid_type` | A field out of range or of the wrong type (`param` names it); an unknown voice; `voice_data` on a preset-voice model; `stream: true` with `stream_format: "audio"` |
| 400 | `unsupported_format` | `opus` or `aac` |
| 400 | `model_not_supported` | The model does not speak |
| 404 | `model_not_found` | Several models loaded (or gateway mode) and `model` matches none |
| 413 | `input_too_long` / `voice_data_too_large` | Over 100,000 characters / a voice file over 1 MiB |
| 500 | `server_error` | The synthesis failed |
| 503 | `no_models_loaded` / `server_shutting_down` | No model loaded / server is draining |

## GET /v1/audio/voices

`?model=NAME` (optional, routed like chat) → the speech model's preset voices:

```json
{"object":"list","model":"kokoro","data":[{"id":"af_heart","name":"Heart","language":"en-us","gender":"female"}]}
```

`language` and `gender` come from the Kokoro id's two-letter prefix (`a` en-us, `b` en-gb, `e` es, `f`
fr, `h` hi, `i` it, `j` ja, `p` pt-br, `z` zh; then `f` / `m`); `unknown` for any other id. 400
`model_not_supported` for a model that does not speak.

## POST /v1/audio/voices/encode

A cloned voice from a reference clip, for a model that clones voices (`capabilities` lists
`"voice_clone"`). `multipart/form-data`, 25 MB at most in all:

| Field | Kind | Notes |
|-------|------|-------|
| `model` | text | Optional; routed like chat |
| `reference` | file (WAV) | The voice to clone |
| `consent_audio` | file (WAV) | The same speaker reading `consent_text` |
| `reference_text` | text | What `reference` says (4,096 bytes at most); optional: without it the voice is x-vector only |
| `speaker_name` | text | Who is speaking (256 bytes at most) |
| `consent_text` | text | The words read in `consent_audio` (4,096 bytes at most) |

200: the voice file (`application/octet-stream`; pass it back as `voice_data` to
`/v1/audio/speech`) with `X-Voice-Similarity` (the consent clip's speaker against the reference's).
The server keeps nothing.

| Status | `code` | Condition |
|--------|--------|-----------|
| 400 | `invalid_multipart` | Not `multipart/form-data`, or a malformed form |
| 400 | `missing_required_parameter` / `invalid_value` | A field missing / over its size (`param` names it) |
| 400 | `model_not_supported` | The model does not speak, or has preset voices only |
| 400 | `voice_check_failed` | A consent check said no; the message gives the reason |
| 413 | `file_too_large` | The upload is over 25 MB |
| 500 | `server_error` | The encode failed |
| 503 | `no_models_loaded` / `server_shutting_down` | No model loaded / server is draining |

Source: `openai_speech.c`, `openai_voice_encode.c`, `speech_request.c`, `speech_engine.c`.

---

## POST /v1/frames/interpolations

The in-betweens of two keyframes from an interpolation model (`capabilities: ["interpolation"]` in
`GET /v1/models`; RIFE 4.25). OpenAI has no such route: the shape follows `/v1/images/edits`
(multipart in, `data[]` of base64 PNGs out).

```sh
curl -s localhost:8080/v1/frames/interpolations -F image0=@a.png -F image1=@b.png -F times=0.25,0.5,0.75
curl -sN localhost:8080/v1/frames/interpolations -F image0=@a.png -F image1=@b.png -F n=7 -F stream=true
```

### Request fields (multipart/form-data)

| Field | Type | Default | Notes |
|---|---|---|---|
| `image0`, `image1` | PNG files | required | One size; 8-bit gray or RGB (alpha ignored), not interlaced. Sides 1 to the model's limit (4096). |
| `times` | comma list | — | 1-15 values, each strictly between 0 and 1. Send `times` or `n`, not both. |
| `n` | integer | — | 1-15 evenly spaced in-betweens, t = i / (n + 1). |
| `model` | string | the loaded interpolation model | Routed like chat: with one model loaded any name reaches it (outside gateway mode). |
| `scale` | number | 1.0 | 1.0, or 0.5 for big motion. |
| `response_format` | `b64_json` | `b64_json` | The only format. |
| `stream` | bool | false | `true` / `false` (or 1 / 0). SSE progress, below. |

Unknown fields are ignored.

### Response — 200 (json)

```json
{
  "created": 1798090000,
  "data": [{"t": 0.25, "b64_json": "iVBORw0K..."}, {"t": 0.5, "b64_json": "..."}],
  "timings": {"head_s": 0.012000, "flow_s": 0.210000, "png_s": 0.004000},
  "usage": {"frames": 2}
}
```

`data` is in request order. `timings`: `flow_s` the model's work, `png_s` the PNG encoding, `head_s` the
keyframes' features when the model reports them apart (else left out, and counted in `flow_s`). Each
request writes one `[usage]` line (`id=fr-…`, `choices` = frames).

### Streaming response — 200 (SSE)

```
event: progress
data: {"step":1,"of":3,"stage":"interpolate"}

event: done
data: {"created":...,"data":[...],"timings":{...},"usage":{...}}
```

One `progress` per frame. A failure after the stream opened is `event: error` with
`data: {"error":{"message","type","code"}}`; a request refused before the first frame gets a plain HTTP
error. Closing the connection (any output) cancels at the next frame.

One request runs at a time per model; up to `PN_FRAMES_QUEUE_MAX` (default 8) more wait, and the next
is refused with 429 and `Retry-After: 1`. The keyframes are checked before the queue.

### Error responses

| Status | `code` | Condition |
|--------|--------|-----------|
| 400 | `invalid_multipart` | Not multipart/form-data, or a malformed body |
| 400 | `missing_field` | No `image0` / `image1`, or neither `times` nor `n` (`param` names it) |
| 400 | `invalid_value` | `times`, `n`, `scale` or `stream` out of range, or both `times` and `n`; the model refuses the request |
| 400 | `unsupported_format` | `response_format` other than `b64_json` |
| 400 | `invalid_image` | A keyframe is not a PNG this route reads |
| 400 | `image_too_large` | A side over the model's limit |
| 400 | `size_mismatch` | The keyframes differ in size |
| 400 | `model_not_supported` | The model does not interpolate frames |
| 404 | `model_not_found` | Several models loaded (or gateway mode) and `model` matches none |
| 429 | `queue_full` | The model's queue is full |
| 500 | `server_error` | The interpolation failed |
| 503 | `no_models_loaded` | No model loaded |
| 503 | `server_shutting_down` | Server is draining |

Source: `openai_frames.c`, `frames_request.c`.

---

## POST /admin/models/load

Operator-only. Load a model at runtime. Serialized against other
uploads via `reg->upload_lock` (one GPU upload in flight at a time).

### Request body

```json
{
  "path":             "/models/my-model.gguf",
  "name":             "my-model",
  "dies":             [0, 1],
  "quantize":         false,
  "ctx_cap":          32768,
  "max_sessions":     4,
  "max_concurrent":   2,
  "reasoning_budget": 1024
}
```

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `path` | string | yes | GGUF file path |
| `name` | string | no | Served id (defaults to file basename) |
| `dies` | int array | no | Device ordinals (same `CUDA_VISIBLE_DEVICES`-relative semantics as `--dies`). Max `PN_MODEL_MAX_DIES=8`. |
| `quantize` | bool | no | INT8-quantize at load time |
| `ctx_cap` | int | no | Per-session context cap in tokens; a prompt past it is refused with `context_over_budget`. `0`/absent = engine default. Mirrors `--ctx-cap`. |
| `max_sessions` | int | no | **Residency** — how many named sessions may hold KV at once. Over the cap a new session id gets `429 model_at_session_capacity`. `0`/absent = engine default. Mirrors `--max-sessions`. |
| `max_concurrent` | int | no | **Concurrency** — how many requests may decode simultaneously (batch-scheduler slots). Surplus queues, then `429`/`503`. Distinct from `max_sessions`. `0`/absent = the resolved `max_sessions`. Mirrors `--max-concurrent`. |
| `reasoning_budget` | int | no | Force `</think>` after N tokens of unclosed reasoning. `0`/absent = unbounded. Mirrors `--reasoning-budget`. |
| `reasoning_reserve` | int | no | Tokens of `max_tokens` kept for the answer after a forced close. `0`/absent = 3072. Mirrors `--reasoning-reserve`. |

Every per-model option available on the `serve` command line is settable here, so a model
added at runtime ends up configured identically to one launched with the process.

### Response — 200

```json
{
  "id": "my-model",
  "object": "model",
  "path": "/models/my-model.gguf",
  "dies": [0, 1],
  "vram_bytes": 12345678,
  "max_sessions": 4,
  "max_concurrent": 4,
  "context_window": 32000,
  "context_window_configured": 32000,
  "graphs": {
    "live": 30, "total": 40, "failed": 0, "gave_up": 0,
    "ineligible": 10, "pending": 0,
    "captures": 30, "capture_failures": 0,
    "batched_attn": {"live": 10, "total": 10, "failed": 0, "ineligible": 0, "pending": 0},
    "batched_ssm":  {"live": 20, "total": 30, "failed": 0, "ineligible": 10, "pending": 0}
  },
  "attention": {
    "ondie": 10, "host": 0, "total": 10,
    "gave_up": 0, "impossible": 0,
    "host_engagements": 0, "ring_alloc_failures": 0
  }
}
```

The operator surface carries **both** context numbers, because an operator's
question is not the client's: `context_window` is what sessions actually get right
now, `context_window_configured` is what `--ctx-cap` asked for. They are equal
unless the memory ladder is clamping this instant — and seeing them differ is
exactly the signal that memory pressure is costing context. (`/v1/models`
advertises only the effective one; a client has no use for a window it cannot
have.) Both are omitted when unknown.

Falls back to `{"status":"loaded"}` if the row cannot be found in the snapshot (race).

### Error responses

| Status | `type` | Condition |
|--------|--------|-----------|
| 400 | `invalid_request_error` | Missing `path`, malformed JSON, too many dies |
| 400 | `load_failed` | `dies` named on a serve with no accelerator backend compiled in, or with no dies visible. Not retryable — the fix is a different binary (`moltra --backend`) or an omitted `dies`. |
| 409 | `load_failed` | Model already loaded / already unloading |
| 507 | `load_failed` | Admission refused (VRAM or host), die binding conflict, registry full |
| 404 | `load_failed` | File not found |
| 500 | `load_failed` | Other load failure |

Source: `model_admin.c:ma_handle_load`.

---

## POST /admin/models/unload

Operator-only. Unload a model by served name. Drains any in-flight generation
before freeing.

### Request body

```json
{"name": "my-model"}
```

| Field | Type | Required | Notes |
|-------|------|----------|-------|
| `name` | string | yes | Served model id to unload |

### Response — 200

```json
{"unloaded": "my-model"}
```

### Error responses

| Status | `type` | Condition |
|--------|--------|-----------|
| 400 | `invalid_request_error` | Missing `name`, malformed JSON |
| 404 | `unload_failed` | Name not loaded |
| 409 | `unload_failed` | Already unloading |
| 500 | `unload_failed` | Other failure |

Source: `model_admin.c:ma_handle_unload`.

---

## GET /admin/models

Operator-only. Every **live instance**, one row each. Unlike `/v1/models` these
are **not** deduplicated by name: two instances of one model on different dies
are two rows, because to an operator they are two different things.

The row is the same one `POST /admin/models/load` returns — this route exists so
its operator-only fields can be read at any time rather than only as a side
effect of loading a model.

### Response — 200

```json
{
  "object": "list",
  "data": [
    {
      "id": "my-model",
      "object": "model",
      "replica": 1,
      "path": "/models/my-model.gguf",
      "dies": [2, 3],
      "vram_bytes": 12345678,
      "max_sessions": 4,
      "sessions_used": 1,
      "max_concurrent": 4,
      "max_concurrent_configured": 4,
      "context_window": 32000,
      "context_window_configured": 32000,
      "graphs": { "live": 30, "total": 40, "failed": 0, "gave_up": 0,
                  "ineligible": 10, "pending": 0,
                  "captures": 30, "capture_failures": 0,
                  "batched_attn": {"live": 10, "total": 10, "failed": 0,
                                   "ineligible": 0, "pending": 0},
                  "batched_ssm": {"live": 20, "total": 30, "failed": 0,
                                  "ineligible": 10, "pending": 0} },
      "attention": { "ondie": 8, "host": 2, "total": 10,
                     "gave_up": 2, "impossible": 0,
                     "host_engagements": 2, "ring_alloc_failures": 10,
                     "reasons": {"ring_alloc_failed": 2} }
    }
  ]
}
```

`sessions_used` is how many sessions are bound to this replica now (see
[Replicas](#replicas)): a session binds on its first request, prewarm, restore or
watch, and counts while idle until it is released (`POST /session/release`, its
watch closing or expiring) or the replica unloads. A watch opened on a tab's
base id before its turns carries the `<base>-<mode>` ids too: one count. A session whose KV was dropped without a release
(the idle reaper, a batched warm slot reused) still counts.

The operator row carries **both** concurrency numbers: `max_concurrent` is what
the model serves right now (`bs_get_load` capacity, the same value `/v1/models`
advertises) and `max_concurrent_configured` is what `--max-concurrent` asked for.
They differ when there is no batch scheduler at all (no CUDA compiled in,
`QWEN35_BATCH_SLOTS` off, `bs_create` failed) or when the memory-pressure ladder
clamped the slot count — the same split, for the same reason, as
`context_window` vs `context_window_configured`.

The operator `graphs` object extends the `/v1/models` one with `gave_up`, the
lifetime `captures` / `capture_failures` counters, and a per-class split:
`batched_attn` and `batched_ssm` (the multi-user decode path), `single_ssm` (the
one-user per-layer path) and `segment` (the per-die full-step graph). A class
the model has never exercised is omitted rather than reported as an empty
deficit. Field meanings: see `graphs` under `GET /v1/models`.

The operator `attention` object adds `gave_up` / `impossible`, the lifetime
`host_engagements` / `ring_alloc_failures` counters, and `reasons` — a
histogram, present only when `host > 0`, naming why each layer is off-die
(`ring_alloc_failed`, `dec_scratch_alloc_failed`, `kv_geometry_or_ring_wrap`,
`no_slot_decode_kernel`, `no_flash_kernels`, `no_batch_scratch`,
`flash_slots_off`). Field meanings: see `attention` under `GET /v1/models`.

No error cases (returns an empty `data` array when nothing is loaded).

Source: `model_admin.c:ma_handle_models`.

---

## GET /admin/dies

Operator-only. Snapshot of all probed accelerator dies, their VRAM budget/used,
and which model occupies them.

### Response — 200

```json
{
  "object": "list",
  "n_dies": 8,
  "data": [
    {
      "die": 0,
      "card": 0,
      "model": "my-model",
      "n_models": 1,
      "vram_budget": 12884901888,
      "vram_used": 11674869760
    }
  ]
}
```

| Field | Type | Notes |
|-------|------|-------|
| `die` | int | Die manager ordinal (0-indexed across all probed dies) |
| `card` | int | Physical card index (`pn_dm_card_of(die)`) |
| `model` | string | Name of the model occupying this die, or empty string |
| `n_models` | int | Number of models on this die (typically 0 or 1) |
| `vram_budget` | int (bytes) | Die's total VRAM minus `PN_DIE_RESERVE_BYTES` |
| `vram_used` | int (bytes) | Bytes allocated by the model manager |

Source: `model_admin.c:ma_handle_dies`.

---

## Session routes

A session is a live prefix-cache / decode slot keyed by `session_id`. In each
route below the session id comes from the body's `session_id`, else the
`X-Session-Id` header (export reads the body only). `name` selects the model;
absent → the default model. Unknown model → `404 model_not_found`.

One session id may carry several conversations (opencode sends its title
request and its real turns under one id). Each keeps its own cache: a turn
resumes from the conversation its prompt continues. `max_sessions` counts ids,
not conversations. On the single-user path (no batch scheduler) export takes the
id's most recently used conversation, and restore replaces the conversation the
restored `tokens` continue (else adds one); release frees all of them.

### POST /admin/session/export

Operator. Serialize a live session's state so it can be restored later.

Request: `{"name": "my-model", "session_id": "abc123"}` (`session_id` required).

Response — 200:

```json
{"session_id":"abc123","weights_version":123,"n_tok":4096,
 "blob_bytes":31457280,"blob_b64":"<base64>","tokens":[...]}
```

`tokens` is the committed history the blob covers; it must be sent back on
restore.

| Status | `type` | Condition |
|--------|--------|-----------|
| 400 | `invalid_request_error` | Empty/malformed body, missing `session_id` |
| 400 | `session_export_unsupported` | The model's architecture has no session snapshot format |
| 400 | `session_caching_disabled` | The model has no session cache |
| 404 | `session_not_found` | No live session with that id |
| 429 | `session_busy` | A turn is in flight on that session; retry after it completes |
| 500 | `server_error` | Serialize / out-of-memory failure |

Source: `model_admin.c:ma_handle_session_export`.

### POST /session/restore

Install an exported session into a live slot.

Request:

```json
{"name":"my-model","session_id":"abc123","blob":"<blob_b64 from export>","tokens":[...]}
```

`session_id`, `blob` (base64) and `tokens` are required. The blob must come from
the same model architecture and the same weights.

Response — 200: `{"restored":true,"session_id":"abc123","n_tok":4096}`

| Status | `type` | Condition |
|--------|--------|-----------|
| 400 | `invalid_request_error` | Empty/malformed body, missing `session_id`/`blob`/`tokens` |
| 400 | `session_caching_disabled` | The model has no session cache |
| 400 | `bad_session_blob` | Not base64, corrupt, wrong architecture, or does not fit this model |
| 409 | `weights_version_mismatch` | Blob captured under different weights — replay the conversation instead |
| 429 | `model_at_session_capacity` | No free session slot |
| 500 | `server_error` | Restore failed |

Source: `openai_chat.c:oai_handle_session_restore`.

### POST /session/release

Free a session's slot now instead of waiting for the idle timeout (12 h default,
`PN_SESSION_IDLE_TTL_MS`).

Request: `{"name": "my-model", "session_id": "abc123"}`

Response — 200: `{"released":true,"session_id":"abc123"}`. Idempotent: an unknown
or already-freed session also returns 200.

Errors: `400 invalid_request_error` (empty/malformed body, no session id),
`404 model_not_found`.

Source: `openai_chat.c:oai_handle_session_release`.

### GET /session/estimate

`GET /session/estimate?tokens=N[&name=M][&blob_bytes=B][&upload_bps=R]`

Arithmetic estimate of restoring a session from a blob vs re-prefilling it.
`tokens` (> 0) is required. Without `blob_bytes`, the blob is estimated at
16 KiB per token; without `upload_bps` (bytes/s), 12.5 MB/s is assumed.

Response — 200:

```json
{"model":"my-model","tokens":4096,"prefill_tok_per_s":17.00,
 "cold_reprefill_s":240.94,"warm_restore_s":5.391,"blob_bytes_est":67108864}
```

`prefill_tok_per_s` is the serve's measured prefill rate (a fixed fallback
before one is measured). An unknown `name` is not an error; `model` is then `""`.

Errors: `400 invalid_request_error` when `tokens` is missing or not positive.

Source: `openai_chat.c:oai_handle_session_estimate`.

### GET /session/watch

`GET /session/watch?session_id=S[&name=M][&replica=N]` (or `X-Session-Id`,
`X-Moltra-Replica`).

Liveness hold. On success the server answers `200` with
`Content-Type: text/event-stream`, a `: watch established` comment, and keeps the
connection open. While it is held the session is never reaped for idleness;
when it closes, the session is released after a grace period (45 s default,
`PN_SESSION_WATCH_GRACE_MS`) unless a new watch for it arrives first.

| Status | `type` | Condition |
|--------|--------|-----------|
| 400 | `invalid_request_error` | No session id |
| 400 | `session_caching_disabled` | The model has no session cache |
| 404 | `model_not_found` | Unknown model |
| 503 | `watch_unavailable` | Watch manager not running, or its table is full |

Source: `serve_command.c:handle_session_watch`, `session_watch.c`.

---

## Error body format

All error responses use:

```json
{"error":{"message":"<text>","type":"<code>","code":null}}
```

The `code` field is always `null`.

---

## Concurrency and connection model

- One detached pthread per accepted TCP connection. `accept()` never blocks
  behind a generation.
- On `pthread_create` failure the connection is handled inline (no request
  is dropped).
- SIGPIPE is ignored so a client disconnect mid-stream cannot kill the server.
- Generation serialization:
  - **Legacy path** (`sched == NULL`): `gen_lock` trylock per model. Second
    concurrent request to the same model → immediate 429.
  - **Batched path** (`QWEN35_BATCH_SLOTS=1`): the C3 scheduler owns
    concurrency. Up to 8 concurrent users; overflow waits in a per-model FIFO
    queue (default depth 32, `BS_QUEUE_DEPTH`). 30-second queue wait timeout.
