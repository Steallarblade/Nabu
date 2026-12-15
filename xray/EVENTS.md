# X-Ray Event Stream Schema (`GET /xray/events`)

## Transport & Security

- **Endpoint:** `GET /xray/events`
- **Content-Type:** `text/event-stream; charset=utf-8` (Server-Sent Events)
- **Access:** Loopback only (`127.0.0.1`, `::1`, `127.*`, `::ffff:127.*`). Non-loopback requests return `403`.
- **Auth:** `Authorization: Bearer <key>` required. Fails closed (`401`) if no API key is configured on the server or if the key is wrong. No `X-Api-Key` fallback and no CORS headers (`OPTIONS` is not handled for this route).
- **Activation:** Requires `XRAY_EVENTS=1` in the server environment (otherwise returns `503`). Optional `XRAY_CAPTURE=off|light|full` (default `off`). In `full` mode, optional flags `XRAY_LENS=1` (GPU Logit Lens on up to 6 sampled layers), `XRAY_MATMUL=1` (zero-copy `MUL_MAT` weight names), and `XRAY_ATTN_RESIDUAL=1` (`attn_residual-N` capture) control overhead.
- **Weight heatmap endpoint:** `GET /xray/weight-heatmap?name=<tensor>&size=64` (loopback-only, Bearer auth required, no CORS). Returns `{ name, dtype, dims, rows, cols, min, max, approximate: true, values }`.
- **Concurrency:** Single active subscriber. A second concurrent client receives `409 Conflict`.
- **Delivery:** Wakes immediately when an event is queued; sends an SSE comment `: keepalive` only when nothing has been sent for ~1 second.

## Ordering, Buffering, and Privacy Guarantees

- **`ts_ms`:** Monotonic milliseconds (`std::chrono::steady_clock`), **not** wall-clock Unix time. Use differences between `ts_ms` values to measure durations.
- **`seq`:** Monotonically increasing `uint64` across runs for the lifetime of the server process (starting at `1`).
- **No replay when disconnected:** Events generated while no client is connected are discarded immediately and are not replayed when a client later connects.
- **Bounded memory & non-blocking:** Events are buffered in a fixed-size ring buffer (`16,384` records). Producers never block inference; if the buffer fills while a subscriber is connected, new events are dropped and `dropped.count` increases.
- **No prompt or generated text:** Prompt text and token strings are never emitted. `token_id` is omitted by default and only included when `XRAY_EVENTS_TOKEN_IDS=1` (note: token IDs are reversible to text).
- **Forward compatibility:** Consumers must ignore unknown event types and unknown fields, and display missing optional fields as unavailable.

## Common Fields

All inference events (`run_start`, `phase`, `prefill_progress`, `layer`, `vec_sample`, `matmul`, `token`, `stop`) include:

| Field | Type | Unit / Meaning |
|---|---|---|
| `type` | string | Event type identifier |
| `seq` | uint64 | Monotonic event sequence number across runs |
| `ts_ms` | uint64 | Monotonic timestamp in milliseconds (`steady_clock`) |
| `run_id` | int32 | Server task ID for this request |
| `slot` | int32 | Server slot index handling this request |

Stream-level control events (`capabilities`, `dropped`) carry only `type` and their own fields.

## Event Types

### `capabilities` (stream-level, sent once on connect)

| Field | Type | Meaning |
|---|---|---|
| `type` | `"capabilities"` | Stream capability handshake |
| `token_ids_enabled` | bool | Whether `token.token_id` will be included (`XRAY_EVENTS_TOKEN_IDS=1`) |
| `capture` | `"off"` \| `"light"` \| `"full"` | Active `XRAY_CAPTURE` mode |

### `run_start`

Emitted when a text completion/infill task is assigned to a slot.

| Field | Type | Unit / Meaning |
|---|---|---|
| `prompt_tokens` | int32 | Total tokenized prompt length (tokens) |
| `capture` | `"off"` \| `"light"` \| `"full"` | Active `XRAY_CAPTURE` mode |
| `probed` | bool | Whether the compute graph has been probed for node patterns and shapes |
| `n_layers` | int32 *(when `probed=true`)* | Layer count read dynamically from `l_out-N` node names |
| `hidden_size` | int32 *(when `probed=true`)* | Hidden dimension read dynamically from `l_out-N` tensor shape (`ne[0]`) |
| `capabilities` | array | List of `{name, available, reason?}` for `l_out`, `attn_residual`, `ffn_out`, `matmul`, `moe_route`, `result_norm`, `result_output` |

### `phase`

Emitted when a slot enters prefill or transitions to decode.

| Field | Type | Unit / Meaning |
|---|---|---|
| `phase` | `"prefill"` \| `"decode"` | Current execution phase |
| `cached_tokens` | int32 *(decode only)* | Prompt tokens reused from KV cache (tokens) |
| `prompt_tokens_processed` | int32 *(decode only)* | Prompt tokens actually evaluated in this run (tokens) |

### `prefill_progress`

Emitted periodically during multi-batch prompt evaluation (throttled to at most ~4 events per second per slot, i.e., >= 250 ms apart).

| Field | Type | Unit / Meaning |
|---|---|---|
| `processed` | int32 | Prompt tokens completed so far, including cached prefix (tokens) |
| `total` | int32 | Total prompt tokens for this run (tokens) |

### `layer` (`XRAY_CAPTURE=light` or `full`, single-token decode only)

Emitted per captured layer node during single-token decode graphs (`l_out-N` in `light` and `full`; `attn_residual-N` added in `full`).

| Field | Type | Unit / Meaning |
|---|---|---|
| `token_idx` | int32 | 1-based generated token index being decoded |
| `layer` | int32 | 0-based layer index parsed from node name |
| `node` | `"l_out"` \| `"attn_residual"` | Captured residual stream tap point |
| `norm` | float | L2 norm of the hidden-state vector |
| `mean` | float | Arithmetic mean of vector elements |
| `std` | float | Standard deviation of vector elements |
| `max_abs` | float | Maximum absolute value in the vector |
| `ms` | float | Elapsed milliseconds since previous layer capture (or decode step start) |

### `vec_sample` (`XRAY_CAPTURE=full` only, single-token decode only)

Emitted alongside each `layer` event in `full` mode using one fixed seeded Gaussian random projection (`64 × hidden_size`, scaled by `1/sqrt(hidden_size)`) per `run_id`.

| Field | Type | Unit / Meaning |
|---|---|---|
| `token_idx` | int32 | 1-based generated token index being decoded |
| `layer` | int32 | 0-based layer index |
| `node` | `"l_out"` \| `"attn_residual"` | Captured residual stream tap point |
| `values` | float[64] | 64-element projected vector sample |

### `matmul` (`XRAY_CAPTURE=full` only, single-token decode only)

Emitted by node/weight metadata only during the `ask` phase (zero tensor data copy) for `GGML_OP_MUL_MAT` and `GGML_OP_MUL_MAT_ID` nodes with named weight inputs (`src[0]`).

| Field | Type | Unit / Meaning |
|---|---|---|
| `token_idx` | int32 | 1-based generated token index being decoded |
| `layer` | int32 | 0-based layer index parsed from `blk.<N>.*`, or `-1` for non-block weights (e.g., `output.weight`) |
| `tensor` | string | Weight tensor name from `src[0]` (e.g., `blk.0.ffn_down.weight`) |
| `node` | string | Compute graph node name (e.g., `ffn_out-0`) |

### `token`

Emitted for each generated token sampled during decode.

| Field | Type | Unit / Meaning |
|---|---|---|
| `token_idx` | int32 | 1-based generated token count for this run |
| `token_id` | int32 *(opt-in)* | Vocabulary token ID (only when `XRAY_EVENTS_TOKEN_IDS=1`) |

### `stop`

Emitted when a run finishes or is cancelled/aborted.

| Field | Type | Unit / Meaning |
|---|---|---|
| `generated_tokens` | int32 | Total generated tokens produced in this run (tokens) |
| `reason` | string | `"eos"`, `"stop_string"`, `"limit"`, `"complete"`, or `"cancelled_or_error"` |

### `dropped` (stream-level)

Emitted whenever the cumulative drop counter increases while a subscriber is connected.

| Field | Type | Unit / Meaning |
|---|---|---|
| `count` | uint64 | Cumulative number of dropped events since server start |
