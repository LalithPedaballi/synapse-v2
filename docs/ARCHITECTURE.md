# Architecture and protocol

The frontend opens one same-origin WebSocket. Vite forwards it to the loopback FastAPI backend. Each socket owns a session, selected checkpoint, and one active generation. A process-wide lock serializes access to model hooks and device state. Two generation workers can hold decoding state concurrently. A lease keeps the selected checkpoint resident during generation. Switching unloads the previous checkpoint once active leases finish. Qwen uses BF16; MPS streaming can use a bounded static KV cache and fall back to a dynamic cache. Model loading and inference run on worker threads. Inference uses a local Torch generator per session, greedy decoding when selected, and a per-generation dynamic KV cache.

A load probe checks eager attention weights on the selected device. Unsupported GPU operations fall back to CPU and rebuild the next step from the complete prefix. A client can cancel between steps. In-flight kernels finish before their result is discarded. The WebSocket writer awaits each send and caps the send duration. The transport limits incoming message size and its queue. The client reconnects with capped exponential backoff and discards events for inactive generations. Disconnect cancels the inference session and keeps captured frames in the browser until reset.

## WebSocket v1

Connect to `/ws`. Inbound JSON commands use the following shapes.

```json
{"action":"generate","generation":"client-unique-id","settings":{"prompt":"The capital of France is","limit":8,"temperature":0.8,"top_k":40,"top_p":0.95,"seed":42,"greedy":false}}
{"action":"cancel","generation":"client-unique-id"}
{"action":"select_model","model":"qwen"}
```

Every event includes `v`, `event`, `session`, `sequence`, `generation`, `step`, `timestamp`, and `data`. Sequence is strictly increasing per session. Steps start at 0. Step and generation are null on session events. Layer indices are zero-based positions within the atomic step snapshot.

| Event | Data |
|---|---|
| `model_loading` | null |
| `model_ready` | Checkpoint, revision, device and loaded architecture |
| `generation_started` | Validated decoding configuration |
| `tokens_created` | Full serialized input token IDs and decoded strings |
| `prompt_tokens` | Prompt span with actual IDs and positions when mapped back to the serialized input |
| `token_step` | Embedding, per-layer normalized inputs and outputs, attention, final normalized vector, candidates, selected ID, decoded prefix, entropy, and synchronized forward time |
| `generation_completed` | Delivered token count |
| `generation_cancelled` | Delivered token count |
| `error` | Scope and message |

Large numerical arrays are encoded as contiguous little-endian Float32 bytes inside Base64 strings. A profile carries `size`, `mean`, `std`, `min`, `max`, `rms`, and eight top absolute channels. Each block carries its final query vectors, an attention submatrix flattened head-major then query-major then key-major, and per-head full last-row entropy. On cached steps the server appends the latest causal row and drops positions outside the 16-token window. This preserves previously observed cells without recomputing old queries. WebSocket profiles carry every Nth real channel and full-vector summary statistics. Attention probabilities use 16-bit unsigned normalization at wire precision. The frontend keeps 24 detailed steps and archives older generated steps with coarser samples and last-query attention, up to the independent 256-token generation cap.

The GET `/health` endpoint reports loading, ready, or error. This service is designed for a single-user loopback installation. For shared deployments, add authentication, isolation, and resource controls before exposing it.
