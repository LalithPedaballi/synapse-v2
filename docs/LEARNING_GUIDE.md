# Learning guide

If you’ve built a small NumPy neural network, begin with three familiar objects: the embedding table is a matrix lookup, each projection is a matrix multiply plus bias, and GELU is an element-wise nonlinearity. GPT-2 adds sequence-aware attention, normalization, skip connections, and a training objective that predicts the next position.

## Read the project in this order

| File | What to look for |
|---|---|
| `backend/app/model.py` | Load the pinned tokenizer and model, inspect config, capture tensors, and decode one position |
| `backend/app/main.py` | Validate requests, manage sessions, sequence WebSocket events, and cancel |
| `frontend/src/data.ts` | Match wire types to Python snapshots and unpack Float32 arrays |
| `frontend/src/socket.ts` | Watch each event update execution state and handle reconnection |
| `frontend/src/store.ts` | Locate live versus replay cursors, camera controls and inspector selection |
| `frontend/src/scene/geometry.ts` | Follow one tensor dimension to a 3D point and a GPU buffer offset |
| `frontend/src/scene/shaders.ts` | See per-vertex activation and per-fragment core/halo evaluation |
| `frontend/src/scene/Scene.tsx` | Update attributes when a snapshot changes and uniforms as frames render |
| `frontend/src/scene/CameraRig.tsx` | Interpolate targets and camera positions through the demo |
| `frontend/src/Inspector.tsx` | Read the numerical views that explain what the scene shows |
| `frontend/src/Compare.tsx` | Compare independently generated attention, embeddings, residuals and candidates |
| `frontend/src/App.tsx` | Connect prompt, viewport, playback and recording controls |

### Trace one token

Run a prompt with the limit set to one. The tokenizer returns integer IDs. GPT-2 adds positional vectors to token embeddings, then each block transforms the residual stream. The final position is normalized and projected over the vocabulary. The Python hook API observes selected module inputs or outputs during the same forward call, keeping the outputs intact. The server captures final-query channel vectors and a recent attention window. See [the equations](MATHEMATICS.md).

A WebSocket is an open two-way channel. The server emits model and token events while the client can still send a stop command. The browser decodes the step’s Float32 attributes, sets the current token and frame, and uploads new data only when the trace advances. A vertex shader transforms each position into camera space, projects it to the image plane, and chooses point size and tint. A fragment shader shades that point’s pixels using its distance from the center. The same buffer draws thousands of channels in one call.

### Common interview and demo questions

- **What do the 124 million parameters represent?** Learned scalars in embeddings, weight matrices, biases, and normalizations. Rendered points represent selected activation channels and aggregate vocabulary detail.
- **How does self-attention differ from a fully connected layer over the same tokens?** Weights between positions depend on queries and keys produced for that input. A fixed dense projection applies the same learned coefficient matrix at each token.
- **Why do heatmap rows sometimes sum below one?** The panel shows a suffix of the context and keeps original softmax weights. Keys outside that suffix can hold probability.
- **Why does the second step reuse computation?** Earlier keys and values stay valid because the model is causal. The new query attends to the cached prefix and its own new key.
- **How do you verify the hooks?** Compare instrumented probabilities with an ordinary forward pass and reconstruct the residual sum. The test suite also checks the causal mask and cache behavior.
- **Can attention explain the answer?** Attention weights describe one internal routing operation. Values, projections, MLPs and residual paths all contribute to the prediction.
- **Are the animated timestamps hardware timings?** Only the reported synchronized forward latency is measured. The GPU animations use presentation timing.

### Exercises

1. Recreate one causal attention row in NumPy from a few queries and keys. Confirm that masked entries get zero probability.
2. Use the same prompt and seed twice. Then change temperature and compare raw versus filtered probabilities.
3. Try two prompts with different token counts. Explain how absolute alignment, the visible suffix, and final-position embeddings affect interpretation.
4. Swap top-k 40 for 1. Compare the result with greedy decoding.
5. Extend a profile with a percentile summary and surface it in the inspector while preserving protocol compatibility.
