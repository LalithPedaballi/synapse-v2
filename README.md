# SYNAPSE V2 · Neural Network Observatory

An interactive 3D instrument for exploring local transformer inference. Choose **GPT-2 Research Mode** for text completion or **Qwen Chat Mode** for conversation. The dashboard places the conversation alongside the live network, with measured attention, activations, and next-token probabilities available in the inspector on the right.

![Neural Network dashboard showing the live Qwen transformer, the chat, and the next-token inspector](assets/screenshots/dashboard.png)

[Watch the 44-second demo (MP4)](assets/demo/synapse-v2-demo.mp4). It shows a live chat response, the next-token inspector, and the full Inference Explorer replay.

Press **P** for the manual recording workspace. Enter a prompt, press **Play**, and follow the captured computation from tokenization to the generated response. Choose **Explore Inference** beside a completed answer or press **D** to follow its actual tokens and measurements through the network. See the [Inference Explorer guide](docs/DEMO_GUIDE.md) and [presentation guide](docs/PRESENTATION_GUIDE.md).

<table>
  <tr>
    <td><img src="assets/screenshots/04-transformer-block.png" alt="Signed MLP activations in a transformer block"></td>
    <td><img src="assets/screenshots/06-attention-heatmap.png" alt="Measured attention heatmap and 3D arcs"></td>
  </tr>
</table>

## Run locally

Requires Node.js 22+, npm, [uv](https://docs.astral.sh/uv/), a WebGL2 browser, and a few GB of free disk space. Setup fetches pinned checkpoint files and Python wheels. GPT-2 is about 548 MB on disk; Qwen is about 3.1 GB. Qwen is downloaded when selected by the local hardware policy. Run `cd backend && uv run --locked python -m app.download qwen` to cache it explicitly. CUDA wheels may need additional disk space.

```bash
./scripts/setup.sh
./scripts/start.sh
```

Open [http://127.0.0.1:5173](http://127.0.0.1:5173). The backend selects CUDA, Apple MPS, or CPU. Set `SYNAPSE_DEVICE=cpu` to force the CPU, or `SYNAPSE_MODEL=gpt2` to choose the default checkpoint. After setup, set `HF_HUB_OFFLINE=1` to use the local cache. Both development services bind to loopback. Prompts and captured traces stay in the running application and are cleared on refresh.

The renderer shows the architecture during model loading. Backend status is available at `/health`. If startup fails, check the terminal output, then rerun setup to verify dependencies and the model cache. Optional port and device overrides are in [the environment example](.env.example).

### Manual setup

```bash
cd backend
uv sync --locked --python 3.12
uv run --locked python -m app.download
uv run --locked uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```bash
cd frontend
npm ci
npm run dev -- --host 127.0.0.1
```

Run `npm run build` for static assets. A static host needs to forward `/ws` and `/health` to the backend. The bundled Vite preview server already forwards those paths.

## Explore

- **Network** shows the embedding volume, attention heads, projection stages, MLPs, residual bypasses, and vocabulary projection for the loaded checkpoint. Select a block to move the camera inside it.
- **Attention** shows measured token-to-token weights for one layer and head. Select a heatmap cell to highlight its query and key in the 3D overlay.
- **Activations** exposes signed values, distribution summaries, top channels, and layer-by-layer RMS. Select a rendered neuron in this mode to inspect its tensor and channel.
- **Predictions** shows raw model probabilities and probabilities after decoding filters, with the selected ID, logits on hover, and token history.
- **Architecture** explains model-specific tensor shapes. Double-click or select a block to inspect its expanded Q/K/V, softmax, residual and MLP stages.
- **Token Journey** replays each generated token through the selected model’s actual computation order, with selectable stages and replay speed.
- **Compare prompts** computes a forward pass for each prompt and shows token differences, embedding and residual distances, attention differences, and candidate probabilities.
- **Presentation Mode** keeps the camera manual and reveals captured computation over a paced six-stage sequence. See the [manual recording guide](docs/PRESENTATION_GUIDE.md).

| Input | Action |
|---|---|
| Drag, scroll, right drag | Orbit, zoom, pan |
| Block number or inspector block | Focus on that block |
| 1–6 | Switch visualization mode |
| P | Toggle manual Presentation Mode |
| 0 | Restore overview camera |
| D | Start or restart Inference Explorer |
| H | Toggle presentation |
| F | Toggle fullscreen |
| Space | Pause or resume playback |
| Esc | Close comparison or exit demo or presentation |

## Inference and rendering

```mermaid
flowchart LR
  Prompt --> Tokenizer[Checkpoint tokenizer]
  Tokenizer --> Model[PyTorch decoder with KV cache]
  Model --> Hooks[Hooks and attention weights]
  Model --> Decoder[Raw softmax and sampling]
  Hooks --> Stream[Bounded WebSocket token snapshots]
  Decoder --> Stream
  Stream --> State[Live and recorded state]
  State --> Scene[WebGL points and GLSL pathways]
  State --> Inspector[Interactive numerical inspector]
```

| Checkpoint | Parameters | Blocks | Query / KV heads | Residual / MLP width |
|---|---:|---:|---:|---:|
| GPT-2 Small | 124,439,808 | 12 | 12 / 12 | 768 / 3,072 |
| Qwen2.5-1.5B-Instruct | 1,543,714,304 | 28 | 12 / 2 | 1,536 / 8,960 |

The backend reads the architecture from the loaded checkpoint and counts shared weights once. Qwen conversation uses its native chat template and streams only the assistant’s new response. GPT-2 continues the entered text. The model pool keeps one resident checkpoint.

Point clouds represent tensor channels and trainable-model stages. Geometry spacing, frame outlines, background motion, signal speeds, bypass curves, and camera movement are design choices. Connections illustrate data flow and sampled attention relationships. Replay uses genuine captured data with interpolated presentation timing. See the [tensor mapping](docs/VISUALIZATION.md), [protocol and architecture](docs/ARCHITECTURE.md), and [mathematics](docs/MATHEMATICS.md).

## Verification and limits

```bash
./scripts/verify.sh
# With the app running and Playwright Chromium installed:
./scripts/verify.sh --browser
```

Use `npx playwright install chromium` from `frontend/` for the bundled browser. Set `SYNAPSE_CHROME_CHANNEL=chrome` to use installed Chrome. Set `SYNAPSE_GALLERY` to the output folder to capture the browser gallery. See [measured performance](docs/PERFORMANCE.md) and the [learning guide](docs/LEARNING_GUIDE.md).

- GPT-2 is a pretrained text completion model. Its output can be inaccurate, repetitive, or biased.
- The generation limit is 256 tokens. The latest 24 traces keep the full visible 16-position attention window. Older steps retain coarser channel samples, exact summary statistics, and the final query’s attention row. The window is never renormalized. Traced Qwen context is capped at 2,048 positions to bound eager attention memory.
- The 3D output plane visualizes top candidates. The backend computes over the full vocabulary. Long prefill uses full eager attention and can be slower than cached decoding.
- Screenshot export saves the rendered canvas. Browser-tab recording includes text and overlays and requires browser permission.
- Future work includes trace export, more checkpoint families, and synchronized side-by-side 3D comparison.

## Attribution

Visualization by Sri Lalith Reddy · © 2026

Application code is MIT licensed. The separately downloaded checkpoints are [OpenAI GPT-2 Small](https://huggingface.co/openai-community/gpt2), under its repository’s MIT license, and [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), under Apache 2.0. The backend uses PyTorch, Transformers, FastAPI, Uvicorn, and NumPy. The renderer uses React, Three.js, React Three Fiber, Drei, React Three Postprocessing, Zustand, and Lucide. Inter and IBM Plex Mono are bundled through Fontsource under the SIL Open Font License. Dependency notices are distributed by their respective packages.
