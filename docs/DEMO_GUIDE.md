# Inference Explorer

1. Run the app, select a checkpoint, and enter your own prompt. Press **Enter** to submit. Use the right-hand inspector to see selected tokens and next-token probabilities during inference.
2. After **Inference captured** appears, choose **Explore Inference** beside the answer or press **D**. The explorer uses the completed trace from that interaction.
3. Pause or resume with **Space**, restart with **D**, and exit with **Escape**. Move the pointer or use the keyboard to reveal the controls. Supported replay speeds are 1×, 1.25×, 1.5×, 1.74×, and 2×.
4. For recording, use your system screen recorder. **F** toggles fullscreen. The dashboard screenshot button exports the WebGL canvas. A browser or screen capture includes the prompt, data panels, and ending credit.

| Replay clock | Stage | Captured evidence |
|---|---|---|
| 0–6 s | Tokenization | Input token IDs and text pieces from the loaded tokenizer |
| 6–12 s | Embeddings | Dimensions and sampled channels from the captured prompt embedding, or the final input embedding when the former is unavailable |
| 12–19 s | Self-attention | Selected query and head, weights from the visible context window |
| 19–28 s | Transformer blocks | Residual and feed-forward RMS by block |
| 28–34 s | Next-token prediction | Candidate logits, raw and sampling probabilities, and selected token ID |
| 34–41 s | Response generation | Cumulative text from each captured generation step |
| 41–45 s | Network overview | Loaded checkpoint name and parameter count |

At 1.74× the 45-second sequence takes about 25.86 seconds. Forward-pass timings in the explorer come from the backend capture. The replay clock drives the camera, the data reveals, and the illustrative motion through the network. Geometry, pulses, and point placement simplify the relationships between measured tensors. See the [measurement and geometry mapping](VISUALIZATION.md).
