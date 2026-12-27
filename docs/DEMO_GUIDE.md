# Record the 45-second demonstration

1. Start the app and wait for **Model ready**. Set viewport quality to High or Auto. Use fullscreen for a clean 16:9 frame. Use **Vertical presentation** under viewport settings for a 9:16 crop.
2. Press **D** or choose the clapperboard in the viewport tools. The backend captures real GPT-2 decoding for “The future of artificial intelligence is.” Playback begins when capture completes.
3. Pause with **Space**. Choose the demo’s video button and share the browser tab in the system picker. A browser supporting tab capture and MediaRecorder can save the video when stopped. An OS screen recorder can also capture the tab.
4. Press **H** to hide controls. Press **D** to restart the captured sequence. “Recorded inference” remains visible during the sequence. Press **H** after the end card and stop the recording. Trim the lead-in and tail in your editor.
5. The camera button exports a PNG of the WebGL scene. A full browser screenshot includes the captions and inspector overlays.

| Seconds | Camera and content |
|---|---|
| 0–5 | Lattice close-up and full model reveal |
| 5–10 | Prompt and token chips |
| 10–16 | Embedding volume and first blocks |
| 16–24 | Residual stream and head volumes |
| 24–31 | Block 5 attention arcs and measured heatmap |
| 31–38 | Output walkthrough and candidate distribution |
| 38–45 | Real generated text and pullback to the end card |

The capture is silent. The animation clock is separate from inference. Generating a new prompt replaces the current capture. Restarting a retained demo reuses its exact token trace.
