# Record a manual SYNAPSE V2 presentation

1. Open the local app and wait for **Model ready**. Choose **Qwen Chat Mode** for questions or **GPT-2 Research Mode** for text completions.
2. Press **P** or click **Present**. Press **F** or click the fullscreen icon. The prompt composer and manual camera controls remain available.
3. Start your screen recorder, then orbit the network for a few seconds. Type your prompt manually and press **Play** when ready. For a one-sentence answer, keep **Concise response** checked in Qwen Chat Mode.
4. Follow the six stages. You can orbit, pan, zoom or manually focus a numbered block during any stage. Press **0** or use Reset view to restore the fitted overview.
5. Leave the completed answer visible while you make a final manual orbit. Use the replay button to repeat the same captured trace. Use Reset to return to an empty prompt.

Recommended prompts include “Why is the sky blue?” and “Explain gravity in one sentence.” “What is the capital of France?” gives a shorter result when recording time is tight. The model generates each answer locally when you submit the prompt.

| Recording time | Action |
|---|---|
| 00–05 s | Orbit the idle network |
| 05–10 s | Type a prompt and press Play |
| 10–12 s | Real input token IDs illuminate |
| 12–15 s | Signed embedding samples appear |
| 15–19 s | Weighted attention arcs appear |
| 19–25 s | The captured first-token trace advances across transformer blocks |
| 25–28 s | Raw and filtered candidate probabilities appear |
| 28–33 s | The answer appears progressively |
| 33–35 s | Manually orbit or zoom out |

The presentation clock targets 23 seconds at 1× when the first snapshot and complete answer are ready in time. Slower inference extends playback until real data arrives. The clock controls visual pacing only. Pausing it keeps the current stage and selected snapshot on screen while inference may continue. Replay uses the same captured tokens and probabilities. Camera movement is independent of the presentation clock.

| Shortcut | Action |
|---|---|
| P | Enter or leave Presentation Mode |
| Space | Pause or resume playback |
| F | Fullscreen |
| 0 | Reset overview |
| Esc | Leave Presentation Mode |
| Drag / right drag / scroll | Orbit / pan / zoom |
| Double-click a block | Manually focus the block |

Text inputs own keystrokes while focused. Use the visible controls without leaving an input. Chrome’s fullscreen presentation shows the recording surface with the prompt, progress, and result. Use your normal macOS or browser screen recorder for the manual walkthrough.
