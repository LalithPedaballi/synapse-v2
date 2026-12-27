# Performance and verification

The performance inspector reports the previous frame’s Three.js draw calls, points and line segments. Frame interval and FPS come from render-loop wall-clock intervals. Device memory is the browser’s approximate Device Memory API value when present. Socket throughput is measured from received message length over a time window. Inference timing covers the synchronized PyTorch forward call with instrumentation. The decode rate divides the number of completed samples by the sum of those forward times. It excludes aggregation, transport and display time.

Low, Medium, High and Ultra control the batched geometry sample size and render pixel ratio. Auto starts at High, falls a level after repeated sub-38 FPS samples, and gradually returns toward High when sustained above 57 FPS. The active camera, resolution, generated tensor load, and operating-system scheduling all affect measured frame intervals.

The Apple Silicon verification uses a Mac16,12 with Apple M4, 16 GB RAM, Chrome ANGLE Metal, and PyTorch MPS. See the browser test’s telemetry output for sample frame rates and inference times. The source includes a CPU fallback and selects CUDA on a CUDA-enabled system.

| Browser sample at 1440 × 900 | Measured result |
|---|---:|
| Idle overview, High at 1.35× pixel ratio | 53 FPS / 18.9–19.0 ms frame interval |
| Idle draw workload | 104,874 points / 31,731 line segments / 23 draw calls |
| Post-generation rendering samples | 56–59 FPS |
| Final cached step for “Once upon a time” | 27.1–36.5 ms synchronized forward |
| 12-step forward-only rate for the same prompt | 10.5–15.7 tokens/s |

The Playwright run exercised 1920 × 1080, 1440 × 900, 1280 × 800, 2560 × 1440, and a 420 × 800 mobile layout. The [screenshot gallery](../assets/screenshots/) covers eight states of the live and recorded interface. Visual passes increased lattice height and camera elevation, refined projection labels and the color/halo balance, then tightened close-up framing and cinematic captions.

A forced CPU smoke test loaded the same pinned weights from the offline cache, completed one greedy step, captured all 12 layers, and measured 60.43 ms for the synchronized forward call. CUDA and browser tab recording were unavailable to the automated verification. Browser permission is needed to select the recorded surface.

## Manual presentation on Apple M4

The upgraded presentation was exercised in Chrome using Apple M4 Metal, with Qwen BF16 inference on PyTorch MPS. The browser typed and submitted four independent prompts, observed all six processing stages, orbited the network while playback was paused, resumed, replayed the same capture, and reset between runs. The 1× replay of “Why is the sky blue?” took **23.10 seconds**. Its initial run took **24.16 seconds**, including the pause and interaction checks.

| Qwen question | Selected steps, including EOS | Backend rate | Final synchronized forward |
|---|---:|---:|---:|
| Why is the sky blue? | 45 | 3.07 steps/s | 114.6 ms |
| What is a neural network? | 33 | 3.54 steps/s | 89.8 ms |
| What is the capital of France? | 8 | 4.37 steps/s | 87.2 ms |
| Explain gravity in one sentence. | 24 | 4.49 steps/s | 92.2 ms |

The upgraded backend rate includes model execution, instrumentation and the paced WebSocket send loop. Qwen weights used **2.88 GiB**, accelerator tensors occupied **about 2.89 GiB** at the end of these runs, and recorded backend peak RSS was **about 0.42 GiB**. MPS uses unified memory; process RSS and MPS tensor allocation are different counters. Chrome measured **31 FPS** in the 1920 × 1080 idle presentation sample under the active workstation load. Auto quality can lower resolution and geometry density when frame pacing drops. Replay extends if inference supplies the required data after the visual clock reaches it.

Actual before and after captures and all manual processing stages are in [the upgrade gallery](../assets/screenshots/upgrade/). The [manual recording guide](PRESENTATION_GUIDE.md) lists the timing and keyboard controls.
