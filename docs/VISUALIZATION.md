# Tensor-to-geometry mapping

| Region | Model data | Geometry |
|---|---|---|
| Input | Byte-BPE token IDs and positions | Interactive token chips and positions |
| Embeddings | Final query’s combined token and learned position vector | Two views of a 768-channel embedding lattice |
| Residual and layer norm | Captured input, normalization, and output vectors | Narrow channel grids and curved structural bypasses |
| Attention heads | Concatenated per-head outputs before the learned output projection | Twelve structured head clusters per block, sampling the loaded head width |
| Attention projection | Result after the learned output projection | Dense lattice downstream of the head groups |
| MLP expansion | Captured 3,072-channel post-GELU vector | Wide multi-slab volume |
| MLP contraction | Captured 768-channel affine output | Narrow lattice before adding the residual |
| Final normalization | Last normalized vector | Lattice before vocabulary projection |
| Vocabulary projection | Raw/sampling candidates, logits and chosen ID | Candidate-driven output wall, bars and feedback path |

The static layout uses configurable dimensions from the loaded model. Sampled points use captured channel values and other points can use their measured tensor mean for ambient color. The inspector distinguishes sampled channels from channels without a retained value. Some regions repeat a vector to show its spatial structure. Each shader maps signed values to cool-positive and violet-negative colors with saturating magnitude and amber highlights at large relative magnitudes. Intermediate RMS normalizes brightness across tensors whose scales differ. In the activation inspector, numerical values use the original Float32 scale.

The line batch draws smooth curves between spatial stages. Their topology represents the architecture and does not encode individual learned weight coefficients. Layer RMS and replay position modulate pathway brightness. In the attention mode, arcs encode actual softmax weights from the selected head. Arc height and opacity increase with weight. Positions in a cropped heatmap are never renormalized. The feedback path represents appending the generated ID before another decode step.

Batched points and line segments use reusable GPU buffers. GPU vertex shaders animate signal positions along quadratic curves. Point fragments draw a tight luminous core and a soft halo. Quality levels thin deterministic samples and adjust pixel ratio and postprocessing. Floor guides, structural outlines, and slow idle shimmer orient the viewer. Idle stops inference-driven signal particles. Live flashes and cinematic playback use interpolation independently of measured device latency.

The overview folds the linear computation order into two banks connected by a residual transfer curve. Block labels show the exact model order. Presentation Mode runs a separate playback clock and updates visible activation bands without moving the orbit camera. The expanded block view shows model-specific Q/K/V, normalization, residual, and MLP paths. Its causal score panel reconstructs scaled dot products from captured query projections, position factors, and cache keys; the attention weights themselves come directly from eager attention.
