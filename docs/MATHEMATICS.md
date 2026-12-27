# GPT-2 mathematics

Let T be the number of input positions, D the residual width, H the number of heads and V the vocabulary size. Most computation at a cached decoding step is for one new query position.

1. Tokenization maps UTF-8 text to byte-level BPE IDs. Each row of the input is the sum of a token embedding and a learned positional embedding.
2. Layer normalization computes `γ (x − μ) / sqrt(σ² + ε) + β` across channels for one token.
3. A learned affine map projects normalized channels into Q, K, and V. Split them into H heads of width D/H. The causal mask gives future keys a score of negative infinity. Attention is `softmax(QKᵀ / sqrt(D/H) + mask) V`.
4. Concatenate heads, project to D, and add to the input residual stream.
5. Normalize again. The MLP expands D to 4D, applies GPT-2’s tanh GELU approximation, and projects down to D. Add that result to the stream. The GELU approximation is `0.5 x [1 + tanh(sqrt(2/π) (x + 0.044715 x³))]`.
6. Final normalization precedes the vocabulary projection. The input embedding table is shared with the output projection. The final position produces V logits. Raw model probabilities are their softmax.
7. For sampling, divide logits by temperature. Apply top-k and nucleus filtering, then renormalize. The nucleus retains the smallest ranked prefix meeting the requested probability threshold. Greedy decoding makes the maximum logit the sole selected candidate.
8. Append the selected ID and continue. KV caching preserves key/value vectors for the earlier positions.

Entropy is expressed in nats as `−Σ p log p`. Activation RMS is `sqrt(Σ x² / D)` for a D-channel vector. Prompt comparison uses the RMS of the channel-wise difference between the two final-query vectors. It characterizes two observed forward passes and gives no causal attribution.
