export const lessons = [
  ['Tokenization', 'Text → token IDs [T]', 'Byte-level BPE starts with bytes and joins common adjacent units. Spaces can belong to a token.'],
  ['Token embeddings', 'ID → learned vector [D]', 'An embedding lookup gives each vocabulary ID a learned vector. GPT-2 adds a learned position vector before the first block.'],
  ['Layer normalization', '[T, D] → [T, D]', 'Normalize each token across channels with (x − μ) / √(σ² + ε), then apply learned scale and bias.'],
  ['Query, key and value', '[T, D] → 3 × [H, T, D/H]', 'Learned linear projections build a query, a key and a value for each token and head. Queries score keys. Values are mixed using those scores.'],
  ['Causal self-attention', '[H, T, D/H] → [H, T, D/H]', 'Compute QKᵀ / √(D/H), mask keys after each query with −∞, then apply row-wise softmax and multiply by V.'],
  ['Attention output projection', '[T, D] → [T, D]', 'Concatenate head outputs and apply a learned linear projection before adding back the residual stream.'],
  ['Residual connections', '[T, D] + [T, D]', 'Add each sublayer output to its input. The main stream can preserve information while sublayers contribute updates.'],
  ['Feed-forward expansion', '[T, D] → [T, 4D]', 'A learned affine layer expands the channels independently at each position. GPT-2 applies a tanh approximation to GELU.'],
  ['Feed-forward contraction', '[T, 4D] → [T, D]', 'A second affine layer projects activated features back to the residual width, before the residual addition.'],
  ['Vocabulary logits', '[T, D] → [T, V]', 'After final normalization, multiply by the transpose of the token embedding table to score every vocabulary ID.'],
  ['Softmax and temperature', '[V] → [V]', 'Softmax turns logits into probabilities. Divide by temperature before sampling. Top-k and top-p remove candidates before renormalizing.'],
  ['Autoregressive decoding', 'T → T + 1', 'Append the chosen ID and repeat. Cached keys and values let GPT-2 process only the new position on each subsequent step.'],
] as const
