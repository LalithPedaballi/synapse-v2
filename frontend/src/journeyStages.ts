import type { Frame, ModelKey, Profile, Region } from './data'

export type Stage = { title: string; text: string; region: Region | 'embedding' | 'position' | 'scores' |
  'softmax' | 'normalized' | 'vocabulary' | 'feedback' | 'tokens' | 'selection' | 'remaining' }
const input: Stage[] = [
  { title: 'Input text', region: 'tokens', text: 'This text enters the model as part of the current continuation context.' },
  { title: 'Tokenization', region: 'tokens', text: 'The tokenizer maps the serialized context to vocabulary IDs.' },
  { title: 'Embedding lookup', region: 'embedding', text: 'The final query token indexes a learned row in the embedding table.' },
]
const learned: Stage = { title: 'Learned position embedding', region: 'position', text: 'GPT-2 adds a learned positional vector to the token embedding.' }
const rotary: Stage = { title: 'Rotary position information', region: 'position', text: 'Qwen rotates query and key channels using sine and cosine coefficients for this position.' }
const normalize: Stage = { title: 'Pre-attention normalization', region: 'ln_1', text: 'The block normalizes the input stream before projecting the attention inputs.' }
const project: Stage = { title: 'Query, key and value', region: 'q', text: 'Learned projections produce queries, keys and values for the current position.' }
const tail: Stage[] = [
  { title: 'Causal attention scores', region: 'scores', text: 'The scaled query–key dot products score accessible keys; future positions are masked.' },
  { title: 'Attention softmax', region: 'softmax', text: 'Softmax normalizes scores into a distribution over accessible positions.' },
  { title: 'Attention aggregation', region: 'heads', text: 'Each head mixes value vectors by weight, then the concatenated results are projected.' },
  { title: 'Attention residual addition', region: 'residualAttention', text: 'The projected attention output is added to the block’s input residual stream.' },
  { title: 'Pre-MLP normalization', region: 'ln_2', text: 'The updated residual stream is normalized before entering the feed-forward network.' },
  { title: 'Feed-forward processing', region: 'mlp.act', text: 'The feed-forward network expands channels, applies its nonlinear operation, then contracts back to residual width.' },
  { title: 'Remaining transformer blocks', region: 'remaining', text: 'Successive blocks update the residual stream with attention and feed-forward operations.' },
  { title: 'Final hidden state', region: 'normalized', text: 'Final normalization prepares the last query vector for the vocabulary projection.' },
  { title: 'Vocabulary projection', region: 'vocabulary', text: 'The output head computes a logit for every vocabulary ID.' },
  { title: 'Next-token softmax', region: 'vocabulary', text: 'Raw softmax probabilities describe the model distribution; decoding controls determine the sampling distribution.' },
  { title: 'Token selection', region: 'selection', text: 'The decoder selects an ID from the filtered distribution or takes the greedy maximum.' },
  { title: 'Autoregressive feedback', region: 'feedback', text: 'The chosen ID joins the prefix and becomes the query for the next inference step unless generation ends.' },
]
const pipelines = {
  gpt2: [...input, learned, normalize, project, ...tail],
  qwen: [...input, normalize, project, rotary, ...tail],
}
export const lastJourneyStage = pipelines.gpt2.length - 1
export const journeyStages = (key: ModelKey = 'gpt2') => pipelines[key]

export function stageProfile(stage: Stage, frame: Frame, layer: number): Profile | undefined {
  if (stage.region === 'embedding') return frame.position.token
  if (stage.region === 'position') return frame.position.cos ?? frame.position.learned
  if (stage.region === 'normalized') return frame.normalized
  if (stage.region === 'remaining') return frame.layers.at(-1)?.residual
  if (stage.region === 'feedback') return undefined
  const snapshot = frame.layers[layer]
  return stage.region in snapshot ? snapshot[stage.region as Region] : undefined
}
