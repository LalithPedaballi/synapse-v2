export type ModelKey = 'gpt2' | 'qwen'
export const modelLabels = { gpt2: 'GPT-2 Research Mode', qwen: 'Qwen Chat Mode' }
export type Token = { id: number; text: string; position?: number }
export type Turn = { role: 'user' | 'assistant'; content: string }
export type Profile = {
  values: string; size: number; stride: number; mean: number; std: number; min: number; max: number; rms: number
  top: [number, number][]
}
export type Region = 'input' | 'heads' | 'ln_1' | 'q' | 'k' | 'v' | 'attn' | 'residualAttention' |
  'ln_2' | 'expand' | 'gate' | 'gateActivation' | 'mlp.act' | 'mlp' | 'residual'
export type CoreRegion = Exclude<Region, 'gate' | 'gateActivation'>
export type Layer = Record<CoreRegion, Profile> & Partial<Record<'gate' | 'gateActivation', Profile>> &
  { attention: string; scores: string; headEntropy: number[] }
export type Candidate = Token & { raw: number; sampled: number; logit: number }
export type Memory = { peakRss: number; acceleratorAllocated: number | null }
export type Frame = {
  modelKey: ModelKey; layers: Layer[]; embedding: Profile; normalized: Profile; offset: number; window: Token[]
  position: { token: Profile; prompt?: Profile; learned?: Profile; cos?: Profile; sin?: Profile }; contextLength: number; promptEmbeddingPosition?: number | null
  selected: Token; candidates: Candidate[]; text: string; done?: boolean; attentionEncoding: 'u16' | 'f32'; archived?: boolean
  entropy: number; samplingEntropy: number; latency: number; device: string; tokensPerSecond: number; memory: Memory
}
export type Model = {
  key: ModelKey; label: string; chat: boolean; model: string; revision: string; blocks: number; heads: number
  kvHeads: number; headWidth: number; width: number; intermediate: number; vocabulary: number; context: number
  traceContext: number; parameters: number; device: string; dtype: string; activation: string; normalization: string
  positionEncoding: string; weightBytes: number; memory: Memory
}
export type Settings = {
  prompt: string; limit: number; temperature: number; top_k: number; top_p: number; seed: number
  greedy: boolean; repetition_penalty: number; concise: boolean
}
export type Event = {
  v: number; event: string; session: string; sequence: number; generation: string | null
  step: number | null; timestamp: string; data: unknown
}
export const maxGenerated = 256
export const detailedTraceLimit = 24
export const defaults: Settings = {
  prompt: '', limit: 12, temperature: 0.8, top_k: 40, top_p: 0.95, seed: 42, greedy: false, repetition_penalty: 1, concise: false,
}
export const chatDefaults: Settings = {
  ...defaults, limit: 128, temperature: 0.6, top_p: 0.9, repetition_penalty: 1.1,
}
export const baseline = {
  blocks: 12, heads: 12, kvHeads: 12, width: 768, intermediate: 3072, vocabulary: 50257, context: 1024,
  activation: 'GELU', normalization: 'LayerNorm', positionEncoding: 'Learned absolute',
}

function bytes(encoded: string) {
  const binary = atob(encoded)
  const result = new Uint8Array(binary.length)
  for (let i = 0; i < binary.length; i++) result[i] = binary.charCodeAt(i)
  return result
}

export function unpack(encoded: string) {
  const result = bytes(encoded)
  if (new Uint8Array(new Uint32Array([1]).buffer)[0] === 1) return new Float32Array(result.buffer)
  const view = new DataView(result.buffer)
  return Float32Array.from({ length: result.length / 4 }, (_, i) => view.getFloat32(i * 4, true))
}

export function displayToken(token: Token) {
  const content = token.text.trim()
  if (/^(?:<\|[^]*\|>|<\/?(?:tool_call|tool_response|think)>)$/iu.test(content)) return ''
  return content
}

export function tokenLabel(token: Token) {
  return token.text.replace(/ /g, '␣').replace(/\n/g, '↵').replace(/\t/g, '⇥') || '∅'
}

export function attentionAt(frame: Frame, layer: number, head: number) {
  const size = frame.window.length
  const encoded = frame.layers[layer].attention
  if (frame.attentionEncoding === 'f32') {
    const values = unpack(encoded)
    return values.subarray(head * size * size, (head + 1) * size * size)
  }
  const rowCount = frame.archived ? 1 : size
  const count = rowCount * size
  const raw = bytes(encoded)
  const data = new DataView(raw.buffer, head * count * 2, count * 2)
  return Float32Array.from({ length: count }, (_, i) => data.getUint16(i * 2, true) / 65535)
}

export function presentationAttention(frame: Frame, promptTokens: Token[]) {
  const width = frame.window.length
  const position = frame.promptEmbeddingPosition ?? frame.contextLength - 1
  const query = Math.min(width - 1, Math.max(0, position - frame.offset))
  const offset = frame.archived ? 0 : query * width
  const visiblePrompt = promptTokens.flatMap(token => {
    const key = (token.position ?? -1) - frame.offset
    return key >= 0 && key < width && key !== query && /[\p{L}\p{N}]/u.test(token.text) ? [key] : []
  })
  const keys = visiblePrompt.length ? visiblePrompt : Array.from({ length: width }, (_, key) => key).filter(key => key !== query)
  let result = { query, head: 0, key: -1, strength: -1, weights: attentionAt(frame, 0, 0).slice(offset, offset + width) }
  for (let head = 0; head < frame.layers[0].headEntropy.length; head++) {
    const weights = attentionAt(frame, 0, head).slice(offset, offset + width)
    for (const key of keys) {
      const strength = weights[key]
      if (strength > result.strength) result = { query, head, key, strength, weights }
    }
  }
  return result
}

export function latestAttention(frame: Frame, layer: number, head: number) {
  return attentionAt(frame, layer, head).slice(-frame.window.length)
}

export function archiveFrame(frame: Frame): Frame {
  // Retain all generated tokens, the latest measured attention row, exact summaries,
  // and a lower-resolution subset of the activation samples on older steps.
  if (frame.archived || frame.attentionEncoding !== 'u16') return frame
  const size = frame.window.length
  const shrink = (profile: Profile) => {
    const samples = atob(profile.values)
    let reduced = ''
    for (let i = 0; i < samples.length; i += 20) reduced += samples.slice(i, i + 4)
    return { ...profile, values: btoa(reduced), stride: profile.stride * 5 }
  }
  return {
    ...frame, archived: true, embedding: shrink(frame.embedding), normalized: shrink(frame.normalized),
    position: Object.fromEntries(Object.entries(frame.position).map(([key, value]) => [key, shrink(value)])) as Frame['position'],
    layers: frame.layers.map(layer => {
      const { attention, scores, headEntropy, ...profiles } = layer
      const matrix = atob(attention)
      let rows = ''
      for (let i = (size - 1) * size * 2; i < matrix.length; i += size * size * 2) {
        rows += matrix.slice(i, i + size * 2)
      }
      return {
        ...Object.fromEntries(Object.entries(profiles).map(([key, value]) => [key, shrink(value)])),
        attention: btoa(rows), scores, headEntropy,
      } as Layer
    }),
  }
}
