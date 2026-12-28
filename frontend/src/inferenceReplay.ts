export const replayDuration = 45
export const defaultReplaySpeed = 1.74
export const replaySpeeds = [1, 1.25, 1.5, defaultReplaySpeed, 2] as const

export const replayStages = [
  { start: 0, title: 'Tokenization', caption: 'Your text is split into smaller pieces called tokens.' },
  { start: 6, title: 'Embeddings', caption: 'Each token becomes a vector of numbers.' },
  { start: 12, title: 'Self-attention', caption: 'Each token gathers context from earlier tokens and itself.' },
  { start: 19, title: 'Transformer blocks', caption: 'Multiple layers refine the representation of the text.' },
  { start: 28, title: 'Next-token prediction', caption: 'The model estimates which token could come next.' },
  { start: 34, title: 'Response generation', caption: 'This process repeats until the response is complete.' },
  { start: 41, title: 'Network overview', caption: '' },
] as const

export function replayAt(time: number, blocks: number, frames: number) {
  let stage = replayStages.length - 1
  while (stage > 0 && replayStages[stage].start > time) stage--
  const start = replayStages[stage].start
  const end = replayStages[stage + 1]?.start ?? replayDuration
  const fraction = Math.max(0, Math.min(1, (time - start) / (end - start)))
  return {
    stage, fraction,
    layer: stage === 3 ? Math.round((blocks - 1) * fraction) : 0,
    cursor: stage === 6 ? frames - 1 : stage === 5 ? Math.min(frames - 1, Math.floor(fraction * frames)) : 0,
  }
}

export const traceDisclosure = 'Visualization based on captured model inference. Network geometry and signal motion are simplified for interpretability.'

export function replayQuery(frame: { promptEmbeddingPosition?: number | null; offset: number; window: readonly unknown[] }) {
  const index = (frame.promptEmbeddingPosition ?? -1) - frame.offset
  return index >= 0 && index < frame.window.length ? index : frame.window.length - 1
}
