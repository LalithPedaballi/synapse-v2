export const presentationStages = [
  { name: 'Tokens', title: 'Tokenization', message: 'Splitting your question into the model’s input tokens.', seconds: 2 },
  { name: 'Embeddings', title: 'Embeddings', message: 'Turning tokens into numerical vectors.', seconds: 3 },
  { name: 'Attention', title: 'Self-attention', message: 'Measuring how the input tokens relate to one another.', seconds: 4 },
  { name: 'Layers', title: 'Transformer processing', message: 'Refining the representation across the transformer.', seconds: 6 },
  { name: 'Prediction', title: 'Next-token prediction', message: 'Scoring the most likely next tokens.', seconds: 3 },
  { name: 'Response', title: 'Generating response', message: 'Writing the answer one token at a time.', seconds: 5 },
] as const

export const sequenceSeconds = presentationStages.reduce((time, stage) => time + stage.seconds, 0)
export type PresentationPlayback = {
  elapsed: number; stage: number; fraction: number; cursor: number; waiting: boolean; done: boolean
}
export const initialPlayback: PresentationPlayback = { elapsed: 0, stage: 0, fraction: 0, cursor: -1, waiting: true, done: false }

/** Advance only when evidence required by the current visual stage has arrived. */
export function advancePresentation(previous: PresentationPlayback, delta: number, speed: number,
  tokensAvailable: boolean, frames: number, inferenceFinished: boolean): PresentationPlayback {
  const elapsed = previous.elapsed + Math.max(0, delta) * speed
  if (!tokensAvailable) return { ...previous, waiting: true }
  if (!frames && elapsed >= presentationStages[0].seconds) {
    return { ...previous, elapsed: presentationStages[0].seconds, fraction: 1, waiting: true }
  }
  let stage = 0
  let start = 0
  while (stage < presentationStages.length - 1 && elapsed >= start + presentationStages[stage].seconds) {
    start += presentationStages[stage].seconds
    stage++
  }
  const fraction = Math.min(1, (elapsed - start) / presentationStages[stage].seconds)
  const cursor = stage < 1 ? -1 : stage < 5 ? 0
    : Math.max(previous.cursor, Math.min(frames - 1, Math.floor((elapsed - start) * Math.max(6, (frames - 1) / 5))))
  return { elapsed, stage, fraction, cursor, waiting: elapsed >= sequenceSeconds && !inferenceFinished && cursor >= frames - 1,
    done: elapsed >= sequenceSeconds && inferenceFinished && cursor >= frames - 1 && frames > 0 }
}
