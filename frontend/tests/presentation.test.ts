import { describe, expect, it } from 'vitest'
import { advancePresentation, initialPlayback, presentationStages, sequenceSeconds } from '../src/presentationTiming'

describe('manual presentation clock', () => {
  it('pauses at unavailable data and follows the six-stage schedule', () => {
    expect(advancePresentation(initialPlayback, 2, 1, false, 0, false).elapsed).toBe(0)
    const waiting = advancePresentation(initialPlayback, 3, 1, true, 0, false)
    expect(waiting).toMatchObject({ elapsed: 2, stage: 0, fraction: 1, cursor: -1, waiting: true })
    const embedding = advancePresentation(waiting, .01, 1, true, 20, true)
    expect(embedding).toMatchObject({ stage: 1, cursor: 0, waiting: false })
    expect(advancePresentation(embedding, 18, 1, true, 20, true)).toMatchObject({ stage: 5, cursor: 12, done: false })
    expect(sequenceSeconds).toBe(23)
    expect(presentationStages).toHaveLength(6)
  })

  it('keeps the final response visible and extends until live inference finishes', () => {
    const first = advancePresentation(initialPlayback, 11.5, 2, true, 12, false)
    expect(first).toMatchObject({ stage: 5, cursor: 11, waiting: true, done: false })
    const complete = advancePresentation(first, 1, 2, true, 18, true)
    expect(complete).toMatchObject({ stage: 5, cursor: 17, waiting: false, done: true })
  })
})
