import { describe, expect, it } from 'vitest'
import { attentionAt, tokenLabel, unpack } from '../src/data'
import type { Frame } from '../src/data'
import { architecture } from '../src/scene/geometry'

describe('wire data and GPU buffers', () => {
  it('decodes signed little-endian Float32 vectors and isolates a head', () => {
    const binary = new Uint8Array(32)
    const view = new DataView(binary.buffer)
    for (let i = 0; i < 8; i++) view.setFloat32(i * 4, i / 8 - .25, true)
    const encoded = btoa(String.fromCharCode(...binary))
    expect([...unpack(encoded)]).toEqual([-.25, -.125, 0, .125, .25, .375, .5, .625])
    const frame = { attentionEncoding: 'f32', window: [{ id: 0, text: 'A' }, { id: 1, text: ' B' }], layers: [{ attention: encoded }] } as Frame
    expect([...attentionAt(frame, 0, 1)]).toEqual([.25, .375, .5, .625])
    expect(tokenLabel({ id: 1, text: ' B\n' })).toBe('␣B↵')
  })

  it('batches measured dimensions, all blocks and sampled routes', () => {
    const layout = architecture({ blocks: 12, heads: 12, width: 768, intermediate: 3072 })
    expect(layout.points.length).toBeGreaterThan(90_000)
    expect(layout.points.length).toBeLessThan(125_000)
    expect(layout.paths.length).toBeGreaterThan(4_000)
    expect(new Set(layout.points.map(p => p.layer)).size).toBe(14)
    layout.apply(undefined)
    expect(layout.pointGeometry.getAttribute('activation').getX(0)).toBe(0)
    layout.pointGeometry.dispose()
    layout.lineGeometry.dispose()
    layout.cageGeometry.dispose()
    layout.signalGeometry.dispose()
  })
})
