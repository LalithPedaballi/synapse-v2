import { BufferGeometry, BufferAttribute, Color, DynamicDrawUsage, Vector3 } from 'three'
import type { Frame, Profile, Region } from '../data'
import { unpack } from '../data'

export type Dimensions = { blocks: number; heads: number; width: number; intermediate: number }
type Field = Region | 'embedding' | 'normalized' | 'vocabulary'
type Point = { x: number; y: number; z: number; layer: number; field: Field; index: number; hue: string; weight: number }
type Path = { a: Vector3; b: Vector3; c: Vector3; layer: number; hue: string; strength: number; segments: number }
export const spacing = 4.48
const height = 1.58
const bankCenter = 5.45
const nominalX = (index: number, blocks: number) => (index - (blocks - 1) / 2) * spacing
const nominalLeft = (blocks: number) => -blocks * spacing / 2 - 2.7
const nominalRight = (blocks: number) => -nominalLeft(blocks)
export const bankSize = (blocks: number) => Math.ceil(blocks / 2)
export const networkHalfWidth = (blocks: number) => bankSize(blocks) * spacing / 2 + 6.3
export function blockPosition(index: number, blocks: number) {
  const bank = bankSize(blocks)
  const upper = index < bank
  const t = upper ? index / Math.max(1, bank - 1) : (index - bank) / Math.max(1, blocks - bank - 1)
  const arch = Math.sin(Math.PI * t)
  return upper
    ? new Vector3((t - .5) * (bank - 1) * spacing, bankCenter + 2.05 * arch + .95 * t, -2.4 + 1.25 * t - 1.65 * arch)
    : new Vector3((.5 - t) * (bank - 1) * spacing - .35, -bankCenter - 1.65 * arch + .6 * t, 2.1 + 2.5 * arch - .66 * t)
}
export const inputPosition = (blocks: number) => blockPosition(0, blocks).add(new Vector3(-spacing / 2 - 2.45, -.4, .05))
export const outputPosition = (blocks: number) => blockPosition(blocks - 1, blocks).add(new Vector3(-spacing / 2 - 2.45, .35, -.05))

const flow = new Map<number, Vector3[]>()
function directions(blocks: number) {
  if (!flow.has(blocks)) flow.set(blocks, Array.from({ length: blocks }, (_, layer) => {
    const bank = bankSize(blocks)
    const start = layer < bank ? 0 : bank
    const end = layer < bank ? bank - 1 : blocks - 1
    const previous = blockPosition(Math.max(start, layer - 1), blocks)
    return blockPosition(Math.min(end, layer + 1), blocks).sub(previous).normalize()
  }))
  return flow.get(blocks)!
}
export const blockX = (index: number, blocks: number) => blockPosition(index, blocks).x
export const left = (blocks: number) => inputPosition(blocks).x
export const right = (blocks: number) => networkHalfWidth(blocks)
export const regionCode: Partial<Record<Field, number>> = {
  embedding: 1, input: 2, ln_1: 3, heads: 4, attn: 5, ln_2: 6,
  'mlp.act': 7, mlp: 8, residual: 9, normalized: 10, vocabulary: 11,
}

function layoutPoint(layer: number, x: number, y: number, z: number, blocks: number) {
  const origin = layer < 0 ? inputPosition(blocks) : layer >= blocks ? outputPosition(blocks) : blockPosition(layer, blocks)
  const nominal = layer < 0 ? nominalLeft(blocks) : layer >= blocks ? nominalRight(blocks) : nominalX(layer, blocks)
  const direction = directions(blocks)[Math.max(0, Math.min(blocks - 1, layer))]
  const axis = x - nominal
  return new Vector3(origin.x + axis * direction.x - z * direction.z, origin.y + y + axis * direction.y,
    origin.z + axis * direction.z + z * Math.abs(direction.x))
}
const ice = '#9ceeff', blue = '#669ffe', violet = '#b496ff', teal = '#55e7d8'
const amber = '#f6bf74'
const color = new Color()
const palette = new Map<string, Color>()
function rgb(hue: string) {
  if (!palette.has(hue)) palette.set(hue, new Color(hue))
  return palette.get(hue)! 
}

export function random(seed: number) {
  return () => {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0
    return seed / 4294967296
  }
}

export function headCenter(head: number, heads: number) {
  const columns = Math.ceil(Math.sqrt(heads))
  const rows = Math.ceil(heads / columns)
  return [(Math.floor(head / columns) - (rows - 1) / 2) * 1.12, (head % columns - (columns - 1) / 2) * 1.03]
}

export function architecture(spec: Dimensions) {
  const rand = random(183)
  const points: Point[] = []
  const boundaries: number[] = [], boundaryTints: number[] = []
  const paths: Path[] = []
  const { blocks, heads, width, intermediate } = spec
  const pointBudget = blocks > 16 ? 332 : Infinity

  function addPath(
    ax: number, ay: number, az: number, bx: number, by: number, bz: number,
    hue: string, strength: number, layer: number, lift = 0, segments = 7,
  ) {
    paths.push({ a: layoutPoint(layer, ax, ay * height, az, blocks), b: layoutPoint(layer, bx, by * height, bz, blocks),
      c: layoutPoint(layer, (ax + bx) / 2, ((ay + by) / 2 + lift) * height, (az + bz) / 2, blocks),
      hue, strength, layer, segments })
  }

  function lattice(x: number, layer: number, field: Field, dimensions: number, ys: number, zs: number,
    amplitude: number, hue: string, thick: number, weight: number) {
    const samples = Math.min(dimensions, field === 'mlp.act' ? pointBudget * 3 : pointBudget)
    for (let sample = 0; sample < samples; sample++) {
      const index = Math.floor(sample * dimensions / samples)
      const column = index % zs
      const row = Math.floor(index / zs) % ys
      const depth = Math.floor(index / (ys * zs))
      const slabs = Math.ceil(dimensions / (ys * zs))
      const u = 2 * column / (zs - 1) - 1
      const v = 2 * row / (ys - 1) - 1
      const taper = Math.sqrt(1 - v * v * .65)
      const drift = (rand() - 0.5) * 0.067
      const cu = u * taper
      const cv = v * Math.sqrt(1 - u * u / 2)
      const radius = cu * cu + cv * cv
      const twist = Math.sin(depth * .45 + cu * 1.9) * .14
      const residual = field === 'input' || field === 'residual'
      const stageHeight = residual ? .47 : 1
      const longitudinal = (depth / Math.max(1, slabs - 1) - .5) * thick * (1 - radius * .32)
      const sweep = field === 'mlp.act' ? (.48 * cv + .24 * Math.cos(cu * Math.PI)) : .21 * radius
      const lift = field === 'mlp.act' ? -.46 : field === 'attn' ? .53 : 0
      const point = layoutPoint(layer, x + longitudinal + sweep + twist + drift,
        cv * amplitude * height * stageHeight + lift + drift, cu * amplitude * (residual ? .63 : 1.19) + drift, blocks)
      points.push({ x: point.x, y: point.y, z: point.z, layer, field, index, hue,
        weight: weight * (0.36 + 0.64 * rand() ** 2) })
    }
  }

  function rim(layer: number, x: number, ry: number, rz: number, hue: string) {
    const tint = rgb(hue).clone().multiplyScalar(.52).toArray()
    for (let i = 0; i < 72; i++) {
      if (i % 12 >= 9) continue
      for (const t of [i, i + 1]) {
        const angle = t / 72 * Math.PI * 2
        const point = layoutPoint(layer, x + Math.cos(angle * 2) * .19, Math.sin(angle) * ry * height,
          Math.cos(angle) * rz, blocks)
        boundaries.push(...point.toArray())
        boundaryTints.push(...tint)
      }
    }
  }

  rim(-1, nominalLeft(blocks) - .1, 2.49, 3.1, teal)
  rim(blocks, nominalRight(blocks) + .25, 2.64, 3.25, amber)
  lattice(nominalLeft(blocks) - .4, -1, 'embedding', width, 24, 16, 2.43, teal, 1.35, 1.08)
  lattice(nominalLeft(blocks) + .74, -1, 'embedding', width, 32, 24, 2.12, ice, .25, .87)
  lattice(nominalRight(blocks) - .85, blocks, 'normalized', width, 32, 24, 1.66, ice, .33, .86)
  lattice(nominalRight(blocks) + .2, blocks, 'vocabulary', 1024, 32, 32, 2.65, amber, .85, .93)

  for (let layer = 0; layer < blocks; layer++) {
    const x = nominalX(layer, blocks)
    const baseHue = layer < bankSize(blocks) ? '#77c4fc' : blue
    if (layer % 4 === 0 || layer === blocks - 1) rim(layer, x + 1.17, 2.58, 3.18, baseHue)
    lattice(x - 1.59, layer, 'input', width, 24, 32, 1.52, teal, .44, .72)
    lattice(x - 1.29, layer, 'ln_1', width, 24, 32, 1.33, ice, .48, .50)
    lattice(x - 0.09, layer, 'attn', width, 24, 32, 1.17, violet, .48, .61)
    lattice(x + 0.23, layer, 'ln_2', width, 24, 32, 1.32, blue, .40, .60)
    lattice(x + 0.82, layer, 'mlp.act', intermediate, 32, 32, 2.48, baseHue, 1.70, .89)
    lattice(x + 1.43, layer, 'mlp', width, 24, 32, 1.58, blue, .36, .68)
    lattice(x + 1.68, layer, 'residual', width, 24, 32, 1.52, ice, .39, .8)
    for (let head = 0; head < heads; head++) {
      const [y, z] = headCenter(head, heads)
      const perHead = Math.floor(width / heads)
      const headStride = blocks > 16 ? 3 : 1
      for (let i = 0; i < perHead; i += headStride) {
        const t = i / perHead * Math.PI * 8
        const radius = 0.12 + 0.29 * (i % 11) / 10
        const hx = x - 1.36 + 1.03 * i / perHead
        const point = layoutPoint(layer, hx, (y + Math.sin(t) * radius) * height + .56, z * 1.18 + Math.cos(t) * radius + .24, blocks)
        points.push({ x: point.x, y: point.y, z: point.z,
          layer, field: 'heads', index: head * perHead + i, hue: violet, weight: 0.85 })
      }
      for (let i = 0; i < (blocks > 16 ? 5 : 9); i++) {
        const t = i / 9 * Math.PI * 2
        const u = y + Math.sin(t) * 0.34
        const v = z + Math.cos(t) * 0.34
        addPath(x - 1.40, y * .89 + .28, z * .89, x - .75, u + .28, v, violet, 0.64, layer, 0.04)
        addPath(x - .75, u + .28, v, x - .12, y * .9 + .28, z * .9, violet, 0.48, layer, 0.04)
      }
    }
    for (let i = 0; i < (blocks > 16 ? 34 : 80); i++) {
      const u = (rand() * 2 - 1) ** 3
      const v = (rand() * 2 - 1) ** 3
      addPath(x + 0.21, u * 1.57, v * 1.57, x + 0.88, u * 2.62, v * 2.62, baseHue, 0.63, layer, u * 0.13)
      addPath(x + 0.95, u * 2.62, v * 2.62, x + 1.62, u * 1.51, v * 1.51, baseHue, 0.55, layer, u * 0.1)
    }
    for (let rail = 0; rail < (blocks > 16 ? 6 : 10); rail++) {
      const z = (rail - 5) * 0.36
      addPath(x - 1.68, -.51, z, x + .26, -.6, z * 1.2, teal, .78, layer, -2.14, 18)
      addPath(x + .21, -.6, z * 1.2, x + 1.72, -.53, z, teal, .67, layer, -1.9, 18)
      addPath(x - 1.65, 1.61, z, x + 1.68, 1.58, z, blue, 0.21, layer, 1.11, 20)
    }
  }
  for (let i = 0; i < 126; i++) {
    const u = rand() * 2 - 1, v = rand() * 2 - 1
    addPath(nominalLeft(blocks) - 2.3, u * 1.6, v * 1.6, nominalLeft(blocks), u * 2.35, v * 2.35, teal, 0.56, -1, v * 0.24)
    addPath(nominalLeft(blocks) + 0.5, u * 2, v * 2, nominalX(0, blocks) - 1.5, u * 1.56, v * 1.56, ice, 0.5, -1)
    addPath(nominalX(blocks - 1, blocks) + 1.65, u * 1.55, v * 1.55, nominalRight(blocks) + 0.2, u * 2.71, v * 2.71, amber, 0.51, blocks, u * 0.4)
  }

  // The bypass lanes connect the sampled residual stream across the full folded path.
  const turn = bankSize(blocks)
  for (let layer = 0; layer < blocks - 1; layer++) {
    const bends = layer === turn - 1
    for (let lane = 0; lane < (bends ? 22 : 19); lane++) {
      const y = (lane % 6 - 2.5) * .29
      const z = (Math.floor(lane / 6) - 1.5) * .51
      const a = layoutPoint(layer, nominalX(layer, blocks) + 1.72, y, z, blocks)
      const b = layoutPoint(layer + 1, nominalX(layer + 1, blocks) - 1.61, y, z, blocks)
      const c = a.clone().lerp(b, .5)
      if (bends) c.add(new Vector3(7.0 + y * 1.9, .18, z * 1.7 + 1.05))
      else c.add(new Vector3(0, y * .32, .12))
      paths.push({ a, b, c, layer, hue: bends ? '#a4d6ff' : '#59bded', strength: bends ? 1.3 : .91, segments: bends ? 34 : 6 })
    }
  }

  // A deterministic order lets each draw-range change thin out the entire network evenly.
  function shuffle<T>(items: T[]) {
    for (let i = items.length - 1; i > 0; i--) {
      const j = Math.floor(rand() * (i + 1))
      ;[items[i], items[j]] = [items[j], items[i]]
    }
  }
  shuffle(points)
  shuffle(paths)
  const pointGeometry = new BufferGeometry()
  pointGeometry.setAttribute('position', new BufferAttribute(Float32Array.from(points.flatMap(p => [p.x, p.y, p.z])), 3))
  pointGeometry.setAttribute('tint', new BufferAttribute(Float32Array.from(points.flatMap(p => rgb(p.hue).toArray())), 3))
  pointGeometry.setAttribute('meta', new BufferAttribute(Float32Array.from(points.flatMap(p => [p.layer, p.weight, p.field === 'heads' ? Math.floor(p.index / (width / heads)) : -1])), 3))
  pointGeometry.setAttribute('componentCode', new BufferAttribute(Float32Array.from(points.map(p => regionCode[p.field] ?? 0)), 1))
  const activation = new BufferAttribute(new Float32Array(points.length), 1).setUsage(DynamicDrawUsage)
  const previous = new BufferAttribute(new Float32Array(points.length), 1).setUsage(DynamicDrawUsage)
  pointGeometry.setAttribute('activation', activation)
  pointGeometry.setAttribute('previous', previous)
  pointGeometry.computeBoundingSphere()

  const linePositions: number[] = [], lineTints: number[] = [], lineMeta: number[] = [], lineEnds: number[] = []
  const point = new Vector3()
  function sample(path: Path, t: number) {
    point.copy(path.a).multiplyScalar((1 - t) ** 2)
    point.addScaledVector(path.c, 2 * t * (1 - t))
    point.addScaledVector(path.b, t ** 2)
  }
  for (const [index, path] of paths.entries()) {
    for (let i = 0; i < path.segments; i++) {
      for (const t of [i / path.segments, (i + 1) / path.segments]) {
        sample(path, t)
        linePositions.push(point.x, point.y, point.z)
        lineTints.push(...rgb(path.hue).toArray())
        lineMeta.push(path.layer, path.strength, t, index % 29 / 29)
      }
    }
    lineEnds.push(linePositions.length / 3)
  }
  const cageGeometry = new BufferGeometry()
  cageGeometry.setAttribute('position', new BufferAttribute(new Float32Array(boundaries), 3))
  cageGeometry.setAttribute('color', new BufferAttribute(new Float32Array(boundaryTints), 3))
  const lineGeometry = new BufferGeometry()
  lineGeometry.setAttribute('position', new BufferAttribute(new Float32Array(linePositions), 3))
  lineGeometry.setAttribute('tint', new BufferAttribute(new Float32Array(lineTints), 3))
  lineGeometry.setAttribute('meta', new BufferAttribute(new Float32Array(lineMeta), 4))
  const signalGeometry = new BufferGeometry()
  const signalPaths = paths.slice(0, 620)
  signalGeometry.setAttribute('position', new BufferAttribute(Float32Array.from(signalPaths.flatMap(p => p.a.toArray())), 3))
  signalGeometry.setAttribute('bend', new BufferAttribute(Float32Array.from(signalPaths.flatMap(p => p.c.toArray())), 3))
  signalGeometry.setAttribute('destination', new BufferAttribute(Float32Array.from(signalPaths.flatMap(p => p.b.toArray())), 3))
  signalGeometry.setAttribute('tint', new BufferAttribute(Float32Array.from(signalPaths.flatMap(p => color.copy(rgb(p.hue)).lerp(rgb(ice), 0.3).toArray())), 3))
  signalGeometry.setAttribute('meta', new BufferAttribute(Float32Array.from(signalPaths.flatMap(p => [p.layer, rand()])), 2))

  function apply(frame: Frame | undefined, promptEmbedding = false) {
    const target = activation.array
    const fields = ['input', 'heads', 'ln_1', 'attn', 'ln_2', 'mlp.act', 'mlp', 'residual'] as const
    function sampled(profile?: Profile) {
      return profile && { data: unpack(profile.values), stride: profile.stride || 1, mean: profile.mean, scale: Math.max(profile.rms * 2, .00001) }
    }
    const arrays = frame?.layers.map(layer => Object.fromEntries(fields.map(field => [field, sampled(layer[field])])))
    const embedding = sampled(promptEmbedding ? frame?.position.prompt ?? frame?.embedding : frame?.embedding)
    const normalized = sampled(frame?.normalized)
    previous.array.set(target)
    for (let i = 0; i < points.length; i++) {
      const p = points[i]
      if (p.field === 'vocabulary') {
        const value = frame?.candidates[Math.floor(p.index / 48)]?.raw ?? 0
        target[i] = Math.min(1, Math.sqrt(value) * 2)
        continue
      }
      const vector = p.field === 'embedding' ? embedding : p.field === 'normalized' ? normalized : arrays?.[p.layer]?.[p.field]
      const sample = vector && p.index % vector.stride === 0 ? vector.data[p.index / vector.stride] : undefined
      target[i] = vector ? Math.tanh((sample ?? vector.mean) / vector.scale) : 0
    }
    activation.needsUpdate = previous.needsUpdate = true
  }

  return { cageGeometry, pointGeometry, lineGeometry, signalGeometry, points, paths, lineEnds, signalPaths, apply }
}
