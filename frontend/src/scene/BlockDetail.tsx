import { useEffect, useMemo } from 'react'
import type { RefObject } from 'react'
import { BufferAttribute, BufferGeometry, Color, CubicBezierCurve3, Line, LineBasicMaterial, Vector3 } from 'three'
import { blockParts } from '../BlockInspector'
import type { Part } from '../BlockInspector'
import { current, set, useStore } from '../store'
import { blockPosition } from './geometry'
import { journeyStages } from '../journeyStages'
import { latestAttention, unpack } from '../data'

const V = (x: number, y: number, z: number) => new Vector3(x, y, z)
const position = {
  input: V(-7.1, 1.4, 0), ln_1: V(-5.3, 1.4, 0), q: V(-3.55, 2.65, 0), k: V(-3.55, 1.4, .09),
  v: V(-3.55, .16, .16), scores: V(-1.65, 2.52, -.12), softmax: V(.05, 2.52, -.12), heads: V(1.65, 1.51, .06),
  attn: V(3.48, 1.45, .08), residualAttention: V(5.25, 1.45, .08),
  ln_2: V(5.25, -.61, .25), expand: V(3.35, -.64, .25), gate: V(3.35, -2.08, .58),
  gateActivation: V(1.35, -2.08, .58), 'mlp.act': V(.06, -.65, .25),
  mlp: V(-2.24, -.65, .25), residual: V(-5.45, -.94, .54),
}
type Key = Part['key']
const links: [Key, Key, number][] = [
  ['input','ln_1',0], ['ln_1','q',0], ['ln_1','k',0], ['ln_1','v',0], ['q','scores',0], ['k','scores',0],
  ['scores','softmax',0], ['softmax','heads',0], ['v','heads',-.25], ['heads','attn',0], ['attn','residualAttention',0],
  ['input','residualAttention',2.65], ['residualAttention','ln_2',0], ['ln_2','expand',0], ['expand','mlp.act',0],
  ['ln_2','gate',0], ['gate','gateActivation',0], ['gateActivation','mlp.act',0], ['mlp.act','mlp',0],
  ['mlp','residual',0], ['residualAttention','residual',-2.05],
]

function Cluster({ part, data, selected }: { part: Part; data: Float32Array | undefined; selected: boolean }) {
  const cloud = useMemo(() => {
    const count = part.key === 'heads' ? 360 : 220
    const positions: number[] = [], colors: number[] = []
    const base = new Color(part.hue)
    const tint = new Color()
    for (let i = 0; i < count; i++) {
      const t = 2.399963 * i
      const z = (i % 29) / 28 * 2 - 1
      const radius = Math.sqrt(1 - z * z) * (.30 + .10 * Math.cos(i * .11))
      const group = part.key === 'heads' ? (i % 12 - 5.5) * .075 : 0
      const value = data?.[i % Math.max(data.length, 1)] ?? 0
      const energy = Math.min(1, Math.abs(value))
      positions.push(z * .65, Math.sin(t) * radius + group, Math.cos(t) * radius + group * .32)
      tint.copy(base).lerp(new Color(value < 0 ? '#8e5fd5' : '#e7fdff'), .18 + energy * .59)
      colors.push(...tint.toArray())
    }
    const geometry = new BufferGeometry()
    geometry.setAttribute('position', new BufferAttribute(new Float32Array(positions), 3))
    geometry.setAttribute('color', new BufferAttribute(new Float32Array(colors), 3))
    return geometry
  }, [part, data])
  useEffect(() => () => cloud.dispose(), [cloud])
  return <group position={position[part.key]}>
    <points geometry={cloud}><pointsMaterial vertexColors size={selected ? .075 : .059} transparent
      depthWrite={false} opacity={selected ? 1 : .49} /></points>
    <mesh onClick={event => { event.stopPropagation(); set({ blockPart: part.key }) }}>
      <sphereGeometry args={[.48, 8, 6]} /><meshBasicMaterial transparent opacity={0} depthWrite={false} />
    </mesh>
  </group>
}

export function BlockDetail({ blocks }: { blocks: number }) {
  const layer = useStore(s => s.layer)
  const model = useStore(s => s.model)
  const frame = useStore(current)
  const head = useStore(s => s.head)
  const picked = useStore(s => s.blockPart)
  const mode = useStore(s => s.mode)
  const stage = useStore(s => s.journeyStage)
  const parts = useMemo(() => blockParts(Boolean(model?.chat)), [model?.chat])
  const data = useMemo(() => {
    if (!frame) return null
    const tensor = frame.layers[layer]
    return Object.fromEntries(parts.map(part => {
      const values = part.key === 'softmax' ? latestAttention(frame, layer, head)
        : part.key === 'scores' ? unpack(tensor.scores).slice(head * frame.window.length, (head + 1) * frame.window.length)
        : tensor[part.key] && unpack(tensor[part.key]!.values)
      return [part.key, values]
    }))
  }, [frame, layer, head, parts])
  const paths = useMemo(() => {
    const included = new Set(parts.map(part => part.key))
    return links.filter(([a, b]) => included.has(a) && included.has(b)).map(([a, b, lift]) => {
      const origin = position[a], end = position[b]
      const curve = new CubicBezierCurve3(origin, origin.clone().lerp(end, .23).add(V(0, lift, .48)),
        origin.clone().lerp(end, .74).add(V(0, lift, .48)), end)
      return new Line(new BufferGeometry().setFromPoints(curve.getPoints(48)),
        new LineBasicMaterial({ color: lift ? '#4ecec2' : '#688bc7', opacity: lift ? .66 : .42, transparent: true }))
    })
  }, [parts])
  useEffect(() => () => paths.forEach(path => { path.geometry.dispose(); path.material.dispose() }), [paths])
  const highlighted = mode === 'Token Journey' ? journeyStages(model?.key)[stage].region : picked
  return <group position={blockPosition(layer, blocks)}>
    {paths.map((path, i) => <primitive key={i} object={path} />)}
    {parts.map(part => <Cluster key={part.key} part={part} data={data?.[part.key]}
      selected={part.key === highlighted || highlighted === 'q' && ['k', 'v'].includes(part.key)} />)}
  </group>
}

export function DetailLabels({ blocks, container }: { blocks: number; container: RefObject<HTMLDivElement | null> }) {
  const layer = useStore(s => s.layer)
  const model = useStore(s => s.model)
  const picked = useStore(s => s.blockPart)
  const mode = useStore(s => s.mode)
  const stage = useStore(s => s.journeyStage)
  const active = mode === 'Token Journey' ? journeyStages(model?.key)[stage].region : picked
  const center = blockPosition(layer, blocks)
  return <div className="spatial-labels" ref={container}>
    {blockParts(!!model?.chat).map(part => <button key={part.key}
      data-anchor={center.clone().add(position[part.key]).add(V(0, -.53, .06)).toArray().join(',')}
      className={`detail-node ${part.key === active ? 'detail-node-active' : ''}`}
      onClick={() => set({ blockPart: part.key })}>{part.label}</button>)}
  </div>
}
