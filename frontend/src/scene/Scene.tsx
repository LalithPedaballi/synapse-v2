import { replayAt } from '../inferenceReplay'
import { Component, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import type { ReactNode, RefObject } from 'react'
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { Bloom, EffectComposer } from '@react-three/postprocessing'
import { BufferAttribute, BufferGeometry, Color, Line, LineBasicMaterial, Mesh, MeshBasicMaterial, QuadraticBezierCurve3, TubeGeometry, Vector3 } from 'three'
import type { ThreeEvent } from '@react-three/fiber'
import { attentionAt, baseline, displayToken, presentationAttention } from '../data'
import { current, enterBlock, focus, read, set, useStore } from '../store'
import { architecture, blockPosition, inputPosition, outputPosition, right, random } from './geometry'
import type { Dimensions } from './geometry'
import { connectionMaterial, neuronMaterial, signalMaterial } from './shaders'
import { BlockDetail, DetailLabels } from './BlockDetail'
import { journeyStages } from '../journeyStages'
import { CameraRig } from './CameraRig'

const qualityNames = ['Low', 'Medium', 'High', 'Ultra'] as const
const qualitySettings = [
  { points: .38, paths: .30, dpr: .85, signals: .28 },
  { points: .65, paths: .63, dpr: 1, signals: .53 },
  { points: 1, paths: .87, dpr: 1.35, signals: .83 },
  { points: 1, paths: 1, dpr: 1.8, signals: 1 },
]

function Network({ spec, quality }: { spec: Dimensions; quality: number }) {
  const layout = useMemo(() => architecture(spec), [spec])
  const materials = useMemo(() => [neuronMaterial(), connectionMaterial(), signalMaterial()], [])
  const frame = useStore(current)
  const promptEmbedding = useStore(s => s.presentation ? s.presentationPlayback.stage === 1
    : s.replayTime !== null && replayAt(s.replayTime, spec.blocks, s.frames.length).stage === 1)
  const animated = useRef({ change: 0, received: -100 })
  const time = useRef(0)
  const pulses = useRef(0)
  const settled = useRef(0)
  useLayoutEffect(() => {
    layout.apply(frame, promptEmbedding)
    const layerEnergy = materials[1].uniforms.energyByLayer.value as Float32Array
    layerEnergy.fill(0)
    if (frame) {
      layerEnergy[0] = Math.tanh((promptEmbedding ? frame.position.prompt ?? frame.embedding : frame.embedding).rms * 2)
      frame.layers.forEach((layer, i) => { layerEnergy[i + 1] = Math.tanh(layer.attn.rms + layer['mlp.act'].rms) })
      layerEnergy[frame.layers.length + 1] = Math.tanh(frame.normalized.rms)
    }
    animated.current = { change: time.current, received: frame ? time.current : -100 }
  }, [frame, layout, materials, promptEmbedding])
  useEffect(() => () => {
    layout.cageGeometry.dispose()
    layout.pointGeometry.dispose()
    layout.lineGeometry.dispose()
    layout.signalGeometry.dispose()
  }, [layout])
  useEffect(() => () => materials.forEach(material => material.dispose()), [materials])

  useFrame((renderer, delta) => {
    const s = read()
    const manual = s.presentation && s.purpose === 'presentation'
    if (!manual || s.presentationPlaying || s.presentationPlayback.done) time.current += delta
    const boost = qualitySettings[quality]
    const elapsed = time.current - animated.current.received
    const play = s.presentationPlayback
    const story = play.stage
    const layerProgress = Math.min(spec.blocks - 1, play.fraction * spec.blocks)
    const processing = Math.floor(layerProgress)
    const replay = s.replayTime === null ? null : replayAt(s.replayTime, spec.blocks, s.frames.length)
    const replayStage = replay?.stage ?? -1
    const captured = s.playbackLayer
    const staged = !s.live && captured >= -1
    const stage = manual && s.presentationPlayback.cursor >= 0 && story === 3 ? processing
      : replay ? replayStage < 2 ? -1.45 : replayStage === 6 ? -2 : captured : staged && !manual ? captured : -2
    const sweep = manual ? story < 2 ? -1 : story === 2 ? 0 : story === 3 ? layerProgress : story === 4 ? spec.blocks
      : elapsed < .17 ? spec.blocks : Math.min(spec.blocks, -1 + (elapsed - .17) * 49)
      : replay ? captured : staged ? captured : s.active && frame ? (pulses.current * 23) % (spec.blocks + 2) - 1 : -1 + elapsed * 8
    const complete = manual ? play.done : replay ? replayStage === 6 : !!frame && !s.active && !staged
    settled.current += ((complete ? 1 : 0) - settled.current) * (1 - Math.exp(-delta * 4.2))
    const energy = manual ? (play.cursor < 0 && story !== 0) || play.done ? 0 : story === 5 ? .66 * Math.exp(-elapsed * 4) : (play.cursor < 0 && !s.promptTokens.length) ? 0 : .92
      : replay ? (replayStage > 0 && replayStage < 6 ? .82 : 0) : s.playing || (s.live && elapsed < 1.8) ? .91 : 0
    const presentationFocus = manual && play.cursor >= 0 && !play.done ? (story <= 2 ? (story === 2 ? 0 : -1)
      : story === 3 ? processing : story === 4 ? spec.blocks : -99) : -99
    const pointCount = Math.floor(layout.points.length * boost.points)
    const pathCount = Math.floor(layout.paths.length * boost.paths * s.density)
    layout.pointGeometry.setDrawRange(0, pointCount)
    layout.lineGeometry.setDrawRange(0, layout.lineEnds[pathCount - 1] ?? 0)
    layout.signalGeometry.setDrawRange(0, energy ? Math.floor(layout.signalPaths.length * boost.signals * s.density) : 0)
    if (!replay && (!manual || s.presentationPlaying)) pulses.current += delta * s.signal
    for (const mat of materials) {
      mat.uniforms.time.value = s.replayTime === null ? pulses.current : s.replayTime * s.signal
      mat.uniforms.finish.value = settled.current
      mat.uniforms.exposure.value = 1 + (1 - boost.points) * .64
      mat.uniforms.sweep.value = sweep
      mat.uniforms.live.value = energy
      mat.uniforms.stage.value = stage
      mat.uniforms.transition.value = Math.min(1, (time.current - animated.current.change) * 7)
      mat.uniforms.pointScale.value = s.size * renderer.gl.getPixelRatio() * Math.min(1.22, Math.max(.75, renderer.size.height / 625))
      mat.uniforms.selected.value = manual ? presentationFocus : replay && replayStage > 0 && replayStage < 6 ? captured : s.mode === 'Attention' || s.mode === 'Activations' ? s.layer : -99
      mat.uniforms.componentFocus.value = manual && play.cursor >= 0 && !play.done ? story === 1 ? 1 : story === 2 ? 4 : story === 4 ? 11 : -1 : replayStage === 1 ? 1 : replayStage === 2 ? 4 : replayStage === 4 ? 11 : -1
      mat.uniforms.attentionDim.value = manual && story === 2 && play.cursor >= 0 ? .6 : 0
      mat.uniforms.head.value = s.mode === 'Attention' ? s.head : -99
    }
  })

  const markerPositions = useMemo(() => Array.from({ length: spec.blocks }, (_, i) => blockPosition(i, spec.blocks)), [spec.blocks])
  function inspect(event: ThreeEvent<MouseEvent>) {
    if (read().mode !== 'Activations' || read().presentation || event.index === undefined) return
    const p = layout.points[event.index]
    if (p && p.layer >= 0 && p.layer < spec.blocks) {
      event.stopPropagation()
      set({ layer: p.layer, dimension: p.index, inspector: true })
      window.dispatchEvent(new CustomEvent('synapse-region', { detail: p.field }))
    }
  }
  const activationMode = useStore(s => s.mode === 'Activations' && !s.presentation)
  return <group>
    <lineSegments geometry={layout.cageGeometry}><lineBasicMaterial vertexColors transparent opacity={.33} depthWrite={false} /></lineSegments>
    <points geometry={layout.pointGeometry} material={materials[0]} onClick={activationMode ? inspect : undefined} />
    <lineSegments geometry={layout.lineGeometry} material={materials[1]} />
    <points geometry={layout.signalGeometry} material={materials[2]} frustumCulled={false} />
    {markerPositions.map((point, i) => <mesh key={i} position={point} visible={false} onDoubleClick={event => {
      event.stopPropagation()
      if (read().presentation) focus('Inside a Transformer Block', i)
      else enterBlock(i)
    }}><boxGeometry args={[3.65, 7.4, 5.6]} /><meshBasicMaterial transparent opacity={0} depthWrite={false} colorWrite={false} /></mesh>)}
  </group>
}

function Environment({ blocks }: { blocks: number }) {
  const { floor, dust } = useMemo(() => {
    const positions: number[] = [], tints: number[] = []
    function line(a: number[], b: number[], hue: Color) {
      positions.push(...a, ...b)
      tints.push(...hue.toArray(), ...hue.toArray())
    }
    const faint = new Color('#111b31'), major = new Color('#1e2f47'), rail = new Color('#304662')
    const y = -12.6, end = right(blocks) + 8
    for (let i = -Math.floor(end); i <= end; i++) line([i, y, -14], [i, y, 11], i % 5 === 0 ? major : faint)
    for (let z = -14; z <= 11; z++) line([-end, y, z], [end, y, z], z % 5 === 0 ? major : faint)
    for (const z of [-3.4, 3.4, 5.45]) line([-end + 4, y + .04, z], [end - 4, y + .04, z], rail)
    for (let x = -end + 4; x <= end - 4; x += .36) {
      const i = Math.round((x + end - 4) / .36)
      line([x, y + .06, 5.45], [x, y + .06, 5.45 + (i % 10 === 0 ? .36 : .14)], rail)
    }
    const geom = new BufferGeometry()
    geom.setAttribute('position', new BufferAttribute(new Float32Array(positions), 3))
    geom.setAttribute('color', new BufferAttribute(new Float32Array(tints), 3))
    const rand = random(228)
    const atmosphere = new BufferGeometry()
    atmosphere.setAttribute('position', new BufferAttribute(Float32Array.from({ length: 510 }, (_, i) => {
      if (i % 3 === 0) return (rand() - .5) * 118
      if (i % 3 === 1) return (rand() - .33) * 30
      return (rand() - .85) * 35
    }), 3))
    return { floor: geom, dust: atmosphere }
  }, [blocks])
  useEffect(() => () => { floor.dispose(); dust.dispose() }, [floor, dust])
  return <>
    <color attach="background" args={['#080e1a']} />
    <fogExp2 attach="fog" args={['#080e1a', .010]} />
    <lineSegments geometry={floor}><lineBasicMaterial vertexColors transparent opacity={.48} /></lineSegments>
    <points geometry={dust}><pointsMaterial color="#6a8ea9" size={.066} transparent opacity={.34} sizeAttenuation depthWrite={false} /></points>
  </>
}

function Labels({ spec, container }: { spec: Dimensions; container: RefObject<HTMLDivElement | null> }) {
  const enabled = useStore(s => s.labels)
  const mode = useStore(s => s.mode)
  const selected = useStore(s => s.layer)
  const frame = useStore(current)
  const tokens = useStore(s => s.userTokens)
  const token = useStore(s => s.token)
  const replay = useStore(s => s.replayTime)
  const presentation = useStore(s => s.presentation)
  const manual = useStore(s => s.presentation && s.purpose === 'presentation')
  const playback = useStore(s => s.presentationPlayback)
  const layer = manual && playback.stage === 3 ? Math.min(spec.blocks - 1, Math.floor(playback.fraction * spec.blocks)) : selected
  const input = inputPosition(spec.blocks), output = outputPosition(spec.blocks)
  if (!enabled) return null
  const visible = tokens.filter(item => displayToken(item)).slice(-5)
  const showTokens = !presentation ? replay === null : manual && playback.stage < 3
  return <div className="spatial-labels" ref={container}>
    {Array.from({ length: spec.blocks }, (_, i) => {
      if (replay !== null && (mode !== 'Attention' || i !== layer)) return null
      if (presentation && !(manual && playback.stage === 3 && i === layer)) return null
      const center = blockPosition(i, spec.blocks)
      return <button key={i} data-anchor={`${center.x},${center.y - 4.32},${center.z + 2.8}`}
        className={'world-index ' + (i === layer && (!presentation || playback.stage === 3) ? 'world-index--active' : '')}
        title={`Inspect transformer block ${i + 1}`} onClick={() => presentation ? focus('Inside a Transformer Block', i) : enterBlock(i)}>
        {String(i + 1).padStart(2, '0')}
      </button>
    })}
    <button data-anchor={`${input.x},${input.y - 4.28},${input.z + 2.9}`} className="world-label" onClick={() => focus('Input Embeddings')}>Embeddings</button>
    <button data-anchor={`${output.x},${output.y - 4.28},${output.z + 2.9}`} className="world-label world-label--output" onClick={() => focus('Output Prediction')}>Prediction</button>
    {showTokens && visible.map((item, i) => {
      const position = item.position ?? (presentation ? tokens.length : frame?.contextLength ?? tokens.length) - visible.length + i
      const incoming = manual ? 3.1 - Math.min(1, (playback.fraction - i * .1) / .58) * 1.45 : 1.65
      return <button key={position} data-anchor={`${input.x - incoming},${input.y + (visible.length / 2 - i) * 1.24},${input.z + 2.7}`}
        className={`world-token ${token === position ? 'world-token--active' : ''}`} title={`Position ${position} · ID ${item.id}`}
        onClick={() => set({ token: position, inspector: true })}>
        {!presentation && <small>{position}</small>}{displayToken(item)}
      </button>
    })}
  </div>
}
function Projection({ container }: { container: RefObject<HTMLDivElement | null> }) {
  const v = useMemo(() => new Vector3(), [])
  const anchors = useMemo(() => new WeakMap<HTMLElement, { coordinate: Vector3; key: string }>(), [])
  const pose = useMemo(() => ({ matrix: new Float64Array(16).fill(NaN), width: 0, height: 0 }), [])
  useFrame(({ camera, size }) => {
    if (!container.current) return
    camera.updateMatrixWorld()
    const matrix = camera.matrixWorld.elements
    const moved = size.width !== pose.width || size.height !== pose.height ||
      matrix.some((value, i) => Math.abs(value - pose.matrix[i]) > .00001) || !Number.isFinite(pose.matrix[0])
    if (moved) {
      pose.matrix.set(matrix)
      pose.width = size.width
      pose.height = size.height
    }
    for (const child of container.current.children) {
      const node = child as HTMLElement
      const anchor = node.dataset.anchor!
      let previous = anchors.get(node)
      if (!moved && previous?.key === anchor) continue
      if (previous?.key !== anchor) {
        const [x, y, z] = anchor.split(',').map(Number)
        previous = { key: anchor, coordinate: new Vector3(x, y, z) }
        anchors.set(node, previous)
      }
      v.copy(previous.coordinate).project(camera)
      node.style.visibility = v.z > 1 || v.z < -1 || Math.abs(v.x) > .97 || Math.abs(v.y) > .93 ? 'hidden' : 'visible'
      const x = (v.x * .5 + .5) * size.width
      const y = (.5 - v.y * .5) * size.height
      node.style.transform = `translate3d(clamp(var(--label-inset, 0px), ${x}px, calc(${size.width}px - var(--label-inset, 0px))), ${y}px, 0) translate(-50%, -50%)`
    }
  })
  return null
}

function Overlays({ spec }: { spec: Dimensions }) {
  const mode = useStore(s => s.mode)
  const frame = useStore(current)
  const layer = useStore(s => s.layer)
  const head = useStore(s => s.head)
  const token = useStore(s => s.token)
  const hover = useStore(s => s.attentionHover)
  const replay = useStore(s => s.replayTime)
  const manual = useStore(s => s.presentation && s.purpose === 'presentation')
  const story = useStore(s => s.presentationPlayback.stage)
  const promptTokens = useStore(s => s.userTokens)
  const playing = useStore(s => s.presentationPlaying)
  const done = useStore(s => s.presentationPlayback.done)
  const feedback = useMemo(() => {
    const from = outputPosition(spec.blocks), to = inputPosition(spec.blocks)
    return new QuadraticBezierCurve3(from, from.clone().lerp(to, .5).add(new Vector3(-6.5, 0, 5)), to)
  }, [spec.blocks])
  const feedbackLine = useMemo(() => new Line(new BufferGeometry().setFromPoints(feedback.getPoints(70)),
    new LineBasicMaterial({ transparent: true, opacity: .2, color: '#f9bb76' })), [feedback])
  const feedbackHead = useRef<Mesh>(null)
  const feedbackProgress = useRef(1)
  useEffect(() => { feedbackProgress.current = 0 }, [frame])
  useEffect(() => () => { feedbackLine.geometry.dispose(); feedbackLine.material.dispose() }, [feedbackLine])
  useFrame((_, dt) => {
    if (!feedbackHead.current) return
    if (replay !== null) {
      const progress = replayAt(replay, spec.blocks, 1).fraction
      feedbackProgress.current = (progress * 3) % 1
    } else if (!manual || playing) feedbackProgress.current += dt * 1.45
    feedbackHead.current.visible = feedbackProgress.current < 1
    feedback.getPoint(Math.min(1, feedbackProgress.current), feedbackHead.current.position)
  })
  const arcs = useMemo(() => {
    if (!frame || (manual ? story !== 2 : mode !== 'Attention')) return []
    const focusLayer = manual ? 0 : layer
    const center = blockPosition(focusLayer, spec.blocks)
    const weights = attentionAt(frame, focusLayer, manual ? 0 : head)
    const size = frame.window.length
    const manualData = manual && presentationAttention(frame, promptTokens)
    const index = manualData ? manualData.query : !frame.archived && hover && hover[0] < size ? hover[0]
      : !manual && !frame.archived && token >= frame.offset ? Math.min(size - 1, token - frame.offset) : size - 1
    const row = manualData ? manualData.weights : weights.slice(frame.archived ? 0 : index * size, frame.archived ? size : (index + 1) * size)
    return [...row].map((weight, key) => ({ weight, key })).filter(({ weight }) => weight > .0001)
      .sort((a, b) => b.weight - a.weight).slice(0, manual ? 6 : 12).map(({ weight, key }) => {
        const spread = manual ? .36 : .49
        const offset = (key - (size - 1) / 2) * spread
        const query = (index - (size - 1) / 2) * spread
        const a = center.clone().add(new Vector3(-.75, 1.45, query))
        const c = center.clone().add(new Vector3(offset, 1.45, -1.42))
        const b = center.clone().add(new Vector3((offset - .5) * .5, 2.35 + Math.sqrt(weight) * 2.15, (query - 1.42) * .5))
        const geometry = new TubeGeometry(new QuadraticBezierCurve3(a, b, c), 28, .021 + Math.sqrt(weight) * .063, 5, false)
        const material = new MeshBasicMaterial({ color: hover?.[1] === key ? '#f3e7ff' : weight > .2 ? '#c5a0ff' : '#a07bec',
          transparent: true, depthWrite: false, opacity: .32 + Math.sqrt(weight) * .65 })
        return new Mesh(geometry, material)
      })
  }, [frame, mode, layer, head, token, hover, manual, story, spec.blocks, promptTokens])
  useEffect(() => () => arcs.forEach(arc => { arc.geometry.dispose(); arc.material.dispose() }), [arcs])
  return <>
    {arcs.map((arc, i) => <primitive key={i} object={arc} />)}
    {frame && (manual ? story >= 5 && !done : replay === null || replayAt(replay, spec.blocks, 1).stage === 5) && <>
      <primitive object={feedbackLine} />
      <mesh ref={feedbackHead}><sphereGeometry args={[.12, 12, 8]} /><meshBasicMaterial color="#ffdaa4" /></mesh>
    </>}
  </>
}

function Monitor({ auto, adjust, quality }: { auto: boolean; adjust: (v: number) => void; quality: number }) {
  const timer = useRef(0)
  const frames = useRef(0)
  const evaluations = useRef(0)
  const { gl } = useThree()
  useEffect(() => {
    const autoReset = gl.info.autoReset
    gl.info.autoReset = false
    const lost = (event: Event) => { event.preventDefault(); set({ error: 'WebGL context lost. The browser will attempt to restore it.' }) }
    const restored = () => set({ error: '' })
    gl.domElement.addEventListener('webglcontextlost', lost)
    gl.domElement.addEventListener('webglcontextrestored', restored)
    return () => {
      gl.info.autoReset = autoReset
      gl.domElement.removeEventListener('webglcontextlost', lost)
      gl.domElement.removeEventListener('webglcontextrestored', restored)
    }
  }, [gl])
  useFrame((_, delta) => {
    timer.current += delta
    frames.current++
    if (timer.current > 1.15) {
      const fps = Math.round(frames.current / timer.current)
      const render = gl.info.render
      set(s => ({ metrics: { ...s.metrics, points: render.points, lines: render.lines, calls: render.calls,
        fps, ms: timer.current * 1000 / frames.current, scale: gl.getPixelRatio() } }))
      evaluations.current = fps < 38 ? Math.min(-1, evaluations.current - 1) : fps > 57 ? Math.max(1, evaluations.current + 1) : 0
      if (auto && evaluations.current < -2 && quality > 0) { adjust(quality - 1); evaluations.current = 0 }
      if (auto && evaluations.current > 6 && quality < 2) { adjust(quality + 1); evaluations.current = 0 }
      timer.current = 0
      frames.current = 0
    }
    gl.info.reset()
  }, -10)
  return null
}

class CanvasBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() { return { failed: true } }
  render() {
    return this.state.failed ? <div className="webgl-error">WebGL 2 is unavailable. Model inspection remains available in the analysis panels.</div> : this.props.children
  }
}

export default function Scene() {
  const labelContainer = useRef<HTMLDivElement>(null)
  const model = useStore(s => s.model)
  const qualityName = useStore(s => s.quality)
  const bloom = useStore(s => s.bloom)
  const presentation = useStore(s => s.presentation)
  const expanded = useStore(s => !s.presentation && (s.insideBlock || s.mode === 'Token Journey' && !s.live &&
    ['ln_1', 'q', 'scores', 'softmax', 'heads', 'residualAttention', 'ln_2', 'mlp.act'].includes(journeyStages(s.model?.key)[s.journeyStage].region)))
  const [auto, adjust] = useState(1)
  const quality = qualityName === 'Auto' ? auto : qualityNames.indexOf(qualityName)
  const dims = useMemo(() => ({ blocks: model?.blocks ?? baseline.blocks, heads: model?.heads ?? baseline.heads,
    width: model?.width ?? baseline.width, intermediate: model?.intermediate ?? baseline.intermediate }),
  [model?.blocks, model?.heads, model?.width, model?.intermediate])
  return <CanvasBoundary><><Canvas className="observatory-canvas" camera={{ fov: 43, position: [7.4, 11.5, 49], near: .08, far: 400 }}
    gl={{ antialias: true, alpha: false, powerPreference: 'high-performance', preserveDrawingBuffer: true }}
    dpr={presentation && qualityName === 'Auto' ? Math.min(1.12, qualitySettings[quality].dpr) : qualitySettings[quality].dpr}
    fallback={<div className="webgl-error">A browser with WebGL 2 is required for the 3D view.</div>}>
    <Environment blocks={dims.blocks} />
    {expanded ? <BlockDetail blocks={dims.blocks} /> : <><Network spec={dims} quality={quality} /><Overlays spec={dims} /></>}
    <Projection container={labelContainer} />
    <CameraRig blocks={dims.blocks} />
    <Monitor auto={qualityName === 'Auto'} adjust={adjust} quality={quality} />
    {bloom > 0 && quality > 0 && <EffectComposer multisampling={quality === 3 ? 4 : 0}>
      <Bloom intensity={bloom * .66} luminanceThreshold={.38} luminanceSmoothing={.24} mipmapBlur />
    </EffectComposer>}
  </Canvas>{expanded ? <DetailLabels blocks={dims.blocks} container={labelContainer} /> : <Labels spec={dims} container={labelContainer} />}</></CanvasBoundary>
}
