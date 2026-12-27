import { useMemo, useRef } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import { Vector3, MathUtils, CatmullRomCurve3 } from 'three'
import type { OrbitControls as Orbit } from 'three-stdlib'
import { read, set } from '../store'
import { blockPosition, inputPosition, networkHalfWidth, outputPosition } from './geometry'
import { lastJourneyStage } from '../journeyStages'
import { moveJourney } from '../Journey'
import { advancePresentation, initialPlayback } from '../presentationTiming'
import type { PresentationPlayback } from '../presentationTiming'

export const demoDuration = 45
const snaps = [0, 5, 10, 16, 24, 31, 38, 45]
const V = (x: number, y: number, z: number) => new Vector3(x, y, z)
const wireDirection = V(.22, .17, 1).normalize()

function overview(blocks: number, aspect: number, fov: number) {
  const target = V(2.1, -.38, 0)
  const horizontal = V(0, 1, 0).cross(wireDirection).normalize()
  const vertical = wireDirection.clone().cross(horizontal)
  const tan = Math.tan(MathUtils.degToRad(fov / 2))
  const halfWidth = networkHalfWidth(blocks)
  const centers = [inputPosition(blocks), outputPosition(blocks),
    ...Array.from({ length: blocks }, (_, index) => blockPosition(index, blocks))]
  let distance = 0
  const corners = centers.flatMap(center => [-1.9, 1.9].flatMap(x => [-4.3, 4.3]
    .flatMap(y => [-3.1, 3.1].map(z => center.clone().add(V(x, y, z))))))
  corners.push(V(halfWidth - .65, 0, 1.8))
  for (const point of corners) {
    const corner = point.sub(target)
    distance = Math.max(distance, corner.dot(wireDirection) + Math.max(
      Math.abs(corner.dot(horizontal)) / (tan * aspect * .94), Math.abs(corner.dot(vertical)) / (tan * .91),
    ))
  }
  return { target, position: target.clone().addScaledVector(wireDirection, distance) }
}

export function CameraRig({ blocks }: { blocks: number }) {
  const orbit = useRef<Orbit>(null)
  const { camera, size } = useThree()
  const initialized = useRef(false)
  const last = useRef(-1)
  const moving = useRef(false)
  const userMoved = useRef(false)
  const aspectHistory = useRef(0)
  const clock = useRef(0)
  const cinematic = useRef<number | null>(null)
  const report = useRef(0)
  const playclock = useRef(0)
  const journeyClock = useRef(0)
  const manual = useRef<PresentationPlayback>(initialPlayback)
  const presentationRunning = useRef(false)
  const goal = useMemo(() => ({ position: V(0, 0, 0), target: V(0, 0, 0) }), [])
  const aspect = size.width / Math.max(1, size.height)
  const full = useMemo(() => overview(blocks, Math.max(.4, aspect), 43), [blocks, aspect])
  const tour = useMemo(() => {
    const input = inputPosition(blocks), output = outputPosition(blocks)
    const layer = blockPosition(Math.floor(blocks / 3), blocks)
    const near = blockPosition(1, blocks)
    const positions = [
      input.clone().add(V(-.8, .3, 5.1)), full.position.clone(), input.clone().add(V(-2, 4.8, 13)),
      near.clone().add(V(2.2, 5, 13)), layer.clone().add(V(-3, 4.4, 9.9)), layer.clone().add(V(1, 4.3, 10.5)),
      output.clone().add(V(-3.4, 5.2, 15.7)), full.position.clone(),
    ]
    const targets = [input.clone(), full.target.clone(), input.clone(), near.clone(), layer.clone(), layer.clone(), output.clone(), full.target.clone()]
    return { positions: new CatmullRomCurve3(positions), targets: new CatmullRomCurve3(targets) }
  }, [blocks, full])

  useFrame((_, delta) => {
    const control = orbit.current
    if (!control) return
    const s = read()
    const run = s.presentation && s.purpose === 'presentation' && s.presentationPlaying
    if (run && !presentationRunning.current) {
      moving.current = false
      userMoved.current = true
    }
    presentationRunning.current = run
    control.autoRotate = s.rotate && s.demoTime === null && !s.presentation
    control.autoRotateSpeed = .26
    if (s.presentation && s.purpose === 'presentation' && s.presentationPlaying) {
      if (s.presentationPlayback === initialPlayback) manual.current = initialPlayback
      const playback = advancePresentation(manual.current, Math.min(delta, .12), s.speed,
        s.promptTokens.length > 0, s.frames.length, !s.active)
      manual.current = playback
      const prior = s.presentationPlayback
      if (playback.stage !== prior.stage || playback.cursor !== prior.cursor || playback.done || playback.waiting !== prior.waiting ||
          playback.elapsed - prior.elapsed > .072) {
        set({ presentationPlayback: playback, presentationPlaying: !playback.done })
      }
    } else {
      manual.current = s.presentationPlayback
    }
    if (s.demoTime !== null && !s.presentation) {
      if (cinematic.current !== s.cameraChange) {
        clock.current = s.demoTime
        report.current = -1
        cinematic.current = s.cameraChange
      }
      if (s.demoPlaying) clock.current = Math.min(demoDuration, clock.current + delta)
      const t = clock.current
      const segment = Math.min(snaps.length - 2, snaps.findIndex((value, index) => index === snaps.length - 1 || value > t) - 1)
      const normalized = (t - snaps[segment]) / (snaps[segment + 1] - snaps[segment])
      const shot = (segment + MathUtils.smoothstep(normalized, 0, 1)) / (snaps.length - 1)
      tour.positions.getPoint(shot, goal.position)
      tour.targets.getPoint(shot, goal.target)
      camera.position.copy(goal.position)
      control.target.copy(goal.target)
      control.update()
      if (t - report.current > .08 || t === 0 || (t >= demoDuration && s.demoPlaying)) {
        report.current = t
        const inspect = Math.floor(blocks / 3)
        const layer = t < 12 ? -1 : t < 24 ? Math.floor((t - 12) / 12 * inspect) : t < 31 ? inspect
          : Math.min(blocks, Math.floor(inspect + (t - 31) / 7 * (blocks - inspect)))
        set({ demoTime: t, demoPlaying: t < demoDuration && s.demoPlaying, playbackLayer: layer,
          layer: Math.max(0, Math.min(blocks - 1, layer)), mode: t >= 25 && t < 30 ? 'Attention' : t >= 35 && t < 39 ? 'Predictions' : 'Network',
          cursor: t < 39 ? 0 : Math.min(s.frames.length - 1, Math.floor((t - 39) * s.frames.length / 5.5)) })
      }
      return
    }
    cinematic.current = null
    if (!s.presentation && s.journeyPlaying && s.mode === 'Token Journey' && s.frames.length) {
      journeyClock.current += delta * s.speed
      if (journeyClock.current > 1.06) {
        journeyClock.current = 0
        if (s.journeyStage < lastJourneyStage) moveJourney(s.journeyStage + 1)
        else set({ journeyPlaying: false })
      }
    } else journeyClock.current = 0
    if (!s.presentation && s.playing && s.frames.length) {
      playclock.current += delta * s.speed
      if (playclock.current > .26) {
        playclock.current = 0
        if (s.playbackLayer < blocks) set({ playbackLayer: s.playbackLayer + 1 })
        else if (s.cursor < s.frames.length - 1) set({ cursor: s.cursor + 1, playbackLayer: -1 })
        else set({ playing: false })
      }
    } else playclock.current = 0

    const explicit = last.current !== s.cameraChange
    if (explicit || (!userMoved.current && s.camera === 'Entire Network' && Math.abs(aspectHistory.current - aspect) > .025)) {
      aspectHistory.current = aspect
      last.current = s.cameraChange
      if (explicit) userMoved.current = false
      const layer = blockPosition(s.layer, blocks)
      const input = inputPosition(blocks), output = outputPosition(blocks)
      const z = Math.min(1.9, Math.max(1, 1.42 / aspect))
      switch (s.camera) {
        case 'Input Embeddings': goal.target.copy(input); goal.position.copy(input).add(V(-4.1, 3.5, 11 * z)); break
        case 'Attention Heads': goal.target.copy(layer); goal.position.copy(layer).add(V(-3.1, 3.1, 10.8 * z)); break
        case 'Inside a Transformer Block':
          goal.target.copy(layer); goal.position.copy(layer).add(V(s.insideBlock || s.mode === 'Token Journey' ? 4 : 3.3, 3.4,
            (s.insideBlock || s.mode === 'Token Journey' ? 19 : 12.2) * z)); break
        case 'Feed-Forward Network': goal.target.copy(layer); goal.position.copy(layer).add(V(3.6, 3.1, 10.1 * z)); break
        case 'Residual Stream': goal.target.copy(layer).add(V(0, -1.6, 0)); goal.position.copy(layer).add(V(2, .3, 10 * z)); break
        case 'Output Prediction': goal.target.copy(output); goal.position.copy(output).add(V(-3.6, 3.5, 12 * z)); break
        default: goal.target.copy(full.target); goal.position.copy(full.position)
      }
      if (!initialized.current) {
        camera.position.copy(goal.position)
        control.target.copy(goal.target)
        initialized.current = true
      }
      moving.current = true
    }
    if (moving.current) {
      const alpha = 1 - Math.exp(-5.3 * delta)
      camera.position.lerp(goal.position, alpha)
      control.target.lerp(goal.target, alpha)
      if (camera.position.distanceToSquared(goal.position) < .0009) moving.current = false
      control.update()
    }
  })

  return <OrbitControls ref={orbit} makeDefault enableDamping dampingFactor={.075} minDistance={2.6} maxDistance={260}
    maxPolarAngle={Math.PI * .61} autoRotate={false} onStart={() => { moving.current = false; userMoved.current = true }} />
}
