import { useMemo, useRef } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import { OrbitControls } from '@react-three/drei'
import { Vector3, MathUtils } from 'three'
import type { OrbitControls as Orbit } from 'three-stdlib'
import { read, set } from '../store'
import { blockPosition, inputPosition, networkHalfWidth, outputPosition } from './geometry'
import { lastJourneyStage } from '../journeyStages'
import { moveJourney } from '../Journey'
import { advancePresentation, initialPlayback } from '../presentationTiming'
import type { PresentationPlayback } from '../presentationTiming'

import { replayAt, replayDuration, replayQuery } from '../inferenceReplay'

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
  const replay = useRef<number | null>(null)
  const origin = useRef({ position: new Vector3(), target: new Vector3() })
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
    const first = blockPosition(0, blocks)
    const fit = Math.max(1, Math.min(1.9, 1.2 / aspect))
    return {
      tokens: { target: input, position: input.clone().add(V(-2, 4, 22 * fit)) },
      embedding: { target: input, position: input.clone().add(V(-2, 3, 16 * fit)) },
      attention: { target: first, position: first.clone().add(V(-3, 4, 16 * fit)) },
      output: { target: output, position: output.clone().add(V(-2, 4, 19 * fit)) },
    }
  }, [blocks, aspect])
  const path = useMemo(() => Array.from({ length: blocks }, (_, i) => blockPosition(i, blocks)), [blocks])
  const travelOffset = useMemo(() => V(0, 6, 24 * Math.max(1, Math.min(1.65, 1.25 / aspect))), [aspect])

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
    control.autoRotate = s.rotate && s.replayTime === null && !s.presentation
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
    control.enabled = s.replayTime === null
    if (s.replayTime !== null && !s.presentation) {
      if (replay.current !== s.cameraChange) {
        clock.current = s.replayTime
        report.current = -1
        replay.current = s.cameraChange
        origin.current.position.copy(camera.position)
        origin.current.target.copy(control.target)
      } else if (s.replayPlaying && delta <= .25) {
        clock.current = Math.min(replayDuration, clock.current + delta * s.replaySpeed)
      }
      const t = clock.current
      const { stage, fraction, layer, cursor } = replayAt(t, blocks, s.frames.length)
      const blend = (from: typeof full, to: typeof full, alpha: number) => {
        const amount = MathUtils.smoothstep(alpha, 0, 1)
        goal.position.lerpVectors(from.position, to.position, amount)
        goal.target.lerpVectors(from.target, to.target, amount)
      }
      if (stage === 0) blend(origin.current, tour.tokens, fraction)
      else if (stage === 1) blend(tour.tokens, tour.embedding, fraction)
      else if (stage === 2) blend(tour.embedding, tour.attention, Math.min(1, fraction * 2))
      else if (stage === 3) {
        const progress = (blocks - 1) * fraction
        const index = Math.floor(progress)
        const a = path[index]
        const b = path[Math.min(index + 1, blocks - 1)]
        goal.target.lerpVectors(a, b, progress - index)
        goal.position.copy(goal.target).add(travelOffset)
        const entry = 1 - MathUtils.smoothstep(fraction, 0, .17)
        goal.target.lerp(tour.attention.target, entry)
        goal.position.lerp(tour.attention.position, entry)
      } else if (stage === 4) {
        const target = path[blocks - 1]
        blend({ target, position: target.clone().add(travelOffset) }, tour.output, Math.min(1, fraction * 2))
      } else blend(tour.output, full, (t - 34) / (replayDuration - 34))
      camera.position.copy(goal.position)
      control.target.copy(goal.target)
      control.update()
      const previous = replayAt(s.replayTime, blocks, s.frames.length)
      if (t - report.current > .04 || stage !== previous.stage || cursor !== previous.cursor || layer !== previous.layer ||
          (t >= replayDuration && s.replayPlaying)) {
        report.current = t
        const first = s.frames[0]
        set({ replayTime: t, replayPlaying: t < replayDuration && s.replayPlaying, layer, cursor,
          playbackLayer: stage < 2 ? -1 : stage === 2 ? 0 : stage === 3 ? layer : stage < 6 ? blocks : -1,
          mode: stage === 2 ? 'Attention' : stage === 4 ? 'Predictions' : 'Network',
          token: stage === 2 && first ? first.offset + replayQuery(first) : -1 })
      }
      return
    }
    replay.current = null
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
