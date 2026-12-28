import { create } from 'zustand'
import { defaultReplaySpeed } from './inferenceReplay'
import { initialPlayback } from './presentationTiming'
import type { PresentationPlayback } from './presentationTiming'
import { defaults } from './data'
import type { Frame, Model, ModelKey, Region, Settings, Token, Turn } from './data'

export const modes = ['Network', 'Attention', 'Activations', 'Predictions', 'Architecture', 'Token Journey'] as const
export type Mode = typeof modes[number]
export const cameras = ['Entire Network', 'Input Embeddings', 'Attention Heads', 'Inside a Transformer Block', 'Feed-Forward Network', 'Residual Stream', 'Output Prediction'] as const
export type Camera = typeof cameras[number]
export type Quality = 'Auto' | 'Low' | 'Medium' | 'High' | 'Ultra'
export type Purpose = 'presentation' | 'live' | 'compare-a' | 'compare-b'
export type Metrics = { fps: number; ms: number; points: number; lines: number; calls: number; bytes: number; scale: number }
type State = {
  connection: 'connecting' | 'connected' | 'offline'; status: 'loading' | 'ready' | 'error'
  model: Model | null; loadingKey: ModelKey | null; turns: Turn[]; pendingPrompt: string; response: string; error: string; settings: Settings; active: string | null; purpose: Purpose
  capturedSettings: Settings | null; userTokens: Token[]; promptTokens: Token[]; frames: Frame[]; cursor: number; live: boolean; playing: boolean; playbackLayer: number
  journeyStage: number; journeyPlaying: boolean; journeyBehavior: 'live' | 'slow' | 'single'; insideBlock: boolean; blockPart: Region | 'scores' | 'softmax';
  speed: number; mode: Mode; layer: number; head: number; token: number; dimension: number | null; attentionHover: [number, number] | null
  presentation: boolean; presentationPlaying: boolean; presentationPlayback: PresentationPlayback; presentationConcise: boolean;
  camera: Camera; cameraChange: number; quality: Quality; density: number; size: number; bloom: number
  signal: number; labels: boolean; rotate: boolean; clean: boolean; controls: boolean; viewTab: 'camera' | 'appearance' | 'settings'; inspector: boolean
  performance: boolean; metrics: Metrics; replayTime: number | null; replayPlaying: boolean; replaySpeed: number; traceComplete: boolean
  vertical: boolean; compare: [Frame | null, Frame | null]; comparisonOpen: boolean
}
export const useStore = create<State>(() => ({
  connection: 'connecting', status: 'loading', model: null, loadingKey: null, turns: [], pendingPrompt: '', response: '', error: '', settings: defaults, active: null,
  purpose: 'live', capturedSettings: null, userTokens: [], promptTokens: [], frames: [], cursor: 0, live: true, playing: false, playbackLayer: -1,
  journeyStage: 0, journeyPlaying: false, journeyBehavior: 'live', insideBlock: false, blockPart: 'input',
  speed: 1, mode: 'Network', layer: 0, head: 0, token: -1, dimension: null, attentionHover: null, camera: 'Entire Network',
  presentation: false, presentationPlaying: false, presentationPlayback: initialPlayback, presentationConcise: true,
  cameraChange: 0, quality: 'Auto', density: 0.78, size: 1, bloom: 0.55, signal: 1, labels: true, rotate: false,
  clean: false, controls: false, viewTab: 'camera', inspector: false, performance: false,
  metrics: { fps: 0, ms: 0, points: 0, lines: 0, calls: 0, bytes: 0, scale: 1 },
  replayTime: null, replayPlaying: false, replaySpeed: defaultReplaySpeed, traceComplete: false, vertical: false, compare: [null, null], comparisonOpen: false,
}))
export const read = useStore.getState
export const set = useStore.setState
export const current = (s: State) => s.frames[s.presentation && s.purpose === 'presentation' ? s.presentationPlayback.cursor : s.cursor]
export function focus(camera: Camera, layer = read().layer) {
  set(s => ({ camera, layer, cameraChange: s.cameraChange + 1, dimension: null }))
}
export function modeChange(mode: Mode) {
  set({ mode, insideBlock: false, attentionHover: null, inspector: mode !== 'Network', journeyPlaying: false })
  if (mode === 'Attention') focus('Attention Heads')
  else if (mode === 'Predictions') focus('Output Prediction')
  else if (mode === 'Activations') focus('Inside a Transformer Block')
  else focus('Entire Network')
}
export function enterBlock(layer: number) {
  set({ mode: 'Architecture', insideBlock: true, blockPart: 'input', inspector: true })
  focus('Inside a Transformer Block', layer)
}

export function seek(step: number) {
  set(s => ({ live: false, playing: false, journeyPlaying: false, playbackLayer: (s.model?.blocks ?? 12),
    cursor: Math.max(0, Math.min(s.frames.length - 1, step)), token: -1 }))
}

export const canExplore = (s: State) => s.traceComplete && !s.active && !s.presentation && Boolean(s.frames.length)

export function startInference() {
  if (!canExplore(read())) return
  set(s => ({ cursor: 0, mode: 'Network', cameraChange: s.cameraChange + 1, insideBlock: false, controls: false,
    comparisonOpen: false, playbackLayer: -1, replayTime: 0, replayPlaying: true, layer: 0, head: 0, token: -1,
    attentionHover: null, live: false, playing: false, journeyPlaying: false }))
}

export function exitInference() {
  set(s => ({ replayTime: null, replayPlaying: false, playbackLayer: -1, cursor: Math.max(0, s.frames.length - 1),
    live: true, mode: 'Network', clean: false }))
  focus('Entire Network')
}
