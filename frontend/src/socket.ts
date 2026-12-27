import { archiveFrame, chatDefaults, defaults, detailedTraceLimit } from './data'
import type { Event, Frame, Model, ModelKey, Settings, Token, Turn } from './data'
import { focus, read, set } from './store'
import type { Purpose } from './store'
import { initialPlayback } from './presentationTiming'
import { lastJourneyStage } from './journeyStages'

let socket: WebSocket | undefined
let retry: ReturnType<typeof setTimeout> | undefined
let attempts = 0
let bytes = 0
let lastMetric = 0
let continuation: (() => void) | undefined
let completedTrace: Frame | undefined
let resetPending: string | null = null
let desiredModel: ModelKey | null = null

function appendTurn() {
  const s = read()
  if (!s.model?.chat || s.purpose !== 'live' || !s.pendingPrompt || !s.response.trim()) return
  const turns: Turn[] = [
    ...s.turns, { role: 'user', content: s.pendingPrompt }, { role: 'assistant', content: s.response.trim() },
  ]
  set({ turns: turns.slice(-24), pendingPrompt: '' })
}

export function connect() {
  window.clearTimeout(retry)
  if (socket && socket.readyState < WebSocket.CLOSING) return
  set({ connection: 'connecting', status: 'loading' })
  const url = new URL('/ws', window.location.href)
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
  const connection = new WebSocket(url)
  socket = connection
  let session: string | undefined
  let sequence = 0
  connection.onopen = () => {
    attempts = 0
    set({ connection: 'connected', error: '' })
  }
  connection.onmessage = ({ data }) => {
    const message = JSON.parse(data as string) as Event
    if (message.v !== 1 || (session && session !== message.session) || message.sequence <= sequence) return
    session = message.session
    sequence = message.sequence
    bytes += (data as string).length
    const now = performance.now()
    if (now - lastMetric > 700) {
      const rate = bytes / ((now - lastMetric) / 1000)
      set(s => ({ metrics: { ...s.metrics, bytes: rate } }))
      bytes = 0
      lastMetric = now
    }
    if (message.event === 'model_loading') {
      const { key } = message.data as { key: ModelKey | null }
      set({ status: 'loading', loadingKey: key ?? desiredModel })
    }
    if (message.event === 'model_ready') {
      const model = message.data as Model
      if (desiredModel && desiredModel !== model.key) {
        connection.send(JSON.stringify({ action: 'select_model', model: desiredModel }))
        return
      }
      const changed = read().model?.key !== model.key
      desiredModel = model.key
      set(s => ({ status: 'ready', model, loadingKey: null, ...(changed ? {
        settings: { ...(model.chat ? chatDefaults : defaults), prompt: s.settings.prompt },
        layer: 0, head: 0, insideBlock: false, compare: [null, null], error: '',
      } : {}) }))
      if (changed) focus('Entire Network')
    }
    if (message.event === 'error') {
      if (message.generation && message.generation !== read().active) return
      const error = message.data as { scope: string; message: string }
      continuation = undefined
      if (error.scope === 'switch') {
        desiredModel = null
        set({ status: 'error', error: error.message })
        return
      }
      if (error.scope === 'model') desiredModel = null
      appendTurn()
      set({ error: error.scope === 'model' ? `${error.message} Select a checkpoint to retry.` : error.message, active: null,
        demoPending: false, presentationPlaying: false, status: error.scope === 'model' ? 'error' : read().status, loadingKey: null })
      return
    }
    if (!message.generation || message.generation !== read().active) return
    if (message.generation === resetPending && !['generation_completed', 'generation_cancelled'].includes(message.event)) return
    if (message.event === 'tokens_created' && !read().purpose.startsWith('compare')) {
      set({ promptTokens: message.data as Token[] })
    }
    if (message.event === 'prompt_tokens' && !read().purpose.startsWith('compare')) set({ userTokens: message.data as Token[] })
    if (message.event === 'token_step') {
      const frame = message.data as Frame
      if (frame.modelKey !== read().model?.key) return
      if (read().purpose.startsWith('compare')) {
        set(s => ({ compare: s.purpose === 'compare-a' ? [frame, s.compare[1]] : [s.compare[0], frame] }))
      } else {
        set(s => {
          if (message.step !== s.frames.length) return {}
          const frames = [...s.frames, frame]
          const archive = frames.length - detailedTraceLimit - 1
          if (archive > 0) frames[archive] = archiveFrame(frames[archive])
          return { frames, response: frame.text, cursor: s.live ? frames.length - 1 : s.cursor,
            ...(s.live ? { token: -1, journeyStage: lastJourneyStage } : {}),
            model: s.model && { ...s.model, device: frame.device, memory: frame.memory } }
        })
      }
    }
    if (message.event === 'generation_completed' || message.event === 'generation_cancelled') {
      if (resetPending === message.generation) resetPending = null
      const completed = message.event === 'generation_completed'
      if (!read().purpose.startsWith('compare')) completedTrace = completed ? read().frames[0] : undefined
      appendTurn()
      set({ active: null, demoPending: false })
      if (completed && read().purpose === 'demo' && read().frames.length) startDemo()
      const then = continuation
      continuation = undefined
      if (completed) then?.()
    }
  }
  connection.onclose = () => {
    if (connection !== socket) return
    continuation = undefined
    const active = read().active
    appendTurn()
    set({ connection: 'offline', active: null, demoPending: false,
      error: active ? 'Connection lost during inference. Captured steps are still available.' : '' })
    retry = setTimeout(connect, Math.min(750 * 2 ** attempts++, 8000))
  }
}

export function selectModel(key: ModelKey) {
  if (socket?.readyState !== WebSocket.OPEN || read().active || read().status === 'loading') return
  if (read().status === 'ready' && read().model?.key === key) return
  reset()
  desiredModel = key
  set({ status: 'loading', loadingKey: key, model: null, layer: 0, head: 0, insideBlock: false,
    mode: 'Network', compare: [null, null], comparisonOpen: false })
  socket.send(JSON.stringify({ action: 'select_model', model: key }))
}

export function generate(settings: Settings, purpose: Purpose = 'live') {
  const s = read()
  if (socket?.readyState !== WebSocket.OPEN || s.status !== 'ready' || s.active || !s.model) return false
  if (!settings.prompt.trim()) {
    set({ error: 'Enter a prompt to start inference.' })
    return false
  }
  const generation = crypto.randomUUID()
  const comparison = purpose.startsWith('compare')
  const chat = s.model.chat && purpose === 'live'
  set({ active: generation, purpose, error: '', ...(comparison ? {} : {
    presentationPlayback: initialPlayback, presentationPlaying: purpose === 'presentation',
    capturedSettings: { ...settings }, response: '', pendingPrompt: settings.prompt,
    settings: chat ? { ...settings, prompt: '' } : s.settings,
    frames: [], cursor: 0, promptTokens: [], userTokens: [], live: purpose === 'live' && s.journeyBehavior === 'live',
    playing: false, token: -1, journeyStage: 0, journeyPlaying: false,
    demoTime: null, demoPending: purpose === 'demo', playbackLayer: -1,
  }) })
  socket.send(JSON.stringify({ action: 'generate', generation, model: s.model.key, settings: { ...settings,
    history: chat ? s.turns : [] } }))
  return true
}

export function cancel() {
  continuation = undefined
  const generation = read().active
  if (generation && socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({ action: 'cancel', generation }))
}

export function comparePrompts(a: string, b: string) {
  if (!a.trim() || !b.trim() || read().active) return
  set({ compare: [null, null] })
  const settings = { ...read().settings, limit: 1 }
  if (generate({ ...settings, prompt: a }, 'compare-a')) continuation = () => { generate({ ...settings, prompt: b }, 'compare-b') }
}

export const demoPrompt = 'The future of artificial intelligence is'
export const chatDemoPrompt = 'In two short sentences, explain why artificial intelligence matters.'
export function startDemo() {
  const s = read()
  if (s.active || !s.model || s.presentation) return
  // Replay the user's actual completed trace without requesting a second answer.
  if (!s.frames.length || s.frames[0] !== completedTrace || s.frames[0].modelKey !== s.model.key) {
    generate({ ...s.settings, prompt: s.model.chat ? chatDemoPrompt : demoPrompt, limit: s.model.chat ? 56 : 14, greedy: true }, 'demo')
    return
  }
  set(state => ({ cursor: 0, mode: 'Network', camera: 'Cinematic Flythrough', cameraChange: state.cameraChange + 1,
    insideBlock: false, inspector: false, controls: false, comparisonOpen: false, playbackLayer: -1, demoTime: 0, head: 0,
    demoPlaying: true, token: -1, live: false, playing: false, journeyPlaying: false }))
}

export function reset() {
  if (read().active) return
  continuation = undefined
  completedTrace = undefined
  set({ frames: [], promptTokens: [], userTokens: [], cursor: 0, token: -1, demoTime: null, demoPlaying: false,
    demoPending: false, presentationPlaying: false, presentationPlayback: initialPlayback, live: true, playing: false, journeyPlaying: false, journeyStage: 0,
    playbackLayer: -1, pendingPrompt: '', response: '', error: '' })
}

export function newConversation() {
  if (read().active) return
  reset()
  set(s => ({ turns: [], settings: { ...s.settings, prompt: '' } }))
}

export function togglePresentation() {
  const s = read()
  if (s.demoTime !== null) return
  set({ presentation: !s.presentation, controls: false, comparisonOpen: false,
    rotate: false, clean: false, insideBlock: false })
}

export function playPresentation() {
  const s = read()
  if (!s.presentation || s.active || !s.settings.prompt.trim()) return
  generate({ ...s.settings, concise: !!s.model?.chat && s.presentationConcise }, 'presentation')
}

export function replayPresentation() {
  if (read().purpose !== 'presentation' || !read().frames.length) return
  set({ presentationPlayback: initialPlayback, presentationPlaying: true })
}

export function resetPresentation() {
  const active = read().active
  if (active) {
    cancel()
    // Suppress in-flight events immediately. The server still owns the cancellation.
    set({ presentationPlaying: false, presentationPlayback: initialPlayback, pendingPrompt: '', response: '',
      frames: [], promptTokens: [], userTokens: [], settings: { ...read().settings, prompt: '' } })
    resetPending = active
  } else {
    reset()
    set(s => ({ settings: { ...s.settings, prompt: '' } }))
  }
}
