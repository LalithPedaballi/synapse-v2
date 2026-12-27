import { useEffect, useState } from 'react'
import { useShallow } from 'zustand/react/shallow'
import {
  AudioLines, Box, Camera, CircleHelp, Clapperboard, Crosshair, Palette,
  Expand, EyeOff, GitCompare, Layers3, Maximize, Pause, Play, RotateCcw, Settings2,
  SkipBack, SkipForward, Square, SlidersHorizontal, Workflow, X,
} from 'lucide-react'
import Scene from './scene/Scene'
import { demoDuration } from './scene/CameraRig'
import Inspector, { Heatmap, Predictions } from './Inspector'
import Presentation from './Presentation'
import ResponsePanel from './ResponsePanel'
import Compare from './Compare'
import ModelSheet from './ModelSheet'
import { baseline, maxGenerated, modelLabels, displayToken } from './data'
import type { ModelKey, Settings } from './data'
import { cameras, current, focus, modeChange, modes, read, seek, set, useStore } from './store'
import type { Quality } from './store'
import { cancel, connect, demoPrompt, generate, newConversation, reset, selectModel, startDemo, togglePresentation } from './socket'
import { capture, screenshot } from './capture'

const example = 'The future of artificial intelligence is'
const short = (value: number) => value.toFixed(1)
const label = (n: number) => String(n).padStart(2, '0')
const fullscreen = () => {
  const operation = document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()
  operation.catch(() => set({ error: 'Fullscreen is unavailable in this browser context.' }))
}

function Header() {
  const mode = useStore(s => s.mode)
  const connection = useStore(s => s.connection)
  const status = useStore(s => s.status)
  const model = useStore(s => s.model)
  const active = useStore(s => s.active)
  const loadingKey = useStore(s => s.loadingKey)
  const title = active ? 'Inferencing' : connection !== 'connected' ? connection : status === 'loading' ? 'Loading model' : status === 'ready' ? 'Model ready' : 'Model error'
  return <header className="topbar">
    <div className="brand"><span className="brand-mark"><Workflow size={19} strokeWidth={1.8} /></span>
      <div><span className="brand-word">Neural Network</span><div className="brand-sub">TRANSFORMER OBSERVATORY</div></div>
    </div>
    <nav className="modes" aria-label="Visualization modes">
      {modes.map(item => <button key={item} aria-pressed={mode === item} className={mode === item ? 'mode-current' : ''} onClick={() => modeChange(item)}>{item}</button>)}
    </nav>
    <div className="top-status">
      <span className="status-live" title={`WebSocket ${connection}`}><i className={connection === 'connected' && status === 'ready' ? 'green' : ''} />{title}</span>
      <select className="model-select" aria-label="Language model" value={loadingKey ?? model?.key ?? ''}
        disabled={Boolean(active) || connection !== 'connected' || status === 'loading'}
        onChange={e => selectModel(e.target.value as ModelKey)}>
        <option value="" disabled>Select checkpoint</option>
        {Object.entries(modelLabels).map(([key, name]) => <option key={key} value={key}>{name}</option>)}
      </select>
      {model && <span className="device">{model.device.toUpperCase()}</span>}
      <button className="presentation-entry" title="Presentation Mode (P)" onClick={togglePresentation}>Present</button>
      <button className="icon-button top-fullscreen" onClick={fullscreen} title="Toggle fullscreen" aria-label="Toggle fullscreen"><Maximize size={16} /></button>
    </div>
  </header>
}

function Settings() {
  const config = useStore(s => s.settings)
  const model = useStore(s => s.model)
  const save = <K extends keyof Settings>(key: K, value: Settings[K]) => set(s => ({ settings: { ...s.settings, [key]: value } }))
  return <div className="settings-box"><div className="micro">DECODING SETTINGS</div><div className="setting-grid">
    <label>Temperature<input type="number" min=".05" max="4" step=".05" value={config.temperature} onChange={e => save('temperature', +e.target.value)} /></label>
    <label>Top-k<input type="number" min="0" max={model?.vocabulary ?? baseline.vocabulary} value={config.top_k} onChange={e => save('top_k', +e.target.value)} /></label>
    <label>Top-p<input type="number" min=".01" max="1" step=".01" value={config.top_p} onChange={e => save('top_p', +e.target.value)} /></label>
    <label>Token limit<input type="number" min="1" max={maxGenerated} value={config.limit} onChange={e => save('limit', +e.target.value)} /></label>
    <label>Repetition penalty<input type="number" min="1" max="2" step=".05" value={config.repetition_penalty} onChange={e => save('repetition_penalty', +e.target.value)} /></label>
    <label>Seed<input type="number" min="0" max="4294967295" value={config.seed} onChange={e => save('seed', +e.target.value)} /></label>
    <label className="check-label"><input type="checkbox" checked={config.greedy} onChange={e => save('greedy', e.target.checked)} />Greedy decoding</label>
  </div><p className="inspect-sub">{model?.chat ? 'Qwen uses its native chat template. The traced context limit is ' + model.traceContext + ' tokens.' : 'GPT-2 continues the prompt as text completion.'}</p></div>
}

function Composer() {
  const [settings, toggle] = useState(false)
  const [history, showHistory] = useState(false)
  const config = useStore(s => s.settings)
  const active = useStore(s => s.active)
  const status = useStore(s => s.status)
  const online = useStore(s => s.connection === 'connected')
  const frame = useStore(current)
  const frames = useStore(s => s.frames)
  const tokens = useStore(s => s.userTokens)
  const sent = useStore(s => s.capturedSettings?.prompt)
  const purpose = useStore(s => s.purpose)
  const captured = useStore(s => s.cursor)
  const token = useStore(s => s.token)
  const demo = useStore(s => s.demoTime)
  const chat = useStore(s => s.model?.chat)
  const turns = useStore(s => s.turns)
  const reply = useStore(s => s.response)
  const running = Boolean(active)
  const response = chat ? reply : frame?.text
  const shown = frame && (demo === null || demo >= 38)
  return <div className="composer-zone">
    {settings && <Settings />}
    {chat && history && <section className="conversation-history" aria-label="Conversation history">
      {turns.length ? turns.map((turn, i) => <div key={i}><span className="micro">{turn.role === 'user' ? 'YOU' : 'ASSISTANT'}</span><p>{turn.content}</p></div>)
        : <p className="inspect-sub">Start a conversation by sending a message.</p>}
    </section>}
    {shown && response && <ResponsePanel text={response} prompt={sent} streaming={running}
      label={purpose === 'demo' ? 'Recorded completion' : chat ? 'Assistant response' : 'Completion'} />}
    {tokens.length > 0 && running && !response && <div className="token-tray" aria-label="Input tokenization">
      {tokens.slice(0, 12).map((item, i) => {
        const slot = item.position ?? i
        return displayToken(item) && <button key={slot} title={`Position ${slot} · token ID ${item.id}`}
          className={slot === token ? 'selected' : ''} onClick={() => set({ token: slot, inspector: true })}>{displayToken(item)}</button>
      })}
    </div>}
    <form className="composer" onSubmit={e => { e.preventDefault(); if (running) cancel(); else generate(config) }}>
      <label htmlFor="prompt" className="micro composer-label"><span /> PROMPT</label>
      <div className="prompt-row">
        <input id="prompt" value={config.prompt} disabled={running && purpose === 'live'} maxLength={16000} placeholder="Ask the model something..."
          onChange={e => set({ settings: { ...config, prompt: e.target.value } })} />
        <button type="button" className="icon-button composer-settings" aria-expanded={settings} onClick={() => { toggle(!settings); showHistory(false) }} title="Generation settings"><SlidersHorizontal size={17} /></button>
        <button className="primary generate" type="submit" disabled={!running && (!online || status !== 'ready' || !config.prompt.trim())}>
          {running ? <Square size={13} fill="currentColor" /> : <Play size={16} fill="currentColor" />}<span>{running ? 'Stop' : 'Play'}</span>
        </button>
      </div>
    </form>
    <div className="composer-meta">{chat ? <div className="chat-actions"><button disabled={running} onClick={newConversation}>New conversation</button>
      <button aria-expanded={history} onClick={() => { showHistory(!history); toggle(false) }}>History ({turns.length / 2})</button></div>
      : <button onClick={() => set({ settings: { ...config, prompt: example } })}>Try an example <span>↗</span></button>}
      <span>{frames.length ? `${captured + 1} / ${frames.length} captured steps` : 'Enter to play'}</span></div>
  </div>
}

function Toolbar() {
  const controls = useStore(s => s.controls)
  const viewTab = useStore(s => s.viewTab)
  const performance = useStore(s => s.performance)
  const inspector = useStore(s => s.inspector)
  const demoPending = useStore(s => s.demoPending)
  const ready = useStore(s => s.status === 'ready' && s.connection === 'connected')
  const active = useStore(s => s.active)
  return <div className="toolbar" aria-label="Viewport tools">
    <button className={'icon-button ' + (controls && viewTab === 'camera' ? 'tool-active' : '')} title="Camera"
      onClick={() => set({ controls: !controls || viewTab !== 'camera', viewTab: 'camera' })}><Camera size={18} /></button>
    <button className={'icon-button ' + (controls && viewTab === 'appearance' ? 'tool-active' : '')} title="Appearance"
      onClick={() => set({ controls: !controls || viewTab !== 'appearance', viewTab: 'appearance' })}><Palette size={18} /></button>
    <button className="icon-button" title="Reset camera (0)" onClick={() => focus('Entire Network')}><Box size={18} /></button>
    <button className={'icon-button ' + (controls && viewTab === 'settings' ? 'tool-active' : '')} title="Viewport controls"
      onClick={() => set({ controls: !controls || viewTab !== 'settings', viewTab: 'settings' })}><Settings2 size={18} /></button>
    <button className={'icon-button ' + (inspector ? 'tool-active' : '')} title="Toggle inspector" onClick={() => set({ inspector: !inspector })}><Crosshair size={17} /></button>
    <span />
    <button className="icon-button" title="Compare prompts" onClick={() => set({ comparisonOpen: true })}><GitCompare size={16} /></button>
    <button className="icon-button" title="Cinematic demo (D)" disabled={demoPending || !!active || (!ready && read().purpose !== 'demo')} onClick={startDemo}><Clapperboard size={16} /></button>
    <button className={'icon-button ' + (performance ? 'tool-active' : '')} title="Performance inspector" onClick={() => set({ performance: !performance })}><AudioLines size={16} /></button>
  </div>
}

function ViewOptions() {
  const visibility = useStore(s => s.controls)
  const tab = useStore(s => s.viewTab)
  const settings = useStore(useShallow(s => ({
    camera: s.camera, quality: s.quality, density: s.density, size: s.size, bloom: s.bloom, signal: s.signal,
    labels: s.labels, rotate: s.rotate, vertical: s.vertical,
  })))
  if (!visibility) return null
  return <section className="view-controls"><div className="micro">{tab.toUpperCase()}</div>
    {tab === 'camera' && <label className="field-label">Camera<select value={settings.camera} onChange={e => {
      const camera = e.target.value as typeof settings.camera
      if (camera === 'Cinematic Flythrough') startDemo()
      else focus(camera)
    }}>{cameras.map(camera => <option key={camera}>{camera}</option>)}</select></label>}
    {tab === 'settings' && <label className="field-label">Quality<select value={settings.quality} onChange={e => set({ quality: e.target.value as Quality })}>{['Auto', 'Low', 'Medium', 'High', 'Ultra'].map(q => <option key={q}>{q}</option>)}</select></label>}
    {tab === 'appearance' && ([
      ['density', 'Connections', 0, 1], ['size', 'Neuron size', .45, 1.8],
      ['bloom', 'Bloom', 0, 1.4], ['signal', 'Signal speed', .2, 2.5],
    ] as const).map(([key, title, min, max]) => <label className="field-label slider" key={key}>{title}<input aria-label={title} type="range" min={min} max={max} step=".01" value={settings[key]} onChange={e => set({ [key]: +e.target.value })} /></label>)}
    {tab === 'settings' && <label className="check-label"><input type="checkbox" checked={settings.labels} onChange={e => set({ labels: e.target.checked })} /> Spatial labels</label>}
    {tab === 'camera' && <label className="check-label"><input type="checkbox" checked={settings.rotate} onChange={e => set({ rotate: e.target.checked })} /> Auto orbit</label>}
    {tab === 'settings' && <label className="check-label"><input type="checkbox" checked={settings.vertical} onChange={e => set({ vertical: e.target.checked })} /> Vertical presentation</label>}
  </section>
}

function Timeline() {
  const frames = useStore(s => s.frames)
  const playing = useStore(s => s.playing)
  const stage = useStore(s => s.playbackLayer)
  const model = useStore(s => s.model)
  const live = useStore(s => s.live)
  const cursor = useStore(s => s.cursor)
  const speed = useStore(s => s.speed)
  const active = useStore(s => s.active)
  const purpose = useStore(s => s.purpose)
  const blocks = model?.blocks ?? baseline.blocks
  const step = stage < 0 ? 'Embedding' : stage >= blocks ? 'Output' : `Block ${label(stage + 1)}`
  const count = frames.length
  if (!count) return null
  const toggle = () => set(s => ({ playing: !s.playing, live: false, playbackLayer: s.live ? -1 : s.playbackLayer >= blocks && s.cursor === count - 1 ? -1 : s.playbackLayer }))
  return <div className="timeline">
    <div className="timeline-label"><Layers3 size={14} /><span>{live ? 'LIVE VIEW' : 'RECORDED TRACE'}</span></div>
    <div className="play-controls">
      <button className="icon-button" title="Reset trace" disabled={!count || Boolean(active)} onClick={reset}><RotateCcw size={13} /></button>
      <button className="icon-button" title="Previous captured step" disabled={!count || cursor === 0} onClick={() => seek(cursor - 1)}><SkipBack size={13} /></button>
      <button className="icon-button" title={playing ? 'Pause playback' : 'Play recorded trace'} disabled={!count || purpose === 'demo' && Boolean(active)} onClick={toggle}>{playing ? <Pause size={14} /> : <Play size={14} />}</button>
      <button className="icon-button" title="Next captured step" disabled={!count || cursor >= count - 1} onClick={() => seek(cursor + 1)}><SkipForward size={13} /></button>
      <button className="icon-button" title="Stop playback" disabled={!count || live} onClick={() => set({ cursor: 0, playbackLayer: -1, playing: false })}><Square size={12} /></button>
    </div>
    <input className="seek" aria-label="Captured step" type="range" min={0} max={Math.max(1, count - 1)} value={cursor} disabled={count < 2} onChange={e => seek(+e.target.value)} />
    <select aria-label="Playback speed" value={speed} onChange={e => set({ speed: +e.target.value })}>{[.25, .5, 1, 1.5, 2, 4].map(rate => <option key={rate} value={rate}>{rate}×</option>)}</select>
    {!live ? <button className="text-button" title="Return to live view" onClick={() => set({ live: true, playing: false, cursor: Math.max(0, count - 1) })}>Live</button> : <span className="micro dim">STEP {label(count)}</span>}
    {!live && <span className="micro dim timeline-stage">{step}</span>}
  </div>
}

function Telemetry() {
  const model = useStore(s => s.model)
  const frames = useStore(s => s.frames)
  const frame = useStore(current)
  const metrics = useStore(s => s.metrics)
  const open = useStore(s => s.performance)
  const rate = frames.at(-1)?.tokensPerSecond
  return <>
    {open && <section className="perf-popover"><div className="micro">RENDER PERFORMANCE</div>
      <dl>{([
        ['Frame interval', `${short(metrics.ms)} ms`], ['Draw calls', metrics.calls], ['Points drawn', metrics.points.toLocaleString()],
        ['Line segments', metrics.lines.toLocaleString()], ['Socket throughput', `${short(metrics.bytes / 1024)} KiB/s`],
        ['Pixel ratio', metrics.scale], ['Model weights', model ? `${(model.weightBytes / 2 ** 30).toFixed(2)} GiB` : '—'],
        ['Peak backend RSS', model ? `${(model.memory.peakRss / 2 ** 30).toFixed(2)} GiB` : '—'],
        ['Accelerator tensors', model?.memory.acceleratorAllocated != null ? `${(model.memory.acceleratorAllocated / 2 ** 30).toFixed(2)} GiB` : '—'], ['Device memory', (navigator as Navigator & { deviceMemory?: number }).deviceMemory ? `≈ ${(navigator as Navigator & { deviceMemory?: number }).deviceMemory} GB` : 'Unavailable'],
      ] as const).map(([key, value]) => <div key={key}><dt>{key}</dt><dd>{value}</dd></div>)}</dl>
    </section>}
    <footer className={`telemetry ${open ? "telemetry-open" : "telemetry-quiet"}`}><div><i /><span>PARAMETERS</span><strong>{model?.parameters.toLocaleString() ?? '—'}</strong></div>
      <div><span>GENERATED</span><strong>{frames.length}</strong></div><div><span>INFERENCE</span><strong>{frame ? `${short(frame.latency)} ms` : '—'}</strong></div>
      <div><span>DECODE RATE</span><strong>{rate ? `${short(rate)} tok/s` : '—'}</strong></div>
      <div className="fps"><span>RENDER</span><strong>{metrics.fps || '—'} FPS</strong></div>
      <button className="icon-button" aria-label="Keyboard shortcuts" title="1–6 Modes · 0 Reset camera · D Demo · H Presentation · F Fullscreen · Space Playback"><CircleHelp size={15} /></button>
    </footer>
  </>
}

function Demo({ recording, changeRecording }: { recording: boolean; changeRecording: (value: boolean) => void }) {
  const time = useStore(s => s.demoTime)
  const pending = useStore(s => s.demoPending)
  const playing = useStore(s => s.demoPlaying)
  const clean = useStore(s => s.clean)
  const frame = useStore(current)
  const model = useStore(s => s.model)
  const prompt = useStore(s => s.capturedSettings?.prompt)
  const finalReply = useStore(s => s.frames.at(-1)?.text)
  const [captureAvailable] = useState(() => Boolean(typeof navigator.mediaDevices?.getDisplayMedia === "function" && typeof MediaRecorder !== 'undefined'))
  if (pending) return <div className="demo-pending"><Clapperboard size={18} /> Capturing {model?.label ?? "model"} inference for the demo…</div>
  if (time === null) return null
  const caption = time < 5 ? `Inside ${model?.label ?? 'the transformer'}` : time < 10 ? 'Tokenization' : time < 16 ? 'Token & position embeddings' : time < 24 ? 'The residual stream' : time < 30 ? 'Causal self-attention' : time < 35 ? 'Feed-forward activation' : time < 39 ? 'Next-token distribution' : 'Autoregressive generation'
  return <div className="demo-overlay">
    <div className="demo-caption"><span className="micro"><i /> RECORDED INFERENCE · {label(Math.floor(time))} / {demoDuration}s</span><h2>{time > 42.5 ? 'SYNAPSE V2' : caption}</h2>
      {time > 42.5 ? <><p>Inside a {model && model.parameters >= 1e9 ? `${(model.parameters / 1e9).toFixed(2)}B` : `${Math.round((model?.parameters ?? 0) / 1e6)}M`} parameter transformer</p>
        <div className="film-credit">Visualization by <strong>Sri Lalith Reddy</strong> <span>· © 2026</span></div></>
        : time >= 39 ? <p>{finalReply}</p> : time >= 5 && time < 10 ? <p>{prompt ?? demoPrompt}</p> : null}</div>
    {frame && time >= 25 && time < 30 && <section className="demo-data"><div className="micro">BLOCK {label(Math.floor(frame.layers.length / 3) + 1)} · HEAD 01</div><Heatmap frame={frame} layer={Math.floor(frame.layers.length / 3)} head={0} compact /></section>}
    {frame && time >= 35 && time < 39 && <section className="demo-data"><Predictions frame={frame} showIds={false} limit={5} /></section>}
    {!clean && <div className="demo-controls">
      <button className="icon-button" title={playing ? 'Pause demo' : 'Resume demo'} onClick={() => time >= demoDuration ? startDemo() : set({ demoPlaying: !playing })}>{playing ? <Pause size={16} /> : <Play size={16} />}</button>
      <button className="icon-button" title="Restart demo" onClick={startDemo}><RotateCcw size={16} /></button>
      <button className="icon-button" title="Hide interface (H)" onClick={() => set({ clean: true })}><EyeOff size={16} /></button>
      <button className="icon-button" title="Fullscreen" onClick={fullscreen}><Expand size={16} /></button>
      <button className="icon-button" title="Save scene screenshot" onClick={screenshot}><Camera size={16} /></button>
      {captureAvailable && <button className="icon-button" title={recording ? 'Stop video recording' : 'Record browser tab'} onClick={() => {
        void capture(changeRecording).catch(error => set({ error: error.message }))
      }}><Clapperboard size={16} color={recording ? '#fb938c' : undefined} /></button>}
      <button className="icon-button" title="Exit demo" onClick={exitDemo}><X size={16} /></button>
    </div>}
  </div>
}

function exitDemo() {
  set({ demoTime: null, demoPlaying: false, playbackLayer: -1, live: true, mode: 'Network', clean: false, inspector: false })
  focus('Entire Network')
}

export default function App() {
  const inspector = useStore(s => s.inspector)
  const presentation = useStore(s => s.presentation)
  const clean = useStore(s => s.clean)
  const demo = useStore(s => s.demoTime !== null)
  const vertical = useStore(s => s.vertical)
  const connection = useStore(s => s.connection)
  const error = useStore(s => s.error)
  const model = useStore(s => s.model)
  const mode = useStore(s => s.mode)
  const [recording, changeRecording] = useState(false)
  useEffect(() => {
    connect()
    if (window.innerWidth <= 690) set({ inspector: false })
    const keyboard = (event: KeyboardEvent) => {
      if (document.querySelector('dialog[open]')) return
      if (event.target instanceof HTMLElement && (['INPUT', 'TEXTAREA', 'SELECT'].includes(event.target.tagName) || event.target.isContentEditable)) return
      if (event.metaKey || event.ctrlKey || event.altKey) return
      const key = event.key.toLowerCase()
      if (key >= '1' && key <= '6') modeChange(modes[Number(key) - 1])
      else if (key === '0') focus('Entire Network')
      else if (key === 'p') togglePresentation()
      else if (key === 'd') startDemo()
      else if (key === 'f') fullscreen()
      else if (key === 'h' && !read().presentation) set(s => ({ clean: !s.clean }))
      else if (key === 'escape') {
        if (read().presentation) togglePresentation()
        else if (read().comparisonOpen) set({ comparisonOpen: false })
        else if (read().demoTime !== null) exitDemo()
        else if (read().clean) set({ clean: false })
      } else if (key === ' ' && event.target instanceof HTMLElement && event.target.tagName !== 'BUTTON') {
        event.preventDefault()
        if (read().presentation && read().purpose === 'presentation' && !read().presentationPlayback.done) {
          set(s => ({ presentationPlaying: !s.presentationPlaying }))
        } else if (read().demoTime !== null) {
          if (read().demoTime === demoDuration) startDemo()
          else set(s => ({ demoPlaying: !s.demoPlaying }))
        } else if (read().frames.length && read().mode === 'Token Journey') set(s => ({ live: false, journeyBehavior: 'slow', journeyPlaying: !s.journeyPlaying }))
        else if (read().frames.length) set(s => ({ live: false, playing: !s.playing }))
      }
    }
    window.addEventListener('keydown', keyboard)
    return () => window.removeEventListener('keydown', keyboard)
  }, [])

  const research = !clean && !demo && !presentation

  return <main className={['app', clean && 'clean', demo && 'cinematic', vertical && !presentation && 'vertical',
    presentation && 'presentation-mode', research && 'studio'].filter(Boolean).join(' ')}>
    {research && <Header />}
    <div className="viewport">
      <div className="workspace-main">
        <div className="scene-shell"><Scene /></div>
        {research && <>
          <div className="viewport-caption">
            <span className="viewport-kicker"><i /> 3D VIEWPORT</span>
            <h1>{mode === 'Network' ? 'Transformer network' : mode}</h1>
            <span>{model?.blocks ?? baseline.blocks} layers <i /> {model?.heads ?? baseline.heads} heads per layer</span>
          </div>
          <Toolbar /><ViewOptions />
          <div className="viewport-key">
            <div className="signal-key" aria-label="Signal legend">
              <span><i className="legend-cyan" />Residual stream</span>
              <span><i className="legend-purple" />Attention</span>
              <span><i className="legend-blue" />Feed-forward</span>
              <span><i className="legend-gold" />Output</span>
            </div>
            <span className="viewport-gesture">Drag to orbit <b>·</b> Scroll to zoom</span>
          </div>
        </>}
      </div>
      {research && <>
        <div className={'workspace-rail' + (inspector ? ' rail-open' : '')}>
          <Inspector />
          {!inspector && <ModelSheet />}
        </div>
        <div className="workspace-deck"><Composer /><Timeline /></div>
        <Compare />
        {connection === 'offline' && !error && <div className="notice" role="status">Backend disconnected · retrying connection</div>}
      </>}
      {presentation && <Presentation fullscreen={fullscreen} />}
      <Demo recording={recording} changeRecording={changeRecording} />
      {!clean && error && <div className="notice" role="alert"><span>{error}</span><button className="icon-button" title="Dismiss error" onClick={() => set({ error: '' })}><X size={14} /></button></div>}
      {clean && !demo && <button className="exit-clean icon-button" title="Exit presentation (H)" onClick={() => set({ clean: false })}><EyeOff size={15} /></button>}
    </div>
    {research && <Telemetry />}
  </main>
}
