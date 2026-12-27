import { useMemo } from 'react'
import { Box, Maximize, Pause, Play, RotateCcw, Square, X, Type, Orbit, Layers3, ChartNoAxesColumn, MessageSquare, Check, Workflow } from 'lucide-react'
import { Predictions } from './Predictions'
import ResponsePanel from './ResponsePanel'
import { presentationStages } from './presentationTiming'
import { current, focus, set, useStore } from './store'
import { cancel, playPresentation, replayPresentation, resetPresentation, togglePresentation } from './socket'
import { presentationAttention, displayToken } from './data'

const stageIcons = [Type, Box, Orbit, Layers3, ChartNoAxesColumn, MessageSquare]
const pad = (n: number) => String(n).padStart(2, '0')

export default function Presentation({ fullscreen }: { fullscreen: () => void }) {
  const playback = useStore(s => s.presentationPlayback)
  const playing = useStore(s => s.presentationPlaying)
  const active = useStore(s => s.active)
  const frame = useStore(current)
  const first = useStore(s => s.frames[0])
  const frames = useStore(s => s.frames.length)
  const rawTokens = useStore(s => s.userTokens)
  const tokens = useMemo(() => rawTokens.filter(token => displayToken(token)), [rawTokens])
  const prompt = useStore(s => s.settings.prompt)
  const sent = useStore(s => s.capturedSettings?.prompt)
  const status = useStore(s => s.status)
  const connected = useStore(s => s.connection === 'connected')
  const model = useStore(s => s.model)
  const speed = useStore(s => s.speed)
  const concise = useStore(s => s.presentationConcise)
  const started = useStore(s => s.purpose === 'presentation' && (s.presentationPlaying || s.promptTokens.length > 0 || s.frames.length > 0))
  const ready = status === 'ready' && connected
  const stage = presentationStages[playback.stage]
  const processingLayer = Math.min((model?.blocks ?? 1) - 1, Math.floor(playback.fraction * (model?.blocks ?? 1)))
  const title = playback.done ? 'Response complete' : playback.stage === 3 ?
    `Processing layer ${pad(processingLayer + 1)} of ${pad(model?.blocks ?? 1)}` : stage.title
  const preview = first?.position.prompt ?? first?.position.token
  const observedToken = tokens.find(token => token.position === first?.promptEmbeddingPosition)
  const attentionActive = playback.stage === 2
  const evidence = useMemo(() => attentionActive && first ? presentationAttention(first, tokens) : undefined,
    [attentionActive, first, tokens])
  return <section className={`presentation-ui phase-${playback.stage} ${playback.done ? "phase-complete" : ""}`} aria-label="Presentation Mode">
    <header className="presentation-top">
      <div className="presentation-identity">
        <span className="presentation-mark"><Workflow size={17} strokeWidth={1.8} /></span>
        <div><div className="presentation-brand">Neural Network</div>
          <p>{model ? `${model.chat ? 'Qwen 2.5' : 'GPT-2'} · ${model.blocks} blocks` : 'Neural observatory'}</p></div>
      </div>
      <div className="presentation-toolbar">
        <span role="status" className="micro presentation-status"><i className={active ? 'busy' : ''} />
          {active ? 'Live inference' : started && !playback.done ? 'Captured replay' : ready ? 'Ready' : 'Model loading'}</span>
        <button className="icon-button" title="Reset view (0)" onClick={() => focus('Entire Network')}><Box size={17} /></button>
        <button className="icon-button" title="Fullscreen (F)" onClick={fullscreen}><Maximize size={17} /></button>
        <button className="icon-button" title="Exit Presentation Mode (P)" onClick={togglePresentation}><X size={17} /></button>
      </div>
    </header>
    {started && <div className="presentation-stage">
      <div className="micro stage-caption"><i />{playback.done ? "CAPTURE COMPLETE" : !playing ? 'PLAYBACK PAUSED' : playback.waiting ? 'WAITING FOR MODEL DATA' : 'CAPTURED COMPUTATION'}</div>
      <h2>{title}</h2>
      {!playback.done && <p>{stage.message}</p>}
      {playback.stage === 0 && <div className="capture-tokens" aria-label="Prompt tokens">{tokens.slice(0, 10).map((token, i) => (
        <span title={`Token ID ${token.id}`} key={token.position ?? i} style={{ animationDelay: `${i * 85}ms` }}
          data-word-start={/^\s/u.test(token.text)}>{displayToken(token)}</span>
      ))}</div>}
      {playback.stage === 1 && preview && <div className="capture-vectors">
        {observedToken && <span className="vector-token">{displayToken(observedToken)} <small>{preview.size.toLocaleString()} dimensions</small></span>}
        {preview.top.slice(0, 4).map(([i, v]) => <span key={i} className="vector-value"><small>d{i}</small> {v > 0 ? '+' : ''}{v.toFixed(3)}</span>)}
      </div>}
      {evidence !== undefined && first && evidence.key >= 0 && <div className="stage-evidence">
        {displayToken(first.window[evidence.query]) || 'Query'} <span>→</span> {displayToken(first.window[evidence.key]) || 'Key'}
        <strong>{(evidence.strength * 100).toFixed(1)}%</strong><small>Head {pad(evidence.head + 1)}</small>
      </div>}
    </div>}
    {started && playback.stage >= 4 && !playback.done && frame && <aside className="presentation-probabilities" aria-label="Live probabilities">
      <div className="decode-row"><span className="micro">NEXT TOKEN</span><span className="micro">{playback.cursor + 1} / {frames}</span></div>
      <Predictions frame={frame} showIds={false} limit={5} compact />
    </aside>}
    <div className="presentation-bottom">
      {started && playback.stage === 5 && frame && frame.text && <ResponsePanel prompt={sent} text={frame.text}
        label={model?.chat ? 'Assistant response' : 'Completion'} streaming={!playback.done && playing} presentation />}
      {started && <ol className="presentation-progress" aria-label="Processing stages">
        {presentationStages.map((item, i) => {
          const passed = i < playback.stage || playback.done
          const Icon = passed ? Check : stageIcons[i]
          return <li key={item.name} className={passed ? 'past' : i === playback.stage ? 'now' : ''}
            aria-current={i === playback.stage ? 'step' : undefined}
            style={{ '--segment-progress': `${passed ? 100 : i === playback.stage ? playback.fraction * 100 : 0}%` } as import('react').CSSProperties}>
            <i><Icon size={14} strokeWidth={1.7} /></i><span>{item.name}</span>
          </li>
        })}
      </ol>}
      <form className="presentation-composer" onSubmit={e => { e.preventDefault(); playPresentation() }}>
        <div className="presentation-input">
          <label className="micro" htmlFor="presentation-prompt">PROMPT</label>
          <input id="presentation-prompt" value={prompt} onChange={e => set(s => ({ settings: { ...s.settings, prompt: e.target.value } }))}
            placeholder="Ask the model something..." maxLength={16000} disabled={Boolean(active)} />
        </div>
        <button className="primary" type="submit" disabled={!ready || Boolean(active) || !prompt.trim()}>
          <Play size={15} fill="currentColor" /> Play
        </button>
        <button type="button" className="icon-button" title={playing ? 'Pause presentation' : 'Resume presentation'}
          disabled={!started || playback.done} onClick={() => set({ presentationPlaying: !playing })}>{playing ? <Pause size={16} /> : <Play size={15} />}</button>
        <button type="button" className="icon-button" title="Replay captured computation" disabled={!frames} onClick={replayPresentation}><RotateCcw size={16} /></button>
        <button type="button" className="icon-button" title="Reset presentation" onClick={resetPresentation}><X size={16} /></button>
        <button type="button" className="icon-button" title="Stop inference" disabled={!active} onClick={cancel}><Square size={15} /></button>
        <select aria-label="Presentation speed" value={speed} onChange={e => set({ speed: +e.target.value })}>
          {[.5, 1, 1.5, 2].map(value => <option key={value} value={value}>{value}×</option>)}
        </select>
      </form>
      {model?.chat && <label className="micro presentation-concise"><input type="checkbox" checked={concise}
        onChange={e => set({ presentationConcise: e.target.checked })} /> Concise response</label>}
    </div>
  </section>
}
