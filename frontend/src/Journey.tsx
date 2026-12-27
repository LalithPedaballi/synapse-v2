import { ChevronLeft, ChevronRight, Pause, Play, RotateCcw } from 'lucide-react'
import { attentionAt, tokenLabel, unpack } from './data'
import type { Frame } from './data'
import { journeyStages, lastJourneyStage, stageProfile } from './journeyStages'
import { current, focus, read, seek, set, useStore } from './store'
import { Predictions } from './Predictions'

export function moveJourney(index: number) {
  const s = read()
  const stage = Math.max(0, Math.min(lastJourneyStage, index))
  const entry = journeyStages(s.model?.key)[stage]
  set({ journeyStage: stage, live: false })
  if (entry.region === 'tokens' || entry.region === 'embedding' || entry.region === 'position') focus('Input Embeddings')
  else if (entry.region === 'remaining' || entry.region === 'feedback') focus('Entire Network')
  else if (['normalized', 'vocabulary', 'selection'].includes(entry.region)) focus('Output Prediction')
  else focus('Inside a Transformer Block')
}

function Values({ frame, index, layer, head }: { frame: Frame; index: number; layer: number; head: number }) {
  const model = useStore(s => s.model)
  const stage = journeyStages(frame.modelKey)[index]
  const profile = stageProfile(stage, frame, layer)
  const data = frame.layers[layer]
  if (stage.region === 'q') return <div className="journey-values">{(['q', 'k', 'v'] as const).map(name => {
    const vector = data[name]
    const heads = name === 'q' ? model?.heads : model?.kvHeads
    return <div key={name}><span>{name.toUpperCase()} · [{heads ?? 'H'}, {model?.headWidth ?? vector.size}]</span><strong>RMS {vector.rms.toFixed(3)}</strong></div>
  })}</div>
  if (stage.region === 'scores' || stage.region === 'softmax') {
    const window = frame.window.length
    const values = stage.region === 'scores' ? unpack(data.scores).slice(head * window, (head + 1) * window)
      : attentionAt(frame, layer, head).slice(-window)
    return <div className="journey-values">
      <div><span>Head {head + 1} · last {window} of {frame.contextLength} keys</span><strong>{data.headEntropy[head].toFixed(3)} nat</strong></div>
      {[...values].map((value, i) => ({ value, i })).sort((a, b) => b.value - a.value).slice(0, 5).map(({ value, i }) =>
        <div key={i}><span>{i + frame.offset} · {tokenLabel(frame.window[i])}</span><strong>{stage.region === 'scores' ? value.toFixed(3) : (value * 100).toFixed(2) + '%'}</strong></div>)}
    </div>
  }
  if (stage.region === 'vocabulary') return <>
    <div className="micro subtle">[{model?.vocabulary.toLocaleString()} VOCABULARY IDS]</div>
    <Predictions frame={frame} limit={5} />
  </>
  if (stage.region === 'selection' || stage.region === 'feedback') return <div className="journey-values">
    <div><span>SELECTED ID</span><strong>{frame.selected.id} · {tokenLabel(frame.selected)}</strong></div>
    <div><span>NEXT CONTEXT</span><strong>[{frame.contextLength + 1} positions]</strong></div>
  </div>
  if (profile) return <div className="journey-values">
    <div><span>TENSOR</span><strong>[{profile.size.toLocaleString()}]</strong></div>
    {stage.region === 'position' && <div><span>POSITION INDEX</span><strong>{frame.contextLength - 1}</strong></div>}
    <div><span>RMS</span><strong>{profile.rms.toFixed(3)}</strong></div>
    <div><span>MIN / MAX</span><strong>{profile.min.toFixed(3)} / {profile.max.toFixed(3)}</strong></div>
    {profile.top.slice(0, 3).map(([dim, value]) => <div key={dim}><span>CHANNEL {dim}</span><strong>{value.toFixed(4)}</strong></div>)}
  </div>
  return <div className="history">{frame.window.map((token, i) => <span key={i} title={`ID ${token.id}`}>{frame.offset + i} {tokenLabel(token)}</span>)}</div>
}

export default function Journey() {
  const frame = useStore(current)
  const frames = useStore(s => s.frames)
  const cursor = useStore(s => s.cursor)
  const stage = useStore(s => s.journeyStage)
  const playing = useStore(s => s.journeyPlaying)
  const behavior = useStore(s => s.journeyBehavior)
  const model = useStore(s => s.model)
  const layer = useStore(s => s.layer)
  const speed = useStore(s => s.speed)
  const head = useStore(s => s.head)
  const prompt = useStore(s => s.capturedSettings?.prompt)
  const stages = journeyStages(model?.key)
  const item = stages[stage]
  function play() {
    if (!frame) return
    if (playing) set({ journeyPlaying: false })
    else {
      if (stage === lastJourneyStage) moveJourney(0)
      set({ journeyBehavior: 'slow', journeyPlaying: true, live: false, playing: false })
    }
  }
  return <>
    <div className="inspect-kicker micro">{behavior === 'live' ? 'LIVE CAPTURE' : 'EDUCATIONAL REPLAY'}</div>
    <h2>Token Journey</h2>
    <div className="journey-mode" aria-label="Journey playback mode">
      {(['live', 'slow', 'single'] as const).map(value => <button key={value} aria-pressed={behavior === value} onClick={() => {
        if (value === 'live') set({ journeyBehavior: value, journeyPlaying: false, live: true,
          cursor: Math.max(0, frames.length - 1), journeyStage: frame ? lastJourneyStage : 0 })
        else {
          set({ journeyBehavior: value, journeyPlaying: value === 'slow' && !!frame, live: false, playing: false })
          moveJourney(stage === lastJourneyStage ? 0 : stage)
        }
      }}>{value === 'live' ? 'Live' : value === 'slow' ? 'Slow motion' : 'Single step'}</button>)}
    </div>
    {frame ? <>
      <label className="field-label">Generated token
        <select aria-label="Journey generated token" value={cursor} onChange={e => {
          seek(+e.target.value); set({ journeyBehavior: 'single' }); moveJourney(0)
        }}>{frames.map((step, i) => <option value={i} key={i}>{i + 1} · {tokenLabel(step.selected)}</option>)}</select>
      </label>
      <div className="journey-stepper">
        <button className="icon-button" title="Previous computation stage" disabled={!stage} onClick={() => { set({ journeyBehavior: 'single', journeyPlaying: false }); moveJourney(stage - 1) }}><ChevronLeft size={16} /></button>
        <button className="icon-button" title={playing ? 'Pause Journey' : 'Play Journey'} onClick={play}>{playing ? <Pause size={15} /> : <Play size={15} />}</button>
        <button className="icon-button" title="Next computation stage" disabled={stage === lastJourneyStage} onClick={() => { set({ journeyBehavior: 'single', journeyPlaying: false }); moveJourney(stage + 1) }}><ChevronRight size={16} /></button>
        <button className="icon-button" title="Replay generated token" onClick={() => { moveJourney(0); set({ journeyBehavior: 'slow', journeyPlaying: true }) }}><RotateCcw size={14} /></button>
        <select aria-label="Journey playback speed" value={speed} onChange={e => set({ speed: +e.target.value })}>{[.25, .5, 1, 1.5, 2, 4].map(rate => <option key={rate} value={rate}>{rate}×</option>)}</select>
      </div>
      <label className="field-label">Computation stage
        <select aria-label="Computation stage" value={stage} onChange={e => { set({ journeyBehavior: 'single', journeyPlaying: false }); moveJourney(+e.target.value) }}>
          {stages.map((entry, i) => <option key={entry.title} value={i}>{i + 1} · {entry.title}</option>)}
        </select>
      </label>
      <label className="field-label">Inspect block<select aria-label="Journey block" value={layer} onChange={e => {
        set({ layer: +e.target.value }); moveJourney(read().journeyStage)
      }}>{frame.layers.map((_, i) => <option key={i} value={i}>{i + 1}</option>)}</select></label>
      <div className="inspect-section journey-current"><div className="micro subtle">STAGE {stage + 1} / {stages.length}</div>
        <h3>{item.title}</h3><p className="inspect-sub">{item.text}</p>
        {stage === 0 && <p className="journey-prompt">{prompt}</p>}
      </div>
      <Values frame={frame} index={stage} layer={layer} head={head} />
      {frame.archived && <p className="inspect-sub">Archived token · sampled channels and final-query attention retained.</p>}
    </> : <p className="empty-state">Generate a response to explore the computations behind each token.</p>}
  </>
}
