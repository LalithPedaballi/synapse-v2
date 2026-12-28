import { useEffect, useMemo, useState } from 'react'
import { CircleHelp, Pause, Play, RotateCcw, X } from 'lucide-react'
import { attentionAt, tokenLabel } from './data'
import type { Frame } from './data'
import { Predictions } from './Predictions'
import { current, exitInference, set, startInference, useStore } from './store'
import { replayAt, replayDuration, replayQuery, replaySpeeds, replayStages, traceDisclosure } from './inferenceReplay'

const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 2 })

function AttentionEvidence({ frame }: { frame: Frame }) {
  const head = useStore(s => s.head)
  const query = replayQuery(frame)
  const width = frame.window.length
  const weights = useMemo(() => [...attentionAt(frame, 0, head).slice(query * width, (query + 1) * width)]
    .flatMap((weight, key) => weight > 0 && key <= query ? [{ weight, key }] : [])
    .sort((a, b) => b.weight - a.weight).slice(0, 4), [frame, head, query, width])

  return <>
    <label className="field-label">Block 1 · Query {frame.offset + query} · {tokenLabel(frame.window[query])}
      <select aria-label="Replay attention head" value={head} onChange={event => set({ head: Number(event.target.value) })}>
        {frame.layers[0].headEntropy.map((_, i) => <option key={i} value={i}>Head {i + 1}</option>)}
      </select>
    </label>
    <ul className="explorer-weights">{weights.map(({ key, weight }) =>
      <li key={key}><span>{tokenLabel(frame.window[key])}</span><meter min={0} max={1} value={weight} />
        <strong>{(weight * 100).toFixed(1)}%</strong></li>)}</ul>
    <p className="explorer-note">Top weights in the captured window. Weights retain their original scale.</p>
  </>
}

export default function InferenceExplorer() {
  const time = useStore(s => s.replayTime)
  return time === null ? null : <Replay time={time} />
}

function Replay({ time }: { time: number }) {
  const playing = useStore(s => s.replayPlaying)
  const speed = useStore(s => s.replaySpeed)
  const model = useStore(s => s.model)
  const prompt = useStore(s => s.capturedSettings?.prompt)
  const tokens = useStore(s => s.userTokens)
  const fullInput = useStore(s => s.promptTokens)
  const frame = useStore(current)
  const frames = useStore(s => s.frames.length)
  const [awake, wake] = useState(true)
  const [hint, showHint] = useState(false)

  useEffect(() => {
    let timer: number
    const show = () => {
      wake(true)
      window.clearTimeout(timer)
      timer = window.setTimeout(() => wake(false), 2400)
    }
    window.addEventListener('pointermove', show)
    window.addEventListener('pointerdown', show)
    window.addEventListener('keydown', show)
    show()
    return () => {
      window.clearTimeout(timer)
      window.removeEventListener('pointermove', show)
      window.removeEventListener('pointerdown', show)
      window.removeEventListener('keydown', show)
    }
  }, [])

  if (!frame || !model) return null
  const { stage, layer, cursor } = replayAt(time, model.blocks, frames)
  const step = replayStages[stage]
  const profile = frame.position.prompt ?? frame.embedding
  const sampled = frame.promptEmbeddingPosition
  const picked = frame.candidates.find(candidate => candidate.id === frame.selected.id)
  const activation = frame.layers[layer]
  const shownTokens = tokens.length ? tokens : fullInput
  const answer = !model.chat && prompt && frame.text.startsWith(prompt) ? frame.text.slice(prompt.length) : frame.text
  const ended = time >= replayDuration

  return <section className="explorer-overlay" aria-label="Inference Explorer">
    <header className="explorer-header">
      <div className="explorer-status"><span>Inference Replay • {speed}×</span>
        <button className="icon-button" type="button" aria-label="About inference measurements" aria-expanded={hint}
          title={traceDisclosure} onClick={() => showHint(!hint)}><CircleHelp size={15} /></button></div>
      {hint && <p className="explorer-tooltip" role="status">{traceDisclosure}</p>}
      <p className="explorer-prompt" tabIndex={0}><span>Prompt</span>{prompt}</p>
    </header>
    <div className="explorer-caption" data-stage={stage}>
      <h2>{stage === 6 ? 'SYNAPSE V2' : step.title}</h2>
      {stage === 6 ? <>
        <p>Interactive Transformer Visualization</p>
        <p className="explorer-credit">Built by <strong>Sri Lalith Reddy</strong></p>
        <p className="explorer-attribution">Powered by {model.model} · {compact.format(model.parameters)} parameters</p>
      </> : <p>{step.caption}</p>}
    </div>
    {stage < 6 && <aside className={'explorer-evidence stage-evidence-' + stage} aria-label="Captured measurements">
      {stage === 0 && <><h3>{shownTokens.length} captured {tokens.length ? 'prompt tokens' : 'input tokens'}</h3>
        <ul className="explorer-tokens">{shownTokens.map((token, index) =>
          <li key={token.position ?? index}><span>{tokenLabel(token)}</span><small>ID {token.id}</small></li>)}</ul></>}
      {stage === 1 && <><h3>{profile.size.toLocaleString()} embedding dimensions</h3>
        <p className="explorer-note">{frame.position.prompt && sampled != null ? 'Prompt position ' + sampled : 'Final input position'} · measured channels</p>
        <dl className="explorer-values">{profile.top.slice(0, 4).map(([channel, value]) =>
          <div key={channel}><dt>Channel {channel}</dt><dd>{value.toFixed(3)}</dd></div>)}</dl></>}
      {stage === 2 && <AttentionEvidence frame={frame} />}
      {stage === 3 && <><h3>Block {layer + 1} of {model.blocks}</h3>
        <dl className="explorer-values">
          <div><dt>Residual input RMS</dt><dd>{activation.input.rms.toFixed(3)}</dd></div>
          <div><dt>After attention RMS</dt><dd>{activation.residualAttention.rms.toFixed(3)}</dd></div>
          <div><dt>Feed-forward activation RMS</dt><dd>{activation['mlp.act'].rms.toFixed(3)}</dd></div>
          <div><dt>Residual output RMS</dt><dd>{activation.residual.rms.toFixed(3)}</dd></div>
        </dl></>}
      {stage === 4 && <><Predictions frame={frame} limit={3} showIds={false} />
        {picked && <p className="explorer-note">Selected logit {picked.logit.toFixed(3)} · ID {picked.id}</p>}</>}
      {stage === 5 && <><h3>Decode step {cursor + 1} of {frames}</h3>
        <p className="explorer-response" tabIndex={0}>{answer}</p></>}
      {stage >= 4 && <p className="explorer-note">Captured forward pass · {frame.latency.toFixed(1)} ms</p>}
    </aside>}
    <footer className="explorer-footer">
      <progress aria-label="Inference replay progress" value={time} max={replayDuration} />
      <div className={'explorer-controls' + (!awake && playing ? ' controls-idle' : '')}>
        <button className="icon-button" title={playing ? 'Pause inference replay' : ended ? 'Replay inference' : 'Resume inference replay'}
          onClick={() => ended ? startInference() : set({ replayPlaying: !playing })}>{playing ? <Pause size={16} /> : <Play size={16} />}</button>
        <button className="icon-button" title="Restart inference replay" onClick={startInference}><RotateCcw size={16} /></button>
        <select aria-label="Inference replay speed" value={speed} onChange={e => set({ replaySpeed: Number(e.target.value) })}>
          {replaySpeeds.map(rate => <option key={rate} value={rate}>{rate}×</option>)}
        </select>
        <button className="icon-button" title="Exit inference replay" onClick={exitInference}><X size={16} /></button>
      </div>
    </footer>
  </section>
}
