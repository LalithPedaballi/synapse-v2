import { useEffect, useMemo, useState } from 'react'
import { ArrowUpRight, ChevronLeft, ChevronRight, Crosshair, X } from 'lucide-react'
import { attentionAt, baseline, tokenLabel, unpack } from './data'
import type { Frame, Region } from './data'
import { lessons as gptLessons } from './education'
import Journey from './Journey'
import BlockInspector, { blockParts } from './BlockInspector'
import { Predictions } from './Predictions'
export { Predictions } from './Predictions'
import { current, enterBlock, focus, set, useStore } from './store'

const format = (value: number) => value.toFixed(3)
const percent = (value: number) => value ? (value * 100).toFixed(value < .001 ? 3 : 1) + '%' : '0%'
const two = (n: number) => String(n).padStart(2, '0')

export function Heatmap({ frame, layer, head, compact = false }: { frame: Frame; layer: number; head: number; compact?: boolean }) {
  const [cell, select] = useState<[number, number] | null>(null)
  const weights = useMemo(() => attentionAt(frame, layer, head), [frame, layer, head])
  const n = frame.window.length
  const active = cell && cell[0] < n && cell[1] < n && (!frame.archived || cell[0] === n - 1) ? cell : [n - 1, 0]
  const [query, key] = active
  return <div className={compact ? 'heatmap-wrap compact' : 'heatmap-wrap'}>
    <div className="micro heat-axis">KEY POSITION →</div>
    <div className="heatmap" style={{ gridTemplateColumns: `repeat(${n}, minmax(0, 1fr))` }}>
      {Array.from(weights, (value, i) => {
        const q = frame.archived ? n - 1 : Math.floor(i / n), k = i % n
        const label = `Query ${q + frame.offset} → key ${k + frame.offset} · ${percent(value)}`
        return <button title={label} aria-label={label} key={i} className={q === query && k === key ? 'heat-active' : ''}
          style={{ backgroundColor: k > q ? '#111523' : `rgba(156,118,255,${.1 + Math.sqrt(value) * .88})` }}
          onMouseEnter={() => { select([q, k]); if (!compact) set({ attentionHover: [q, k] }) }}
          onMouseLeave={() => { if (!compact) set({ attentionHover: null }) }}
          onFocus={() => select([q, k])}
          onClick={() => set({ token: q + frame.offset, dimension: k })} />
      })}
    </div>
    <div className="heat-detail"><span>{tokenLabel(frame.window[query])} → {tokenLabel(frame.window[key])}</span><strong>{percent(weights[frame.archived ? key : query * n + key])}</strong></div>
    <div className="micro subtle">Query {query + frame.offset} · key {key + frame.offset}</div>
  </div>
}

export default function Inspector() {
  const open = useStore(s => s.inspector)
  const rawTokens = useStore(s => s.promptTokens)
  const model = useStore(s => s.model)
  const mode = useStore(s => s.mode)
  const inside = useStore(s => s.insideBlock)
  const active = useStore(s => s.active)
  const cursor = useStore(s => s.cursor)
  const liveFrame = useStore(s => s.frames.at(-1))
  const frame = useStore(current)
  const settings = useStore(s => s.capturedSettings ?? s.settings)
  const layer = useStore(s => s.layer)
  const head = useStore(s => s.head)
  const token = useStore(s => s.token)
  const dimension = useStore(s => s.dimension)
  const frames = useStore(s => s.frames)
  const [region, pick] = useState<Region>('residual')
  const [lesson, teach] = useState<number | null>(null)
  const architecture = model ?? baseline
  const parts = blockParts(Boolean(model?.chat)).filter(part => part.key !== 'scores' && part.key !== 'softmax')
  const lessons = model?.chat ? gptLessons.map(([title, shape, description], i) => {
    switch (i) {
      case 1: return ['Token embeddings', 'ID → learned vector [D]', 'Qwen looks up a token embedding. It applies position information later through rotary query/key transformations.']
      case 2: return ['RMS normalization', '[T, D] → [T, D]', 'Scale channels using x / √(mean(x²) + ε) and learned weights. RMSNorm does not subtract the mean.']
      case 3: return ['Grouped query attention', '[T, D] → [Q, T, dₕ] and 2 × [KV, T, dₕ]', 'Each group of query heads shares one key and value head. RoPE rotates queries and keys using position-dependent sine and cosine coefficients.']
      case 7: return ['Gated feed-forward expansion', '2 × [T, 8960]', 'SiLU transforms the gate projection. The activated gate multiplies the up projection channel by channel before the down projection.']
      default: return [title, shape, description]
    }
  }) : gptLessons
  const data = frame?.layers[layer]?.[region]
  const values = useMemo(() => data ? unpack(data.values) : null, [data])
  useEffect(() => {
    const listener = (event: Event) => {
      const value = (event as CustomEvent<Region>).detail
      pick(value)
    }
    window.addEventListener('synapse-region', listener)
    return () => window.removeEventListener('synapse-region', listener)
  }, [])
  if (!open) return null
  const dimValue = dimension !== null && data
    ? data.top.find(([index]) => index === dimension)?.[1] ?? (dimension % data.stride === 0 ? values?.[dimension / data.stride] : undefined)
    : undefined
  const update = (i: number) => focus(mode === 'Attention' ? 'Attention Heads' : 'Inside a Transformer Block', i)
  return <aside className="inspector" aria-label="Technical inspector">
    <header className="panel-head"><span><Crosshair size={14} /> INSPECTOR</span><button className="icon-button" title="Close inspector" onClick={() => set({ inspector: false })}><X size={15} /></button></header>
    <div className="inspector-body">
      {inside && <BlockInspector />}
      {rawTokens.length > 0 && <details className="raw-token-inspector">
        <summary>Raw input tokens <span>{rawTokens.length}</span></summary>
        <div className="history">{rawTokens.map((item, index) =>
          <button key={index} title={`Position ${index} · ID ${item.id}`} onClick={() => set({ token: index })}>
            {tokenLabel(item)} <small>{item.id}</small>
          </button>)}</div>
      </details>}
      {mode === 'Token Journey' && <Journey />}
      {mode === 'Network' && <>
        {liveFrame && <div className="live-predictions">
          <div className="inspect-kicker micro">{active ? 'LIVE NEXT TOKEN' : 'LAST DECODE STEP'}</div>
          <div className="decode-row"><strong>Token {frames.length}</strong><span>{liveFrame.tokensPerSecond.toFixed(1)} tok/s</span></div>
          <Predictions frame={liveFrame} settings={settings} limit={5} />
        </div>}
        <div className="inspect-kicker micro">MODEL OVERVIEW</div>
        <h2>{model?.chat ? 'Qwen2.5 Instruct' : model ? 'GPT-2 Small' : 'Model architecture'}</h2>
        <p className="inspect-sub">{architecture.normalization} · {architecture.activation} · {architecture.positionEncoding}</p>
        <div className="metric-grid model-facts">
          <div><span>PARAMETERS</span><strong>{model ? (model.parameters / 1e6).toFixed(1) + 'M' : '—'}</strong></div>
          <div><span>BLOCKS</span><strong>{two(architecture.blocks)}</strong></div>
          <div><span>QUERY / KV HEADS</span><strong>{architecture.heads} / {architecture.kvHeads}</strong></div>
          <div><span>HIDDEN WIDTH</span><strong>{architecture.width}</strong></div>
        </div>
        <div className="inspect-section"><h3>Transformer blocks</h3>
          <div className="block-grid">{Array.from({ length: architecture.blocks }, (_, i) =>
            <button key={i} className={i === layer ? 'block-current' : ''} onClick={() => enterBlock(i)} aria-label={`Focus block ${i + 1}`}>{two(i + 1)}</button>)}</div>
        </div>
        <div className="inspect-section"><h3>Signal legend</h3><div className="legend">
          <span><i className="legend-cyan" /> Token & residual stream</span>
          <span><i className="legend-purple" /> Attention heads</span>
          <span><i className="legend-blue" /> Feed-forward tensors</span>
          <span><i className="legend-gold" /> Vocabulary projection</span>
        </div></div>
      </>}
      {(mode === 'Attention' || mode === 'Activations') && <>
        <div className="inspect-kicker micro">BLOCK {two(layer + 1)} / {two(architecture.blocks)}</div>
        <h2>{mode === 'Attention' ? 'Self-attention' : 'Activation trace'}</h2>
        <label className="field-label">Transformer block<select aria-label="Transformer block" value={layer} onChange={e => update(Number(e.target.value))}>{Array.from({ length: architecture.blocks }, (_, i) => <option value={i} key={i}>{two(i + 1)}</option>)}</select></label>
      </>}
      {mode === 'Attention' && <>
        <label className="field-label">Attention head<select aria-label="Attention head" value={head} onChange={e => set({ head: Number(e.target.value), dimension: null, attentionHover: null })}>{Array.from({ length: architecture.heads }, (_, i) => <option value={i} key={i}>{two(i + 1)}</option>)}</select></label>
        {frame ? <>
          <div className="metric-grid">
            <div><span>QUERY ENTROPY</span><strong>{format(frame.layers[layer].headEntropy[head])} <small>nat</small></strong></div>
            <div><span>VISIBLE WINDOW</span><strong>{frame.window.length}<small> / {frame.contextLength}</small></strong></div>
          </div>
          <Heatmap frame={frame} layer={layer} head={head} />
          {token >= 0 && <p className="inspect-sub">Selected query position {token}.</p>}
          <p className="inspect-sub">{frame.archived ? 'Archived trace shows the final query row.' : 'Rows query earlier or current positions. Visible weights are never renormalized.'}</p>
        </> : <p className="empty-state">Run a prompt to inspect measured attention weights.</p>}
      </>}
      {mode === 'Activations' && <>
        <label className="field-label">Tensor<select aria-label="Activation tensor" value={region} onChange={e => { pick(e.target.value as Region); set({ dimension: null }) }}>
          {parts.map(part => <option key={part.key} value={part.key}>{part.label}</option>)}</select></label>
        {data ? <>
          <div className="micro subtle inspect-section">LATEST QUERY · [{data.size} CHANNELS]</div>
          <div className="metric-grid">{[['MEAN', data.mean], ['STD', data.std], ['MIN', data.min], ['MAX', data.max]].map(([name, value]) =>
            <div key={name}><span>{name}</span><strong>{format(Number(value))}</strong></div>)}</div>
          <div className="inspect-section"><h3>Top channels by magnitude</h3>
            {data.top.map(([index, value]) => <button key={index} className="value-row" onClick={() => set({ dimension: index })}><span>DIM {index}</span><strong className={value < 0 ? 'negative' : ''}>{format(value)}</strong></button>)}
          </div>
          {dimension !== null && <div className="inspect-section micro">DIM {dimension} · {dimValue === undefined ? "unsampled channel" : format(dimValue)}</div>}
          <div className="inspect-section"><h3>RMS by block</h3><div className="spark" aria-label="RMS by block">
            {frame?.layers.map((item, i) => <button className={i === layer ? 'active' : ''} key={i} onClick={() => update(i)} title={`Block ${i + 1}: ${format((item[region]?.rms ?? 0))}`}
              style={{ height: `${12 + 88 * (item[region]?.rms ?? 0) / Math.max(...frame.layers.map(l => (l[region]?.rms ?? 0)), .001)}%` }} />)}
          </div></div>
        </> : <p className="empty-state">Run a prompt to inspect signed neuron activations.</p>}
      </>}
      {mode === 'Predictions' && <>
        <div className="inspect-kicker micro">VOCABULARY PROJECTION</div><h2>Next-token distribution</h2>
        {frame ? <><Predictions frame={frame} settings={settings} />
          <div className="inspect-section"><h3>Generation history · {cursor + 1}/{frames.length}</h3><div className="history">
            {frames.map((item, i) => <button key={i} title={`Inspect step ${i + 1}`} onClick={() => set({ cursor: i, live: false, playbackLayer: architecture.blocks })}>{tokenLabel(item.selected)}</button>)}
          </div></div></> : <p className="empty-state">Run a prompt to see model and sampling probabilities.</p>}
      </>}
      {mode === 'Architecture' && !inside && <>
        <div className="inspect-kicker micro">COMPUTATION GRAPH</div><h2>Decoder pipeline</h2>
        <p className="inspect-sub">D = {architecture.width} · H = {architecture.heads} · V = {architecture.vocabulary.toLocaleString()} · T = {frame?.contextLength ?? 'sequence length'}</p>
        <div className="architecture-list">{lessons.map(([title, shape, text], i) => <details key={title} open={lesson === i || undefined} onToggle={e => { if (e.currentTarget.open && lesson !== i) teach(i) }}>
          <summary>{title}</summary><code>{shape}</code><p>{text}</p></details>)}</div>
      </>}
      {lesson !== null && mode !== 'Architecture' && <div className="inspect-section lesson">
        <div className="micro">GUIDED STUDY {lesson + 1} / {lessons.length}</div>
        <h3>{lessons[lesson][0]}</h3><code>{lessons[lesson][1]}</code><p>{lessons[lesson][2]}</p>
        <div className="lesson-nav"><button aria-label="Previous lesson" onClick={() => teach(Math.max(0, lesson - 1))}><ChevronLeft size={16} /></button>
          <button aria-label="Next lesson" onClick={() => {
            const next = Math.min(lessons.length - 1, lesson + 1)
            teach(next)
            if (next < 2) focus('Input Embeddings')
            else if (next < 6) focus('Attention Heads')
            else if (next < 9) focus(next === 6 ? 'Residual Stream' : 'Feed-Forward Network')
            else focus('Output Prediction')
          }}><ChevronRight size={16} /></button></div>
      </div>}
    </div>
    {mode !== 'Architecture' && <button className="panel-footer" onClick={() => teach(lesson === null ? 0 : null)}>
      {lesson === null ? 'Guided study' : 'Close guided study'} <ArrowUpRight size={13} />
    </button>}
  </aside>
}
