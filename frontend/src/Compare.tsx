import { useMemo, useState } from 'react'
import { X } from 'lucide-react'
import { attentionAt, tokenLabel, unpack } from './data'
import { comparePrompts } from './socket'
import { set, useStore } from './store'
import { Heatmap } from './Inspector'

function distance(a: string, b: string) {
  const left = unpack(a), right = unpack(b)
  return Math.sqrt(left.reduce((sum, v, i) => sum + (v - right[i]) ** 2, 0) / left.length)
}

export default function Compare() {
  const [first, changeFirst] = useState('The capital of France is')
  const [second, changeSecond] = useState('The capital of Japan is')
  const [block, selectBlock] = useState(0)
  const [head, selectHead] = useState(0)
  const open = useStore(s => s.comparisonOpen)
  const pair = useStore(s => s.compare)
  const active = useStore(s => s.active)
  const ready = useStore(s => s.status === 'ready' && s.connection === 'connected')
  const [a, b] = pair
  const diff = useMemo(() => {
    if (!a || !b) return null
    const av = attentionAt(a, block, head), bv = attentionAt(b, block, head)
    const start = Math.max(a.offset, b.offset)
    const n = Math.min(a.contextLength, b.contextLength) - start
    const changes = Array.from({ length: Math.max(0, n * n) }, (_, i) => {
      const q = Math.floor(i / n) + start, k = i % n + start
      return bv[(q - b.offset) * b.window.length + k - b.offset] - av[(q - a.offset) * a.window.length + k - a.offset]
    })
    const candidates = new Map([...a.candidates, ...b.candidates].map(token => [token.id, token]))
    const deltas = Array.from(candidates.values()).map(token => ({
      token, av: a.candidates.find(c => c.id === token.id)?.raw, bv: b.candidates.find(c => c.id === token.id)?.raw,
    }))
    return { start, n, changes, deltas }
  }, [a, b, block, head])

  if (!open) return null
  return <div className="modal-backdrop" onClick={() => set({ comparisonOpen: false })}>
    <section className="compare-panel" aria-label="Prompt comparison" role="dialog" aria-modal="true" onClick={e => e.stopPropagation()}>
      <header className="panel-head"><span>PROMPT COMPARISON</span><button className="icon-button" title="Close comparison" onClick={() => set({ comparisonOpen: false })}><X size={16} /></button></header>
      <div className="compare-body">
        <form onSubmit={e => { e.preventDefault(); comparePrompts(first, second) }}>
          <label>Prompt A<input aria-label="Prompt A" value={first} onChange={e => changeFirst(e.target.value)} required /></label>
          <label>Prompt B<input aria-label="Prompt B" value={second} onChange={e => changeSecond(e.target.value)} required /></label>
          <button className="primary" disabled={!ready || Boolean(active)}>Compare</button>
        </form>
        {a && b && diff && <>
          <div className="compare-duo">{[a, b].map((frame, index) => <div key={index}><h3>Prompt {index ? 'B' : 'A'} · {frame.contextLength} tokens</h3>
            <div className="history">{frame.window.map((token, i) => {
              const other = pair[1 - index]!
              const changed = other.window[i + frame.offset - other.offset]?.id !== token.id
              return <span key={i} className={changed ? 'changed-token' : ''}>{tokenLabel(token)}</span>
            })}</div></div>)}</div>
          <p className="inspect-sub">Positions are aligned by index. Embedding and residual distances use each prompt’s final query position.</p>
          <div className="compare-tabs">
            <label>Block <select aria-label="Compare block" value={block} onChange={e => selectBlock(+e.target.value)}>{a.layers.map((_, i) => <option key={i} value={i}>{i + 1}</option>)}</select></label>
            <label>Head <select aria-label="Compare head" value={head} onChange={e => selectHead(+e.target.value)}>{a.layers[block].headEntropy.map((_, i) => <option key={i} value={i}>{i + 1}</option>)}</select></label>
            <span>Embedding RMS Δ {distance(a.embedding.values, b.embedding.values).toFixed(3)}</span>
            <span>Residual RMS Δ {distance(a.layers[block].residual.values, b.layers[block].residual.values).toFixed(3)}</span>
          </div>
          <div className="compare-heat"><Heatmap frame={a} layer={block} head={head} compact /><Heatmap frame={b} layer={block} head={head} compact />
            <div><div className="micro">DIFFERENCE B − A</div>{diff.n > 0 ? <div className="heatmap" style={{ gridTemplateColumns: `repeat(${diff.n}, minmax(0, 1fr))` }}>
              {diff.changes.map((v, i) => <div key={i} title={`${diff.start + Math.floor(i / diff.n)} → ${diff.start + i % diff.n}: ${v.toFixed(4)}`}
                style={{ background: `rgba(${v < 0 ? '104,163,255' : '251,184,95'},${.08 + Math.sqrt(Math.abs(v)) * .9})` }} />)}</div> : <p>Visible windows do not overlap.</p>}
              <p className="inspect-sub">Blue decreases · amber increases</p></div></div>
          <h3>Next-token probabilities</h3>
          <div className="compare-probabilities">{diff.deltas.slice(0, 12).map(({ token, av, bv }) =>
            <div key={token.id}><span>{tokenLabel(token)}</span><span>{av === undefined ? '—' : (av * 100).toFixed(2) + '%'}</span><span>{bv === undefined ? '—' : (bv * 100).toFixed(2) + '%'}</span></div>)}</div>
          <p className="inspect-sub">A dash indicates a token outside the captured candidate list. Observed differences describe the two forward passes.</p>
        </>}
      </div>
    </section>
  </div>
}
