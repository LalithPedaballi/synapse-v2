import { ArrowLeft } from 'lucide-react'
import { current, focus, set, useStore } from './store'
import { latestAttention, unpack } from './data'
import type { Region } from './data'

export type Part = { key: Region | 'scores' | 'softmax'; label: string; description: string; hue: string }
export function blockParts(chat: boolean): Part[] {
  return [
    { key: 'input', label: 'Residual input', description: 'The incoming hidden vector for this query position.', hue: '#84eadb' },
    { key: 'ln_1', label: chat ? 'Input RMSNorm' : 'Input LayerNorm', description: 'The normalized input to the attention projections.', hue: '#7eb9ff' },
    { key: 'q', label: 'Query', description: 'Query projection before position rotations, where applicable.', hue: '#ae91ff' },
    { key: 'k', label: 'Key', description: chat ? 'Key projection shared by the query heads in each group.' : 'A key projection for every attention head.', hue: '#ae91ff' },
    { key: 'v', label: 'Value', description: chat ? 'Value projection shared by the query heads in each group.' : 'A value projection for every attention head.', hue: '#ae91ff' },
    { key: 'scores', label: 'Causal scores', description: 'Scaled query–key dot products for the observed query and recent accessible keys.', hue: '#d3a3fa' },
    { key: 'softmax', label: 'Softmax', description: 'Attention probability after normalizing over the entire accessible prefix.', hue: '#d3a3fa' },
    { key: 'heads', label: 'Head aggregation', description: 'Concatenated probability-weighted values before the output projection.', hue: '#ae91ff' },
    { key: 'attn', label: 'Attention output', description: 'The attention projection back to the residual width.', hue: '#87aaff' },
    { key: 'residualAttention', label: 'Residual add', description: 'Observed vector after adding attention to its input.', hue: '#84eadb' },
    { key: 'ln_2', label: chat ? 'MLP RMSNorm' : 'MLP LayerNorm', description: 'Normalized residual stream entering the MLP.', hue: '#7eb9ff' },
    { key: 'expand', label: chat ? 'Up projection' : 'Expansion', description: 'The widened feed-forward vector before the nonlinear operation.', hue: '#75c7ff' },
    ...(chat ? [
      { key: 'gate', label: 'Gate projection', description: 'The second widened projection provides a learned gate.', hue: '#f2c072' } as const,
      { key: 'gateActivation', label: 'SiLU gate', description: 'SiLU transforms the gate before the elementwise product.', hue: '#f2c072' } as const,
    ] : []),
    { key: 'mlp.act', label: chat ? 'SwiGLU product' : 'GELU', description: chat ? 'The activated gate and up-projection multiply channel-wise.' : 'The GPT-2 GELU approximation transforms the expanded vector.', hue: '#f2c072' },
    { key: 'mlp', label: 'Contraction', description: 'A learned projection brings the MLP output back to the residual width.', hue: '#75c7ff' },
    { key: 'residual', label: 'Residual output', description: 'The observed block output after adding the MLP contribution.', hue: '#84eadb' },
  ]
}

export default function BlockInspector() {
  const model = useStore(s => s.model)
  const layer = useStore(s => s.layer)
  const head = useStore(s => s.head)
  const frame = useStore(current)
  const selected = useStore(s => s.blockPart)
  const parts = blockParts(!!model?.chat)
  const part = parts.find(item => item.key === selected) ?? parts[0]
  const tensor = frame?.layers[layer]
  const profile = tensor && part.key !== 'scores' && part.key !== 'softmax' ? tensor[part.key] : undefined
  const row = frame && tensor && (part.key === 'softmax' ? latestAttention(frame, layer, head)
    : part.key === 'scores' ? unpack(tensor.scores).slice(head * frame.window.length, (head + 1) * frame.window.length) : null)
  return <>
    <button className="text-button network-back" onClick={() => { set({ insideBlock: false, mode: 'Network' }); focus('Entire Network') }}>
      <ArrowLeft size={14} /> Back to Network
    </button>
    <div className="inspect-kicker micro">{model?.normalization ?? 'LAYERNORM'} · {model?.activation ?? 'GELU'}</div>
    <h2>Block {String(layer + 1).padStart(2, '0')}</h2>
    <label className="field-label">Transformer block
      <select aria-label="Inside block layer" value={layer} onChange={e => focus('Inside a Transformer Block', +e.target.value)}>
        {Array.from({ length: model?.blocks ?? 12 }, (_, i) => <option key={i} value={i}>{i + 1}</option>)}
      </select>
    </label>
    <label className="field-label">Component<select aria-label="Block component" value={part.key}
      onChange={e => set({ blockPart: e.target.value as Part['key'] })}>{parts.map(item => <option key={item.key} value={item.key}>{item.label}</option>)}</select></label>
    <div className="inspect-section"><h3>{part.label}</h3><p className="inspect-sub">{part.description}</p></div>
    {profile && <div className="journey-values">
      <div><span>TENSOR</span><strong>[{profile.size.toLocaleString()}]</strong></div>
      <div><span>RMS</span><strong>{profile.rms.toFixed(3)}</strong></div>
      {profile.top.map(([i, value]) => <div key={i}><span>CHANNEL {i}</span><strong>{value.toFixed(4)}</strong></div>)}
    </div>}
    {row && frame && <>
      <label className="field-label">Attention head<select aria-label="Block attention head" value={head} onChange={e => set({ head: +e.target.value })}>
        {Array.from({ length: model?.heads ?? 12 }, (_, i) => <option key={i} value={i}>{i + 1}</option>)}</select></label>
      <div className="journey-values"><div><span>QUERY × VISIBLE KEYS</span><strong>[1, {row.length}]</strong></div>
        {[...row].map((value, i) => <div key={i}><span>KEY {frame.offset + i}</span><strong>{part.key === 'softmax' ? (value * 100).toFixed(2) + '%' : value.toFixed(3)}</strong></div>)}
      </div>
    </>}
    {!frame && <p className="empty-state">Generate a token to reveal measured values.</p>}
  </>
}
