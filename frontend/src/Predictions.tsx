import { displayToken, tokenLabel } from './data'
import type { Frame, Settings } from './data'

const format = (value: number) => value.toFixed(3)
const percent = (value: number) => value ? (value * 100).toFixed(value < .001 ? 3 : 1) + '%' : '0%'

export function Predictions({ frame, settings, showIds = true, limit = 12, compact = false }: { frame: Frame; settings?: Settings; showIds?: boolean; limit?: number; compact?: boolean }) {
  const candidates = [...frame.candidates]
    .filter(candidate => !compact || displayToken(candidate) || frame.done && candidate.id === frame.selected.id)
    .sort((a, b) => b.raw - a.raw).slice(0, limit)
  const name = displayToken(frame.selected) || (frame.done ? 'End of response' : 'Token boundary')
  return <>
    <div className="prediction-head">
      <div className="micro">SELECTED TOKEN</div>
      <div className="selected-token" title={compact ? undefined : tokenLabel(frame.selected)}>{compact ? name : tokenLabel(frame.selected)}</div>
      {showIds && <div className="micro subtle">ID {frame.selected.id}{settings && ` · ${settings.greedy ? 'Greedy' : `Temp ${settings.temperature}`}`}</div>}
    </div>
    <div className="metric-grid">
      <div><span>RAW ENTROPY</span><strong>{format(frame.entropy)} <small>nat</small></strong></div>
      {!compact && <div><span>SAMPLING ENTROPY</span><strong>{format(frame.samplingEntropy)} <small>nat</small></strong></div>}
    </div>
    <div className="pred-legend micro"><span>MODEL</span><span>SAMPLING</span></div>
    <div className="prediction-list">{candidates.map(c => <div key={c.id} className={'prediction-row ' + (c.id === frame.selected.id ? 'chosen' : '')}>
      <div className="pred-label"><span title={compact ? undefined : `Token ID ${c.id} · logit ${format(c.logit)}`}>{compact ? displayToken(c) || name : tokenLabel(c)}</span><small>{percent(c.raw)} / {percent(c.sampled)}</small></div>
      <div className="pred-bars"><i style={{ width: percent(c.raw) }} /><b style={{ width: percent(c.sampled) }} /></div>
    </div>)}</div>
  </>
}

