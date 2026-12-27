import { ArrowUpRight, Layers3 } from 'lucide-react'
import { baseline } from './data'
import { enterBlock, set, useStore } from './store'

const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 2 })
const whole = new Intl.NumberFormat('en')

export default function ModelSheet() {
  const model = useStore(s => s.model)
  const frameCount = useStore(s => s.frames.length)
  const rate = useStore(s => s.frames.at(-1)?.tokensPerSecond)
  const blocks = model?.blocks ?? baseline.blocks

  return <section className="model-sheet" aria-label="Model profile">
    <header className="sheet-header"><span><Layers3 size={15} /> Model profile</span>
      <button className="icon-button" title="Open model inspector" onClick={() => set({ inspector: true })}><ArrowUpRight size={17} /></button>
    </header>
    <div className="sheet-body">
      <div className="sheet-model">
        <span className="sheet-kicker">CHECKPOINT</span>
        <h2>{model?.model ?? 'Loading model'}</h2>
        <strong className="sheet-parameters" title={model ? whole.format(model.parameters) : undefined}>{model ? compact.format(model.parameters) : '—'}</strong>
        <span className="sheet-kicker">TRAINED PARAMETERS</span>
      </div>
      <dl className="sheet-metrics">
        <div><dt>Layers</dt><dd>{blocks}</dd></div>
        <div><dt>Attention heads</dt><dd>{model?.heads ?? baseline.heads}<small> / layer</small></dd></div>
        <div><dt>Hidden width</dt><dd>{whole.format(model?.width ?? baseline.width)}</dd></div>
        <div><dt>Runtime</dt><dd>{model?.device.toUpperCase() ?? '—'}</dd></div>
      </dl>
      <div className="sheet-layers">
        <h3>Transformer blocks</h3>
        <div className="sheet-blocks">{Array.from({ length: blocks }, (_, i) => (
          <button key={i} aria-label={'Inspect block ' + (i + 1)} onClick={() => enterBlock(i)}>{String(i + 1).padStart(2, '0')}</button>
        ))}</div>
      </div>
    </div>
    <footer className="sheet-footer"><span>CAPTURED STEPS <strong>{frameCount}</strong></span>
      <span>DECODE RATE <strong>{rate ? rate.toFixed(1) + ' tok/s' : '—'}</strong></span></footer>
  </section>
}
