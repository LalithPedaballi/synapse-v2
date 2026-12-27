import { useEffect, useRef, useState } from 'react'
import { ArrowUpRight, X } from 'lucide-react'

export default function ResponsePanel({ prompt, text, streaming, label, presentation = false }: {
  prompt?: string; text: string; streaming: boolean; label: string; presentation?: boolean
}) {
  const [expanded, expand] = useState(false)
  const answer = useRef<HTMLParagraphElement>(null)
  const dialog = useRef<HTMLDialogElement>(null)
  useEffect(() => {
    if (answer.current) answer.current.scrollTop = streaming ? answer.current.scrollHeight : 0
  }, [text, streaming])
  useEffect(() => {
    if (expanded) dialog.current?.showModal()
  }, [expanded])

  return <section className={`response-panel ${presentation ? 'presentation-response' : 'completion'}`} aria-label="Generated response">
    <div className="response-head">
      <div className="response-heading">
        {prompt && !presentation && <p className="response-question" tabIndex={0}>{prompt}</p>}
        <span className="micro response-label">{label}</span>
        {prompt && presentation && <span className="response-question" title={prompt}>{prompt}</span>}
      </div>
      <button type="button" className="icon-button response-expand" title="Expand generated text" onClick={() => expand(true)}><ArrowUpRight size={17} /></button>
    </div>
    <p ref={answer} className={presentation ? 'answer-preview' : 'completion-text answer-preview'} tabIndex={0}>
      {text}{streaming && <span className="stream-caret" aria-hidden="true" />}
    </p>
    {expanded && <dialog className="answer-dialog" ref={dialog} aria-label="Full generated response" onClose={() => expand(false)}>
      <div className="answer-dialog-header"><div><span className="micro response-label">{label}</span>{prompt && <h2>{prompt}</h2>}</div>
        <button type="button" className="icon-button" title="Close response" autoFocus onClick={() => dialog.current?.close()}><X size={20} /></button></div>
      <div className="answer-dialog-body">{text}</div>
    </dialog>}
  </section>
}
