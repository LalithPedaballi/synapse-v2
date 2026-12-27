function download(blob: Blob, extension: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = `synapse-${new Date().toISOString().replaceAll(':', '-') }.${extension}`
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function screenshot() {
  document.querySelector('canvas')?.toBlob(blob => { if (blob) download(blob, 'png') })
}

let recorder: MediaRecorder | null = null

export async function capture(changed: (recording: boolean) => void) {
  if (recorder?.state === 'recording') {
    recorder.stop()
    return
  }
  const stream = await navigator.mediaDevices.getDisplayMedia({ video: { frameRate: 60 }, audio: false })
  const mimeType = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/mp4'].find(type => MediaRecorder.isTypeSupported(type))
  try {
    const recording = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 18_000_000 })
    const chunks: Blob[] = []
    recording.ondataavailable = event => { if (event.data.size) chunks.push(event.data) }
    recording.onstop = () => {
      stream.getTracks().forEach(track => track.stop())
      if (chunks.length) download(new Blob(chunks, { type: recording.mimeType }), recording.mimeType.includes('mp4') ? 'mp4' : 'webm')
      changed(false)
      recorder = null
    }
    stream.getVideoTracks()[0].onended = () => { if (recording.state === 'recording') recording.stop() }
    recording.start(1000)
    recorder = recording
    changed(true)
  } catch (error) {
    stream.getTracks().forEach(track => track.stop())
    throw error
  }
}
