import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

const backend = process.env.SYNAPSE_BACKEND ?? 'http://127.0.0.1:8000'
const proxy = { '/ws': { target: backend, ws: true }, '/health': backend }

export default defineConfig({
  plugins: [react()],
  server: { proxy },
  preview: { proxy },
})
