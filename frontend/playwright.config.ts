import { defineConfig } from '@playwright/test'

export default defineConfig({
  testDir: './tests',
  testMatch: '**/*.spec.ts',
  timeout: 95_000,
  workers: 1,
  use: {
    baseURL: process.env.SYNAPSE_URL ?? 'http://127.0.0.1:5173',
    channel: process.env.SYNAPSE_CHROME_CHANNEL || undefined,
    viewport: { width: 1440, height: 900 },
    launchOptions: { args: ['--enable-webgl', '--ignore-gpu-blocklist'] },
  },
})
