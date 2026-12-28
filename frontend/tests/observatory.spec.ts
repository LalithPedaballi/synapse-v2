import { expect, test } from '@playwright/test'
import type { Page } from '@playwright/test'
import type { Event, Frame, Token } from '../src/data'
import { tokenLabel } from '../src/data'

const gallery = process.env.SYNAPSE_GALLERY
const shot = async (page: Page, name: string) => {
  if (gallery) await page.screenshot({ path: `${gallery}/${name}.png`, animations: 'disabled' })
}

async function ready(page: Page) {
  await page.goto('/')
  await expect(page.getByText(/^(Model ready|Inference captured)$/i)).toBeVisible({ timeout: 45_000 })
  const picker = page.getByRole('combobox', { name: 'Language model' })
  if (await picker.inputValue() !== 'gpt2') {
    await picker.selectOption('gpt2')
    await expect(page.getByText(/^(Model ready|Inference captured)$/i)).toBeVisible({ timeout: 45_000 })
    await expect(picker).toHaveValue('gpt2')
  }
  await expect(page.locator('canvas')).toBeVisible()
}

async function generate(page: Page, prompt: string, wait = true) {
  await page.getByRole('textbox', { name: 'PROMPT', exact: true }).fill(prompt)
  await page.getByRole('button', { name: 'Play', exact: true }).click()
  await expect(page.locator('.completion-text')).toContainText(prompt, { timeout: 30_000 })
  if (wait) await expect(page.getByText(/^(Model ready|Inference captured)$/i)).toBeVisible({ timeout: 30_000 })
  return page.locator('.completion-text').innerText()
}

test('GPU scene, live model data, five modes, comparison and playback', async ({ page }) => {
  const errors: string[] = []
  page.on('pageerror', error => errors.push(error.message))
  page.on('console', message => { if (message.type() === 'error') errors.push(message.text()) })
  await ready(page)
  const gpu = await page.locator('canvas').evaluate((canvas: HTMLCanvasElement) => {
    const gl = canvas.getContext('webgl2')
    const ext = gl?.getExtension('WEBGL_debug_renderer_info')
    return ext && gl?.getParameter(ext.UNMASKED_RENDERER_WEBGL)
  })
  expect(gpu).toBeTruthy()
  for (const [width, height] of [[1920, 1080], [1280, 800], [2560, 1440], [1440, 900]]) {
    await page.setViewportSize({ width, height })
    await expect(page.locator('#prompt')).toBeVisible()
    await expect.poll(async () => {
      const box = await page.locator('canvas').boundingBox()
      const chat = await page.getByRole('region', { name: 'Chat', exact: true }).boundingBox()
      const profile = await page.getByRole('region', { name: 'Model profile' }).boundingBox()
      return Boolean(box && chat && profile && box.width > width * .52 && box.height > height * .60 &&
        chat.x + chat.width <= box.x && profile.x >= box.x + box.width)
    }).toBe(true)
  }
  await page.getByRole('button', { name: 'Performance inspector' }).click()
  await expect(page.getByText('Points drawn', { exact: true })).toBeVisible()
  await expect.poll(async () => +(await page.getByText('Points drawn', { exact: true }).locator('..').locator('dd').innerText()).replaceAll(',', '')).toBeGreaterThan(22_000)
  console.log('GPU', gpu, 'Telemetry', await page.locator('.telemetry').innerText(), 'Render metrics', await page.locator('.perf-popover').innerText())
  await page.getByRole('button', { name: 'Performance inspector' }).click()
  await shot(page, '01-network')

  const french = await generate(page, 'The capital of France is', false)
  await shot(page, '02-generation')
  await expect(page.getByText(/^(Model ready|Inference captured)$/i)).toBeVisible({ timeout: 30_000 })
  expect(french.length).toBeGreaterThan('The capital of France is'.length)
  await page.getByRole('button', { name: 'Attention', exact: true }).click()
  await page.getByRole('combobox', { name: 'Attention head' }).selectOption('3')
  await expect(page.locator('.heatmap button').first()).toBeVisible()
  await page.waitForTimeout(460)
  await shot(page, '03-attention-heads')
  await page.locator('.heatmap button').first().hover()
  await shot(page, '06-attention-heatmap')

  await page.getByRole('button', { name: 'Activations', exact: true }).click()
  await page.getByRole('combobox', { name: 'Activation tensor' }).selectOption('mlp.act')
  await expect(page.getByText('3072 CHANNELS', { exact: false })).toBeVisible()
  await page.locator('.value-row').first().click()
  await page.waitForTimeout(520)
  await shot(page, '04-transformer-block')
  await page.getByRole('slider', { name: 'Captured step' }).fill('0')
  await page.getByRole('button', { name: 'Predictions', exact: true }).click()
  await expect(page.getByText('SAMPLING ENTROPY', { exact: true })).toBeVisible()
  await page.waitForTimeout(500)
  await shot(page, '05-predictions')
  await page.getByRole('button', { name: 'Architecture', exact: true }).click()
  await page.locator('summary').filter({ hasText: 'Causal self-attention' }).click()
  await expect(page.getByText('Compute QKᵀ', { exact: false })).toBeVisible()
  await page.getByRole('button', { name: 'Next captured step' }).click()
  await page.getByRole('button', { name: 'Previous captured step' }).click()
  await expect(page.getByText('RECORDED TRACE', { exact: true })).toBeVisible()
  await page.getByRole('button', { name: 'Play recorded trace' }).click()
  await page.getByRole('button', { name: 'Pause playback' }).click()
  await page.getByRole('button', { name: 'Compare prompts' }).click()
  await page.getByRole('button', { name: 'Compare', exact: true }).click()
  await expect(page.getByText('DIFFERENCE B − A')).toBeVisible({ timeout: 30_000 })
  await expect(page.locator('.changed-token').first()).toBeVisible()
  await page.getByRole('button', { name: 'Close comparison' }).click()
  await generate(page, 'Artificial intelligence will')
  await generate(page, 'The human brain contains')
  await generate(page, 'Once upon a time')
  console.log('After inference', await page.locator('.telemetry').innerText())
  await page.setViewportSize({ width: 420, height: 800 })
  await expect(page.locator('#prompt')).toBeInViewport()
  await page.keyboard.press('h')
  await expect(page.getByRole('button', { name: 'Exit presentation (H)' })).toBeVisible()
  expect(errors).toEqual([])
})

test('exploration requires captured inference and supports keyboard, pause, speed and restart', async ({ page }) => {
  await ready(page)
  await expect(page.getByRole('button', { name: 'Explore Inference (D)' })).toBeDisabled()
  await page.keyboard.press('d')
  const explorer = page.getByRole('region', { name: 'Inference Explorer' })
  await expect(explorer).toHaveCount(0)
  const png = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Save scene screenshot' }).click()
  expect((await png).suggestedFilename()).toMatch(/^synapse-.+\.png$/)

  await generate(page, 'The capital of France is')
  await expect(explorer).toHaveCount(0)
  await page.locator('body').click({ position: { x: 5, y: 5 } })
  await page.keyboard.press('d')
  await expect(explorer.getByText('Inference Replay • 1.74×')).toBeVisible()
  await explorer.getByRole('button', { name: 'Pause inference replay' }).click()
  const progress = explorer.getByRole('progressbar')
  const pausedAt = await progress.getAttribute('value')
  await page.waitForTimeout(420)
  await expect(progress).toHaveAttribute('value', pausedAt!)
  await explorer.getByRole('combobox', { name: 'Inference replay speed' }).selectOption('2')
  await expect(explorer.getByText('Inference Replay • 2×')).toBeVisible()
  await explorer.getByRole('button', { name: 'About inference measurements' }).click()
  await expect(explorer.getByText(/geometry and signal motion are simplified/)).toBeVisible()
  await explorer.getByRole('button', { name: 'Resume inference replay' }).click()
  await expect(explorer.getByRole('heading', { name: 'Embeddings' })).toBeVisible()
  await explorer.getByRole('button', { name: 'Restart inference replay' }).click()
  await expect(explorer.getByRole('heading', { name: 'Tokenization' })).toBeVisible()
  await explorer.getByRole('button', { name: 'Exit inference replay' }).click()
  await expect(explorer).toHaveCount(0)
  await expect(page.locator('.completion-text')).toContainText('The capital of France is')
})

test('matches real Qwen evidence across three prompts and completes seven replay stages at 1.74×', async ({ page }) => {
  let generations = 0
  const captured = new Map<string, { tokens: Token[]; frames: Frame[] }>()
  page.on('websocket', socket => {
    socket.on('framesent', ({ payload }) => {
      if (typeof payload !== 'string') return
      const request = JSON.parse(payload)
      if (request.action === 'generate') {
        generations++
        captured.set(request.generation, { tokens: [], frames: [] })
      }
    })
    socket.on('framereceived', ({ payload }) => {
      const message = JSON.parse(payload.toString()) as Event
      const sample = captured.get(message.generation ?? '')
      if (!sample) return
      if (message.event === 'prompt_tokens') sample.tokens = message.data as Token[]
      if (message.event === 'token_step') sample.frames.push(message.data as Frame)
    })
  })
  await page.goto('/')
  const ready = page.getByText(/^(Model ready|Inference captured)$/i)
  await expect(ready).toBeVisible({ timeout: 45_000 })
  const picker = page.getByRole('combobox', { name: 'Language model' })
  if (await picker.inputValue() !== 'qwen') {
    await picker.selectOption('qwen')
    await expect(picker).toHaveValue('qwen')
    await expect(ready).toBeVisible({ timeout: 45_000 })
  }
  const explorer = page.getByRole('region', { name: 'Inference Explorer' })
  const prompts = ['What is 3 plus 4? Give just the number.', 'What color is a ripe banana? Answer briefly.',
    'What planet do we live on? Answer in one sentence.']
  const measurements = []
  for (const [index, prompt] of prompts.entries()) {
    const field = page.getByRole('textbox', { name: 'PROMPT', exact: true })
    await field.fill(prompt)
    await field.press('Enter')
    await expect(page.getByText('Inference captured', { exact: true })).toBeVisible({ timeout: 35_000 })
    await expect(explorer).toHaveCount(0)
    await expect(page.locator('.response-question')).toHaveText(prompt)
    const sample = Array.from(captured.values())[index]
    expect(sample.tokens.length).toBeGreaterThan(1)
    expect(sample.frames.length).toBeGreaterThan(0)
    expect(sample.tokens.map(token => token.text).join('').trim()).toBe(prompt)
    await expect(page.locator('.completion-text')).toHaveText(sample.frames.at(-1)!.text)
    expect(sample.frames[0].position.prompt).toBeDefined()
    measurements.push(sample.frames[0].position.prompt!.values)
  }
  expect(new Set(measurements).size).toBe(prompts.length)
  const latest = Array.from(captured.values()).at(-1)!
  const answer = latest.frames.at(-1)!.text
  const begin = Date.now()
  await page.getByRole('region', { name: 'Chat', exact: true }).getByRole('button', { name: 'Explore Inference', exact: false }).click()
  await expect(explorer.getByText('Inference Replay • 1.74×')).toBeVisible()
  await expect(explorer.locator('.explorer-prompt')).toContainText(prompts.at(-1)!)
  await expect(explorer.getByRole('heading', { name: 'Tokenization' })).toBeVisible()
  await expect(explorer.locator('.explorer-tokens li')).toHaveCount(latest.tokens.length)
  await expect(explorer.locator('.explorer-tokens li').first()).toContainText('ID ' + latest.tokens[0].id)
  await expect(explorer.getByRole('heading', { name: 'Embeddings' })).toBeVisible()
  await expect(explorer.getByRole('heading', { name: 'Self-attention' })).toBeVisible()
  await expect(explorer.locator('.explorer-weights li').first()).toBeVisible()
  await expect(explorer.getByRole('heading', { name: 'Transformer blocks' })).toBeVisible({ timeout: 8_000 })
  await expect(explorer.getByText('Residual output RMS')).toBeVisible()
  await expect(explorer.getByRole('heading', { name: 'Next-token prediction' })).toBeVisible({ timeout: 8_000 })
  await expect(explorer.locator('.selected-token')).toHaveText(tokenLabel(latest.frames[0].selected))
  const top = [...latest.frames[0].candidates].sort((a, b) => b.raw - a.raw)[0]
  await expect(explorer.locator('.prediction-row').first()).toContainText((top.raw * 100).toFixed(1) + '%')
  await expect(explorer.getByRole('heading', { name: 'Response generation' })).toBeVisible()
  await expect(explorer.locator('.explorer-response')).toContainText(answer, { timeout: 7_000 })
  await expect(explorer.getByRole('heading', { name: 'SYNAPSE V2' })).toBeVisible()
  await expect(explorer.locator('.explorer-credit')).toHaveText('Built by Sri Lalith Reddy')
  await expect(explorer.locator('.explorer-attribution')).toContainText('1.54B parameters')
  await expect(explorer.getByRole('progressbar')).toHaveAttribute('value', '45')
  const seconds = (Date.now() - begin) / 1000
  console.log('1.74× inference replay elapsed seconds', seconds)
  expect(seconds).toBeGreaterThan(25)
  expect(seconds).toBeLessThan(28)
  expect(generations).toBe(3)
  await shot(page, 'inference-credit')
  await page.keyboard.press('Escape')
  await expect(page.locator('.completion-text')).toHaveText(answer)
})

test('reconnects a closed WebSocket', async ({ page }) => {
  let connections = 0
  await page.routeWebSocket('**/ws', ws => {
    connections++
    const upstream = ws.connectToServer()
    if (connections === 1) {
      upstream.onMessage(message => {
        ws.send(message)
        if (String(message).includes('"model_ready"')) setTimeout(() => ws.close(), 300)
      })
    }
  })
  await page.goto('/')
  await expect(page.getByText(/^(Model ready|Inference captured)$/i)).toBeVisible({ timeout: 45_000 })
  await expect.poll(() => connections, { timeout: 10_000 }).toBeGreaterThan(1)
  await expect(page.getByText(/^(Model ready|Inference captured)$/i)).toBeVisible()
})
