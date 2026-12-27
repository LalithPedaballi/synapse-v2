import { expect, test } from '@playwright/test'
import type { Page } from '@playwright/test'

const gallery = process.env.SYNAPSE_GALLERY
const shot = async (page: Page, name: string) => {
  if (gallery) await page.screenshot({ path: `${gallery}/${name}.png`, animations: 'disabled' })
}

async function ready(page: Page) {
  await page.goto('/')
  await expect(page.getByText('Model ready', { exact: false })).toBeVisible({ timeout: 45_000 })
  const picker = page.getByRole('combobox', { name: 'Language model' })
  if (await picker.inputValue() !== 'gpt2') {
    await picker.selectOption('gpt2')
    await expect(page.getByText('Model ready', { exact: false })).toBeVisible({ timeout: 45_000 })
    await expect(picker).toHaveValue('gpt2')
  }
  await expect(page.locator('canvas')).toBeVisible()
}

async function generate(page: Page, prompt: string, wait = true) {
  await page.getByRole('textbox', { name: 'PROMPT', exact: true }).fill(prompt)
  await page.getByRole('button', { name: 'Play', exact: true }).click()
  await expect(page.locator('.completion-text')).toContainText(prompt, { timeout: 30_000 })
  if (wait) await expect(page.getByText('Model ready', { exact: false })).toBeVisible({ timeout: 30_000 })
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
      return Boolean(box && box.width > width * .68 && box.height > height * .60)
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
  await expect(page.getByText('Model ready', { exact: false })).toBeVisible({ timeout: 30_000 })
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

test('full 45-second recorded demo, pause, restart and presentation', async ({ page }) => {
  await ready(page)
  await page.getByRole('button', { name: 'Cinematic demo (D)' }).click()
  await expect(page.getByText('Inside GPT-2 Research Mode', { exact: true })).toBeVisible({ timeout: 35_000 })
  await page.getByRole('button', { name: 'Pause demo' }).click()
  await expect(page.getByRole('button', { name: 'Resume demo' })).toBeVisible()
  const png = page.waitForEvent('download')
  await page.getByRole('button', { name: 'Save scene screenshot' }).click()
  expect((await png).suggestedFilename()).toMatch(/^synapse-.+\.png$/)
  await page.getByRole('button', { name: 'Restart demo' }).click()
  await expect(page.getByText('The residual stream', { exact: true })).toBeVisible({ timeout: 25_000 })
  await shot(page, '07-cinematic')
  await expect(page.getByText('Causal self-attention', { exact: true })).toBeVisible({ timeout: 15_000 })
  await expect(page.locator('.demo-data .heatmap')).toBeVisible({ timeout: 10_000 })
  await expect(page.getByText('Next-token distribution', { exact: true })).toBeVisible({ timeout: 15_000 })
  await expect(page.getByText('Inside a 124M parameter transformer', { exact: true })).toBeVisible({ timeout: 15_000 })
  await expect(page.getByText('45 / 45s', { exact: false })).toBeVisible({ timeout: 8_000 })
  await page.getByRole('button', { name: 'Exit demo' }).click()
  await page.getByRole('button', { name: 'Toggle fullscreen' }).click()
  await expect.poll(() => page.evaluate(() => !!document.fullscreenElement)).toBe(true)
  await page.keyboard.press('h')
  await shot(page, '08-presentation')
})

test('film replays the completed Qwen answer and shows the cinematic credit', async ({ page }) => {
  let generations = 0
  page.on('websocket', socket => {
    socket.on('framesent', ({ payload }) => {
      if (typeof payload === 'string' && JSON.parse(payload).action === 'generate') generations++
    })
  })
  await page.goto('/')
  const ready = page.getByText('Model ready', { exact: false })
  await expect(ready).toBeVisible({ timeout: 45_000 })
  const picker = page.getByRole('combobox', { name: 'Language model' })
  if (await picker.inputValue() !== 'qwen') {
    await picker.selectOption('qwen')
    await expect(ready).toBeVisible({ timeout: 45_000 })
  }

  const prompt = 'What planet do we live on? Answer in one sentence.'
  await page.getByRole('textbox', { name: 'PROMPT', exact: true }).fill(prompt)
  await page.getByRole('button', { name: 'Play', exact: true }).click()
  const completion = page.locator('.completion-text')
  await expect(completion).toContainText('Earth', { timeout: 30_000 })
  await expect(ready).toBeVisible({ timeout: 30_000 })
  const answer = await completion.innerText()
  expect(generations).toBe(1)

  await page.getByRole('button', { name: 'Cinematic demo (D)' }).click()
  await expect(page.getByText('Inside Qwen Chat Mode', { exact: true })).toBeVisible()
  const caption = page.locator('.demo-caption')
  await expect(caption.locator('p')).toHaveText(prompt, { timeout: 12_000 })
  await expect(caption.locator('p')).toHaveText(answer, { timeout: 42_000 })
  await expect(caption.getByRole('heading', { name: 'SYNAPSE V2', exact: true })).toBeVisible({ timeout: 8_000 })
  await expect(caption.locator('p')).toHaveText('Inside a 1.54B parameter transformer')
  await expect(caption.locator('.film-credit')).toHaveText('Visualization by Sri Lalith Reddy · © 2026')
  expect(generations).toBe(1)
  await shot(page, 'film-credit')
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
  await expect(page.getByText('Model ready', { exact: false })).toBeVisible({ timeout: 45_000 })
  await expect.poll(() => connections, { timeout: 10_000 }).toBeGreaterThan(1)
  await expect(page.getByText('Model ready', { exact: false })).toBeVisible()
})
