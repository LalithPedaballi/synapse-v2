import { expect, test } from '@playwright/test'
import type { Page } from '@playwright/test'

const gallery = process.env.SYNAPSE_UPGRADE_GALLERY
const shot = async (page: Page, name: string) => {
  if (gallery) await page.screenshot({ path: `${gallery}/${name}.png`, animations: 'disabled' })
}

test('manual presentation keeps the camera available and replays real token traces', async ({ page }) => {
  test.setTimeout(245_000)
  const errors: string[] = []
  const decoded: { modelKey: string; tokensPerSecond: number; latency: number; text: string; memory: { peakRss: number; acceleratorAllocated: number } }[] = []
  let requests = 0
  page.on('pageerror', error => errors.push(error.message))
  page.on('console', msg => { if (msg.type() === 'error') errors.push(msg.text()) })
  page.on('websocket', socket => {
    socket.on('framesent', event => {
      if (typeof event.payload === 'string' && event.payload.includes('"action":"generate"')) requests++
    })
    socket.on('framereceived', event => {
      if (typeof event.payload !== 'string') return
      const message = JSON.parse(event.payload)
      if (message.event === 'token_step') decoded.push(message.data)
    })
  })
  await page.setViewportSize({ width: 1920, height: 1080 })
  await page.goto('/')
  await expect(page.getByText('Model ready', { exact: false })).toBeVisible({ timeout: 75_000 })
  const picker = page.getByRole('combobox', { name: 'Language model' })
  if (await picker.inputValue() !== 'qwen') {
    await picker.selectOption('qwen')
    await expect(page.getByText('Model ready', { exact: false })).toBeVisible({ timeout: 45_000 })
  }
  await expect(picker).toHaveValue('qwen')
  await page.getByRole('button', { name: 'Performance inspector' }).click()
  await expect.poll(async () => Number((await page.locator('.fps strong').innerText()).split(' ')[0])).toBeGreaterThan(25)
  console.log('Workstation FPS and geometry:', await page.locator('.fps').innerText(), await page.locator('.perf-popover').innerText())
  await page.getByRole('button', { name: 'Performance inspector' }).click()
  await shot(page, '02-research-after')
  await page.keyboard.press('p')
  const promptBox = page.getByRole('textbox', { name: 'PROMPT', exact: true })
  await expect(promptBox).toBeVisible()
  await page.waitForTimeout(1100)
  const presentationFps = await page.evaluate(() => new Promise<number>(resolve => {
    let frames = 0
    const start = performance.now()
    function sample(now: number) {
      frames++
      if (now - start >= 1050) resolve(Math.round(frames * 1000 / (now - start)))
      else requestAnimationFrame(sample)
    }
    requestAnimationFrame(sample)
  }))
  console.log('Presentation browser FPS at 1920×1080:', presentationFps)
  await shot(page, '03-idle-presentation')
  const prompts = ['Why is the sky blue? Answer in one sentence.', 'What is a neural network?', 'What is the capital of France?', 'Hello, my name is Lalith.']
  const captures = ['05-tokenization', '06-embeddings', '07-attention', '08-layers', '09-prediction', '10-response']
  const headings = ['Tokenization', 'Embeddings', 'Self-attention', 'Processing layer', 'Next-token prediction', 'Response complete']
  for (const [index, prompt] of prompts.entries()) {
    const offset = decoded.length
    await promptBox.fill(prompt)
    await expect(page.locator('.presentation-stage')).toHaveCount(0)
    expect(requests).toBe(index)
    if (!index) await shot(page, '04-manual-prompt')
    if (index) await page.getByRole('combobox', { name: 'Presentation speed' }).selectOption('2')
    const viewBefore = await page.locator('.world-label').first().evaluate(el => (el as HTMLElement).style.transform)
    const start = Date.now()
    await page.getByRole('button', { name: 'Play', exact: true }).click()
    for (const [stage, title] of headings.entries()) {
      await expect(page.locator('.presentation-stage h2')).toContainText(title, { timeout: 60_000 })
      if (!index) {
        if (stage === 3) await page.waitForTimeout(2300)
        await shot(page, captures[stage])
      }
      if (stage === 2) {
        const transform = await page.locator('.world-label').first().evaluate(el => (el as HTMLElement).style.transform)
        const coordinate = (css: string) => css.match(/-?\d+\.?\d*/g)?.slice(1, 3).map(Number) ?? []
        const before = coordinate(viewBefore), during = coordinate(transform)
        expect(before.length).toBe(2)
        expect(Math.hypot(during[0] - before[0], during[1] - before[1])).toBeLessThan(1.2)
        await page.getByRole('button', { name: 'Pause presentation' }).click()
        await expect(page.getByText('PLAYBACK PAUSED')).toBeVisible()
        const box = await page.locator('canvas').boundingBox()
        expect(box).toBeTruthy()
        await page.mouse.move(box!.x + box!.width * .55, box!.y + box!.height * .49)
        await page.mouse.down()
        await page.mouse.move(box!.x + box!.width * .57, box!.y + box!.height * .50, { steps: 7 })
        await page.mouse.up()
        await expect.poll(() => page.locator('.world-label').first().evaluate(el => (el as HTMLElement).style.transform)).not.toBe(transform)
        await page.getByRole('button', { name: 'Resume presentation' }).click()
      }
      if (stage === 4) await expect(page.getByLabel('Live probabilities').locator('.prediction-row')).toHaveCount(5)
    }
    const answer = await page.getByLabel('Generated response').locator('p').innerText()
    await expect(page.locator('.presentation-ui')).not.toContainText(/<\|im_(?:start|end)\|>|<tool_call>/)
    await expect(page.locator('.presentation-response')).toBeInViewport()
    if (!index) {
      await page.getByRole('button', { name: 'Expand generated text' }).click()
      await expect(page.getByRole('dialog', { name: 'Full generated response' })).toContainText(answer)
      await page.getByRole('button', { name: 'Close response' }).click()
    }
    const result = decoded.at(-1)!
    expect(answer.length).toBeGreaterThan(10)
    expect(answer).not.toContain(prompt)
    expect(answer).not.toContain('<|im_start|>')
    expect(result.text).toBe(answer)
    expect(decoded.slice(offset).every(frame => frame.modelKey === 'qwen')).toBe(true)
    console.log(JSON.stringify({ prompt, answer, elapsedSecondsIncludingPause: (Date.now() - start) / 1000,
      generated: decoded.length - offset, tokensPerSecond: result.tokensPerSecond, latency: result.latency, memory: result.memory }))
    if (!index) {
      await page.getByRole('button', { name: 'Reset view (0)' }).click()
      await page.waitForTimeout(750)
      await page.getByRole('button', { name: 'Fullscreen (F)' }).click()
      await expect.poll(() => page.evaluate(() => Boolean(document.fullscreenElement))).toBe(true)
      await shot(page, '11-fullscreen')
    }
    await page.getByRole('combobox', { name: 'Presentation speed' }).selectOption(index ? '2' : '1')
    const replayStart = Date.now()
    await page.getByRole('button', { name: 'Replay captured computation' }).click()
    await expect(page.locator('.presentation-stage h2')).toContainText('Tokenization')
    expect(requests).toBe(index + 1)
    if (!index) {
      await expect(page.locator('.presentation-stage h2')).toContainText('Response complete', { timeout: 35_000 })
      const replaySeconds = (Date.now() - replayStart) / 1000
      console.log('1× captured playback elapsed seconds', replaySeconds)
      expect(replaySeconds).toBeGreaterThan(21)
      expect(replaySeconds).toBeLessThan(30)
      await expect(page.getByLabel('Generated response').locator('p')).toHaveText(answer)
    }
    await page.getByRole('button', { name: 'Reset presentation' }).click()
    await expect(promptBox).toHaveValue('')
    await expect(page.getByLabel('Generated response')).toHaveCount(0)
  }
  for (const [width, height] of [[1440, 900], [1280, 800]]) {
    await page.setViewportSize({ width, height })
    await expect(promptBox).toBeInViewport()
  }
  expect(errors).toEqual([])
})
