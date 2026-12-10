import { readFileSync } from 'node:fs'
import { expect, test, type ConsoleMessage, type Page } from '@playwright/test'

const pricing = JSON.parse(
  readFileSync(new URL('../src/sandbox_data/pricing.json', import.meta.url), 'utf8'),
) as {
  data_fingerprint: string
  graph: { edges: { source: string; target: string }[] }
}

const scenarios = ['pricing', 'marketing', 'coupon', 'retention', 'policy'] as const

test.describe('DoFlow static sandbox workbench', () => {
  let consoleErrors: string[]
  let pageErrors: string[]

  test.beforeEach(({ page }: { page: Page }) => {
    consoleErrors = []
    pageErrors = []
    page.on('console', (message: ConsoleMessage) => {
      if (message.type() === 'error') consoleErrors.push(message.text())
    })
    page.on('pageerror', (error: Error) => pageErrors.push(error.message))
  })

  test.afterEach(() => {
    expect(consoleErrors, `console.error: ${consoleErrors.join(' | ')}`).toEqual([])
    expect(pageErrors, `pageerror: ${pageErrors.join(' | ')}`).toEqual([])
  })

  test('switches all five real scenarios and shows their distinct views', async ({ page }) => {
    await page.goto('/')
    await expect(page.getByTestId('causal-canvas')).toBeVisible()
    await expect(page.getByTestId('whatif-chart')).toBeVisible()

    for (const key of scenarios) {
      await page.getByTestId(`scenario-${key}`).click()
      await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
      await expect(page.getByTestId('rating-badge')).toBeVisible()
    }

    await page.getByTestId('scenario-retention').click()
    await expect(page.getByTestId('rating-badge')).toContainText('YELLOW')

    await page.getByTestId('scenario-policy').click()
    await expect(page.getByTestId('policy-event-chart')).toBeVisible()
    await expect(page.getByTestId('policy-sc-chart')).toBeVisible()
    await expect(page.getByTestId('policy-placebo')).toContainText('0.0400')

    await page.getByTestId('scenario-coupon').click()
    await expect(page.getByTestId('uplift-highlight')).toContainText('-2.56')
  })

  test('What-If slider changes the real KPI value', async ({ page }) => {
    await page.goto('/')
    const before = await page.getByTestId('whatif-kpi').innerText()
    await page.getByTestId('whatif-slider').fill('20')
    const after = await page.getByTestId('whatif-kpi').innerText()
    expect(after).not.toEqual(before)
    await expect(page.getByTestId('whatif-value')).toBeVisible()
  })

  test('edge selection, reversal and cycle guard are interactive', async ({ page }) => {
    await page.goto('/')
    await page.locator('.react-flow__edge').first().click({ force: true })
    await expect(page.getByTestId('edge-actions')).toBeVisible()
    await page.getByRole('button', { name: '锁定/解锁' }).click()
    await expect(page.getByTestId('edge-actions')).toHaveCount(0)

    const first = pricing.graph.edges[0]
    expect(first).toBeDefined()
    if (first === undefined) return
    const from = page.locator(`.react-flow__node[data-id="${first.target}"] .react-flow__handle.source`)
    const to = page.locator(`.react-flow__node[data-id="${first.source}"] .react-flow__handle.target`)
    await from.dragTo(to)
    await expect(page.getByTestId('cycle-toast')).toBeVisible()
  })

  test('renders real sensitivity contour and exports usable offline briefs', async ({ page }) => {
    await page.goto('/')
    await expect(page.getByTestId('sensitivity-chart')).toBeVisible()

    const markdown = await Promise.all([
      page.waitForEvent('download'),
      page.getByTestId('export-md').click(),
    ])
    expect(markdown[0].suggestedFilename()).toMatch(/\.md$/)
    const markdownText = readFileSync(await markdown[0].path(), 'utf8')
    expect(markdownText).toContain('DoFlow 决策简报')
    expect(markdownText).toContain(pricing.data_fingerprint)

    const html = await Promise.all([
      page.waitForEvent('download'),
      page.getByTestId('export-html').click(),
    ])
    expect(html[0].suggestedFilename()).toMatch(/\.html$/)
    const htmlText = readFileSync(await html[0].path(), 'utf8')
    expect(htmlText).toContain('<style>')
    expect(htmlText).not.toContain('https://')
    expect(htmlText).not.toContain('http://')
  })

  test('shows provenance evidence and switches to backend mode', async ({ page }) => {
    await page.goto('/')
    await page.getByTestId('provenance-chip').click()
    await expect(page.getByTestId('provenance-dialog')).toContainText(pricing.data_fingerprint)
    await page.getByRole('button', { name: '关闭' }).click()
    await page.getByTestId('mode-backend').click()
    await expect(page.getByTestId('csv-upload')).toBeVisible()
  })
})
