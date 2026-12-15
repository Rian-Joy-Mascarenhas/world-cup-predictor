// Install playwright and @axe-core/playwright into a development tools directory.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { chromium } = require('playwright');
const { AxeBuilder } = require('@axe-core/playwright');

(async () => {
  const root = path.resolve(__dirname, '..');
  const browser = await chromium.launch({
    headless: true,
    ...(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}),
  });
  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 1200 } });
    const page = await context.newPage();
    await page.goto(process.env.APP_URL || 'http://127.0.0.1:8501');
    await page.getByRole('combobox').first().waitFor({ timeout: 180000 });
    await page.getByText('Model performance & data coverage', { exact: true }).waitFor();
    const results = [];
    for (const [name, width] of [['desktop', 1440], ['tablet', 768], ['mobile', 360]]) {
      await page.setViewportSize({ width, height: 1200 });
      const dimensions = await page.evaluate(() => ({ content: document.documentElement.scrollWidth, viewport: innerWidth }));
      assert.equal(dimensions.content, dimensions.viewport, `Horizontal page overflow at ${width}px`);
      const audit = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa']).analyze();
      results.push({ name, width, dimensions, violations: audit.violations.map(item => ({ id: item.id, nodes: item.nodes.map(node => node.failureSummary) })) });
      const contentHeight = await page.locator('[data-testid="stMain"]').evaluate(element => element.scrollHeight);
      await page.setViewportSize({ width, height: Math.max(1200, contentHeight + 80) });
      await page.screenshot({ path: path.join(root, 'docs', `${name}.png`), fullPage: true });
    }
    await page.setViewportSize({ width: 1440, height: 1200 });
    for (const [label, team] of [['Home / Team 1', 'Austria'], ['Away / Team 2', 'Burundi']]) {
      await page.getByRole('combobox', { name: label, exact: true }).fill(team);
      await page.getByRole('option', { name: team, exact: true }).click();
    }
    await page.getByRole('button', { name: 'Forecast match', exact: true }).click();
    await page.locator('.fixture-title').filter({ hasText: 'Austria' }).waitFor();
    assert.match(await page.locator('.fixture-title').innerText(), /Burundi/);
    await page.getByText('Goal estimates & likely scorelines', { exact: true }).click();
    await page.getByText('Model performance & data coverage', { exact: true }).click();
    const expanded = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa']).analyze();
    results.push({ name: 'expanded forecast', violations: expanded.violations.map(item => ({ id: item.id, nodes: item.nodes.map(node => node.failureSummary) })) });
    for (const name of ['Head to head', 'Team comparison', 'World Cup fixtures']) {
      await page.getByRole('tab', { name, exact: true }).click();
      if (name === 'World Cup fixtures') {
        await page.getByRole('button', { name: 'Simulate fixture', exact: true }).click();
        await page.getByRole('tabpanel').filter({ has: page.locator('.fixture-title').filter({ hasText: 'Argentina' }) }).waitFor();
      }
      const audit = await new AxeBuilder({ page }).withTags(['wcag2a', 'wcag2aa', 'wcag21aa', 'wcag22aa']).analyze();
      results.push({ name, violations: audit.violations.map(item => ({ id: item.id, nodes: item.nodes.map(node => node.failureSummary) })) });
    }
    await page.getByRole('tab', { name: 'Match forecast', exact: true }).click();
    const input = page.getByRole('combobox', { name: 'Home / Team 1', exact: true });
    await input.focus();
    await page.keyboard.press('Tab');
    const focus = await page.evaluate(() => {
      const element = document.activeElement;
      const style = getComputedStyle(element);
      return { outline: style.outlineStyle, width: style.outlineWidth, color: style.outlineColor };
    });
    assert.notEqual(focus.outline, 'none', 'Keyboard focus must be visible');
    fs.writeFileSync(path.join(root, 'reports/accessibility.json'), JSON.stringify({ browser: await browser.version(), focus, checks: results }, null, 2) + '\n');
    for (const result of results) assert.deepEqual(result.violations, [], JSON.stringify(result));
    console.log('Browser interactions, keyboard focus, accessibility scans and three responsive screenshots passed.');
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
