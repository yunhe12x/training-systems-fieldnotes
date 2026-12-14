import assert from 'node:assert/strict'
import { chromium } from 'playwright-core'

const root = process.env.SITE_URL || new URL('../docs/index.html', import.meta.url).href
const browser = await chromium.launch({ channel: process.env.BROWSER_CHANNEL || 'msedge' })
const failures = []
try {
  for (const width of [1440, 1024, 390, 320]) {
    const page = await browser.newPage({ viewport: { width, height: 880 }, reducedMotion: 'reduce' })
    page.setDefaultTimeout(3000)
    page.setDefaultNavigationTimeout(20000)
    page.on('response', (response) => {
      if (response.status() >= 400) failures.push(response.status() + ' ' + response.url())
    })
    page.on('pageerror', (error) => failures.push(error.message))
    page.on('requestfailed', (req) => failures.push(req.url()))
    const pick = (selector) => page.locator(selector)
    const click = (selector) => pick(selector).click()
    const checkWidth = async () => {
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width)
      assert.ok(
        await page.evaluate(() =>
          [...document.querySelectorAll('dialog[open],.experiment,.lab,.map')].every(
            (e) => e.scrollWidth <= e.clientWidth + 1,
          ),
        ),
        'overflow at ' + width + ' ' + page.url(),
      )
    }
    const close = async () => {
      await page.keyboard.press('Escape')
      await pick('dialog[open]').waitFor({ state: 'detached' })
    }
    await page.goto(root)
    await checkWidth()
    await click('#motion')
    assert.equal(await pick('#motion').getAttribute('title'), '暂停数据流')
    await click('#motion')
    await click('#enlarge')
    assert.ok(await pick('#detail').isVisible())
    await close()
    await click('.primary')
    await pick('#architecture').waitFor()
    assert.equal(await pick('.gpu').count(), 1024)
    await click('[data-axis=DP]')
    assert.equal(await pick('.lit').count(), 15)
    await click('[data-key=CP]:last-child')
    assert.equal(await pick('#dp').textContent(), '4')
    await click('[data-rank="1023"]')
    assert.equal(await pick('#rank-value').textContent(), '1023')
    await click('#reset')
    assert.equal(await pick('#rank-value').textContent(), '0')
    await click('#views button:last-child')
    await click('.graph button:last-child')
    assert.equal(await pick('.node-info h3').textContent(), '评测发布')
    await checkWidth()
    await click('#views button:first-child')
    if (width <= 800) await click('.menu')
    await click('nav a[href="#stages"]')
    for (const stage of ['pre', 'mid', 'post']) {
      await click('.stage.' + stage)
      assert.equal(await pick('#reader .flow button').count(), 4)
      const first = await pick('#step').textContent()
      await click('.flow button:last-child')
      assert.notEqual(await pick('#step').textContent(), first)
      await checkWidth()
      await click('#reader .entry:first-of-type')
      assert.ok(page.url().includes('#note/'))
      await checkWidth()
      await close()
    }
    await click('[data-filter=post]')
    assert.ok((await pick('#entries .post').count()) >= 2)
    assert.equal(await pick('#entries .mid').count(), 0)
    await click('[data-filter=all]')
    await page.keyboard.press('Control+k')
    await pick('#query').fill('no-such-token')
    assert.equal(await pick('#results .entry').count(), 0)
    await pick('#query').fill('cu_seqlens')
    assert.equal(await pick('#results .entry').count(), 1)
    await page.keyboard.press('Enter')
    await pick('.matrix').waitFor()
    assert.equal(await pick('.matrix .cross').count(), 6)
    await click('.experiment button:last-child')
    assert.equal(await pick('.matrix .cross').count(), 0)
    await close()
    const links = await pick('#entries a').evaluateAll((list) => list.map((a) => a.href))
    for (const url of links) {
      await page.goto(url)
      await pick('#reader[open]').waitFor()
      await checkWidth()
      if (await pick('.plot').count()) {
        const before = await pick('.plot').textContent()
        await click('.experiment button:last-child')
        assert.notEqual(await pick('.plot').textContent(), before)
      }
      await click('#reader .dismiss')
      await page.waitForURL('**#notes')
    }
    await page.goto(root + '#note/context')
    await click('#reader a[href="#architecture"]')
    assert.ok(!(await pick('#reader').isVisible()))
    await page.waitForURL('**#architecture')

    await click('.ctas a[href="systems/index.html"]')
    await page.waitForURL('**/systems/index.html')
    assert.equal(await pick('.chapter-card').count(), 4)
    assert.match(await pick('.proof-grid').textContent(), /82%/)
    await click('[data-workload=post]')
    await click('#flow-map button:nth-child(2)')
    assert.match(await pick('#flow-detail').textContent(), /behavior_logp/)
    await click('[data-incident=data]')
    assert.match(await pick('#incident').textContent(), /46/)
    await checkWidth()

    const chapterLinks = await pick('.chapter-card').evaluateAll((list) => list.map((a) => a.href))
    for (const url of chapterLinks) {
      const response = await page.goto(url)
      assert.ok(response?.ok())
      assert.equal(await pick('main h1').count(), 1)
      await checkWidth()
      const anchors = await pick('.deep-nav a[href^="#"]').evaluateAll((list) =>
        list.every((a) => !!document.getElementById(a.hash.slice(1))),
      )
      assert.ok(anchors, 'broken section anchor in ' + url)
      if (url.endsWith('/fabric.html')) {
        assert.match(await pick('#budget-efficiency').textContent(), /82%/)
        await pick('#cross-domain-ms').press('End')
        assert.match(await pick('#budget-step').textContent(), /123 ms/)
        assert.match(await pick('#budget-efficiency').textContent(), /66\.7%/)
      } else if (url.endsWith('/data.html')) {
        await pick('#data-cache').press('Home')
        assert.match(await pick('#data-result').textContent(), /22 GiB\/s/)
      } else if (url.endsWith('/precision.html')) {
        await pick('#logit-gap').press('Home')
        assert.equal(await pick('#correct-value').textContent(), await pick('#fault-value').textContent())
      } else if (url.endsWith('/speculative.html')) {
        await click('#verify-next')
        assert.equal(await pick('.token.rejected').count(), 1)
        await click('#verify-next')
        assert.equal(await pick('#commit-row .token').count(), 3)
        await click('[data-mode=all]')
        await click('#verify-next')
        await click('#verify-next')
        assert.equal(await pick('#commit-row .token').count(), 5)
        await pick('#probability').press('Home')
        assert.match(await pick('#gain-result').textContent(), /0\.50×/)
      }
    }
    await page.close()
    console.log('OK · ' + width + 'px · ' + links.length + ' notes · ' + chapterLinks.length + ' chapters')
  }
  assert.deepEqual(failures, [])
} finally {
  await browser.close()
}
