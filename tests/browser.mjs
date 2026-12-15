import assert from 'node:assert/strict'
import { chromium } from 'playwright-core'
import { checkTrainingBook } from './training-browser.mjs'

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
    page.on('requestfailed', (req) => failures.push([req.url(), req.failure()?.errorText, page.url()]))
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
    await page.waitForURL('**/systems/cluster.html')
    await checkWidth()
    const decision = () => pick('#decision').getAttribute('data-state')
    assert.equal(await decision(), 'Fragmented')
    await click('[data-quota="4"]')
    assert.equal(await decision(), 'Quota')
    assert.ok(await pick('[data-policy=Reclaim]').isDisabled())
    await click('[data-quota="8"]')
    for (const [key, waiting, nodes] of [
      ['Reclaim', 'AwaitRelease', ['A01', 'A02']], ['Remote', 'AwaitData', ['B02', 'B03']],
    ]) {
      await click('[data-policy=' + key + ']')
      assert.equal(await decision(), waiting)
      assert.equal(await pick('.chosen').count(), 0)
      await pick('#confirmed').check()
      assert.equal(await decision(), 'Place')
      assert.deepEqual(await pick('.chosen b').allTextContents(), nodes)
      await checkWidth()
    }
    await click('a[href="cluster-sources.html#scheduler"]')
    await click('[data-layout=split]')
    assert.match(await pick('#verdict').textContent(), /节点准入/)
    await click('[data-layout=aligned]')
    assert.match(await pick('#verdict').textContent(), /容器启动/)
    await click('.deep-brand')
    await page.waitForURL('**/systems/cluster.html#scheduling')
    await click('a[href="node-runtime.html#network"]')
    await click('[data-route=native]')
    await click('[data-transport=gdr]')
    assert.equal(await pick('#channel').textContent(), 'GDR')
    await click('a[href="cluster.html#observability"]')
    await page.waitForURL('**/systems/cluster.html#observability')
    await click('.deep-brand')
    await page.waitForURL('**/index.html#case-study')
    await pick('.logo img').evaluate(image => image.decode())
    await click('.ctas a[href="#frameworks"]')
    await page.waitForURL('**#frameworks')
    if (width <= 800) await click('.menu')
    await click('nav a[href="#stages"]')
    await page.waitForURL('**#stages')
    assert.equal(await pick('#loss-global').textContent(), '2.400')
    await pick('#valid-b').press('End')
    assert.equal(await pick('#loss-global').textContent(), '3.000')
    await click('#midtraining')
    await pick('#mid-lab').waitFor()
    assert.equal(await pick('#replicas').textContent(), '8')
    await click('[data-window="131072"]')
    await click('[data-cp="8"]')
    assert.equal(await pick('#seq-count').textContent(), '32')
    assert.equal(await pick('#accum').textContent(), '8')
    await checkWidth()
    await click('#mid-lab .contract summary')
    await checkWidth()
    await click('#apply-mesh')
    await page.waitForURL('**#architecture')
    assert.equal(await pick('#dp').textContent(), '4')
    assert.match(await pick('#mesh-telemetry').textContent(), /GBS=32/)
    await click('#reset')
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
    assert.equal(await pick('.node-info h3').textContent(), '回归评测')
    await checkWidth()
    await click('#views button:first-child')
    if (width <= 800) await click('.menu')
    await click('nav a[href="#algorithms"]')
    for (const [key, expected] of [['zero', '5.5 GB'], ['gqa', '32 MiB'], ['moe', '1,024'], ['rope', '1']]) {
      await click('[data-alg=' + key + ']')
      assert.equal(await pick('#alg-value-a').textContent(), expected)
      const before = await pick('#alg-effect').textContent()
      await click('#alg-params button:last-child')
      assert.notEqual(await pick('#alg-effect').textContent(), before)
      await checkWidth()
    }
    await click('#alg-chapter')
    await pick('.matrix').waitFor()
    await close()
    if (width <= 800) await click('.menu')
    await click('nav a[href="#stages"]')
    for (const stage of ['pre', 'mid']) {
      await click('.stage.' + stage)
      await click('#' + stage + '-lab a[href="#stage/' + stage + '"]')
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
    assert.equal(await pick('#entries .post').count(), 0)
    await click('[data-filter=pre]')
    assert.equal(await pick('#entries .pre').count(), 3)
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
    for (const id of ['rollout', 'sft-loss']) links.push(root + '#note/' + id)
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
      await page.waitForURL(/#note\/(rollout|sft-loss)$/.test(url) ? '**#post-training' : '**#notes')
    }
    await page.goto(root + '#stage/post')
    await pick('#reader[open]').waitFor()
    assert.match(await pick('#reader .next').getAttribute('href'), /post-training-101\/\?lang=zh#loop/)
    await close()
    await page.goto(root + '#note/context')
    await click('#reader a[href="#architecture"]')
    assert.ok(!(await pick('#reader').isVisible()))
    await page.waitForURL('**#architecture')

    await click('.hero-specs a[href="systems/index.html"]')
    await page.waitForURL('**/systems/index.html')
    assert.equal(await pick('.chapter-card').count(), 6)
    assert.match(await pick('.proof-grid').textContent(), /82%/)
    await click('[data-workload=mid]')
    await click('#flow-map button:nth-child(2)')
    assert.match(await pick('#flow-detail').textContent(), /varlen_offsets/)
    await click('[data-incident=data]')
    assert.match(await pick('#incident').textContent(), /46/)
    await checkWidth()

    const chapterLinks = await pick('.chapter-card').evaluateAll((list) => list.map((a) => a.href))
    chapterLinks.push(await pick('a[href="speculative.html"]').evaluate((a) => a.href))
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
    await checkTrainingBook(page, root, checkWidth)
    await page.goto(root)
    await click('.hero-specs a[href="systems/debugging.html"]')
    await checkWidth()
    for (const id of ['ebpf','fusion','parity','determinism']) {
      await click('.dossiers h2 a[href="'+id+'.html"]')
      await page.waitForURL('**/systems/'+id+'.html')
      await checkWidth()
      if(id==='ebpf'){
        await click('#sample + p + details summary')
        assert.match(await pick('#sample + p + details pre').first().textContent(), /@duration_us = hist/)
        await checkWidth()
        await click('[data-mode=loss]')
        assert.match(await pick('#unknown').textContent(),/8,100/)
      }else if(id==='fusion'){
        await pick('#constant').check()
        assert.equal(Number(await pick('#max-error').textContent()),0)
        assert.match(await pick('#leak').textContent(),/2\.181/)
        await click('label:has(input[value="stride"])')
        assert.equal(Number(await pick('#leak').textContent()),0)
      }else if(id==='parity'){
        assert.equal(await pick('.formula .katex').count(), await pick('.formula').count())
        assert.equal(await pick('.katex-error').count(),0)
        for (const name of ['defaults','aligned','eager','fp32','epsilon','restart']) {
          await click('[data-test="'+name+'"]')
          assert.equal(await pick('#tensors tbody tr').count(),12)
          if(name==='restart')assert.deepEqual(await pick('#tensors .focus td').allTextContents(),['9','1'])
          await pick('#time').press('End')
          assert.equal(await pick('#step').textContent(),'16 / 16')
          await checkWidth()
        }
        await click('[data-vjp="0"]')
        assert.match(await pick('#v-result').textContent(),/最大误差 0　/)
        await click('[data-vjp="2"]')
        assert.match(await pick('#v-result').textContent(),/0\.5625/)
      }else{
        await click('[data-shape="8"]')
        assert.equal(await pick('#pool-row').getAttribute('max'),'7')
      }
      await pick('a[href="debugging.html"]').first().click()
      await page.waitForURL('**/systems/debugging.html')
    }
    await click('.deep-brand')
    await page.waitForURL('**/index.html#debugging')
    await page.keyboard.press('Control+k')
    for(const [q,target] of [['壁仞','fusion'],['确定性','determinism'],['ebpf','ebpf'],['JAX','parity']]){
      await pick('#query').fill(q)
      assert.equal(await pick('#results a').first().getAttribute('href'),'systems/'+target+'.html')
    }
    await page.keyboard.press('Enter')
    await page.waitForURL('**/systems/parity.html')
    await page.evaluate(()=>document.fonts.ready)
    await page.close()
    console.log('OK · ' + width + 'px · ' + links.length + ' notes · ' + chapterLinks.length + ' chapters · Training 101 · 15 source paths')
  }
  assert.deepEqual(failures, [])
} finally {
  await browser.close()
}
