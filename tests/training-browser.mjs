import assert from 'node:assert/strict'

const upstream = {
  megatron: 'NVIDIA/Megatron-LM',
  deepspeed: 'deepspeedai/DeepSpeed',
  fsdp2: 'pytorch/pytorch',
}

export async function checkTrainingBook(page, root, checkWidth) {
  const pick = selector => page.locator(selector)
  const text = selector => pick(selector).textContent()
  const book = new URL('systems/training-101.html', root)
  await page.goto(book.href)
  await checkWidth()
  const formulas = await pick('.math').count()
  assert.ok(formulas > 0)
  assert.equal(await pick('.math .katex').count(), formulas)
  assert.equal(await pick('.katex-error').count(), 0)
  await page.evaluate(() => document.fonts.ready)
  const overflowing = await pick('.math').evaluateAll(nodes => nodes
    .filter(node => node.scrollWidth > node.clientWidth)
    .map(node => node.querySelector('annotation')?.textContent))
  assert.deepEqual(overflowing, [])
  const gradients = () => pick('#gradient-results tr td:nth-child(3)').allTextContents()
  const expected = ['+0.0417', '+0.0625', '-0.2000']
  assert.deepEqual(await gradients(), expected)
  await pick('#logit').press('End')
  assert.ok((await gradients()).every(value => Number(value) > 0))
  await pick('#reset-z').click()
  assert.deepEqual(await gradients(), expected)
  assert.equal(await text('#full-input'), '2,816 / 4,096')
  assert.equal(await text('#attn-pairs'), '3,966,336')
  const shares = () => pick('#shares b').allTextContents()
  const baseline = await shares()
  await pick('[data-control=frames] button:last-child').click()
  assert.equal(await text('#answer-count'), '0 / 128')
  const long = await shares()
  assert.equal(long[0], baseline[0])
  assert.notEqual(long[1], baseline[1])
  await pick('[data-control=window] button:last-child').click()
  assert.equal(await text('#answer-count'), '128 / 128')
  assert.deepEqual(await shares(), long, 'mixture uses the full untruncated example')
  await pick('#mix').press('End')
  assert.equal((await shares())[0], '90.0%')
  await pick('#start-step').press('Home')
  assert.equal(await text('#act-valid'), '16 × 14 = 224')
  assert.match(await text('#future-valid'), /有效/)
  await pick('#start-step').press('End')
  assert.equal(await text('#act-valid'), '1 × 14 = 14')
  assert.equal(await pick('#chunk-strip span.active').count(), 1)
  assert.match(await text('#future-valid'), /越界/)
  await checkWidth()

  // Enter via the public teaching chapter, then exercise all 15 interactive paths.
  await pick('a[href="sources.html?framework=deepspeed#loss"]').first().click()
  await page.waitForURL('**/sources.html?framework=deepspeed#loss')
  const active = () => pick('[data-fw][aria-pressed=true]').getAttribute('data-fw')
  assert.equal(await active(), 'deepspeed')
  const revisions = new Map()
  for (const issue of ['loss', 'shard', 'context', 'communication', 'checkpoint']) {
    await pick('[data-issue="' + issue + '"]').click()
    await pick('#' + issue + '[aria-current=true]').waitFor()
    for (const [key, repo] of Object.entries(upstream)) {
      await pick('[data-fw="' + key + '"]').click()
      assert.equal(await active(), key)
      const url = new URL(page.url())
      assert.equal(url.searchParams.get('framework'), key)
      assert.equal(url.hash, '#' + issue)
      assert.equal(await pick('#permalink').evaluate(a => a.href), url.href)
      await checkWidth()
      const sources = await pick('#symbols a').evaluateAll(links => links.map(a => a.href))
      assert.ok(sources.length >= 3)
      for (const href of sources) {
        const [, sha, start, end] = href.match(
          new RegExp('^https://github[.]com/' + repo + '/blob/([0-9a-f]{40})/.+[.]py#L([1-9][0-9]*)-L([1-9][0-9]*)$'),
        ) || []
        assert.ok(sha && Number(start) <= Number(end), href)
        if (!revisions.has(key)) revisions.set(key, sha)
        assert.equal(sha, revisions.get(key), 'all paths for a framework must use the same checkout')
      }
    }
  }
  await page.goBack()
  assert.equal(await active(), 'deepspeed')
  await page.goForward()
  assert.equal(await active(), 'fsdp2')
  await page.reload()
  assert.equal(await active(), 'fsdp2')
  assert.equal(await pick('[data-issue][aria-current]').getAttribute('data-issue'), 'checkpoint')
  await pick('#loss').click()
  await pick('#lab[href="training-101.html#gradient"]').click()
  await page.waitForURL(book.href + '#gradient')
  await pick('#gradient').waitFor()
}
