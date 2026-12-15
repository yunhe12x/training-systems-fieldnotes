import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { runInNewContext } from 'node:vm'

const asset = ext => readFile(new URL('../docs/systems/determinism.' + ext, import.meta.url), 'utf8')
const api = runInNewContext(await asset('js') + '\n;({ poolWindows, poolForward, poolComponents, poolGather, poolDifference, numberedPlane })')
const { poolWindows, poolForward, poolComponents, poolGather, poolDifference, numberedPlane } = api

test('overlap and disjoint examples match the hand calculation', () => {
  for (const [n, m, expectedIntervals, sum, area, mean, incoming, gradient] of [
    [13, 6, [[0,3],[2,5],[4,7],[6,9],[8,11],[10,13]], 135, 9, 15, [1,2,7,8], 2],
    [8, 4, [[0,2],[2,4],[4,6],[6,8]], 94, 4, 23.5, [6], 1.5]
  ]) {
    const bins = poolWindows(n, m)
    assert.deepEqual(Array.from(bins, b => [b.start, b.end]), expectedIntervals)
    const y = poolForward(numberedPlane(n), bins)
    const g = numberedPlane(m)
    const terms = poolComponents(g, bins, 2, 2)
    const first = terms[0]
    assert.deepEqual({ ...y[first.i][first.j] }, { sum, area, mean })
    assert.deepEqual(Array.from(terms, ({i, j}) => g[i][j]), incoming)
    assert.equal(incoming.reduce((a, b) => a + b, 0) / area, gradient)
    assert.ok(Math.abs(poolGather(g, n)[2][2] - gradient) < 1e-14)
  }
})

test('gather agrees with analytic contributions and central differences at every input pixel', () => {
  for (const [n, m] of [[13, 6], [8, 4], [7, 3]]) {
    const x = numberedPlane(n)
    const bins = poolWindows(n, m)
    const g = numberedPlane(m)
    for (const values of [g, g.map(row => row.map(v => (v % 5) - 2))]) {
      const dx = poolGather(values, n)
      let sum = 0
      for (let r = 0; r < n; r++) {
        for (let c = 0; c < n; c++) {
          const terms = poolComponents(values, bins, r, c)
          assert.ok(terms.length > 0 && terms.length <= 4)
          const analytic = terms.reduce((a, b) => a + b.gradient, 0)
          const actual = dx[r][c]
          assert.ok(Math.abs(actual - analytic) < 1e-12)
          assert.ok(Math.abs(actual - poolDifference(x, values, bins, r, c)) < 1e-8)
          sum += actual
        }
      }
      assert.ok(Math.abs(sum - values.flat().reduce((a, b) => a + b, 0)) < 1e-10)
    }
  }
})

test('FP32 additions of the same terms can round differently', () => {
  const a = 2 ** 24
  const f = Math.fround
  assert.equal(f(f(a + 1) - a), 0)
  assert.equal(f(f(a - a) + 1), 1)
})

test('case anchors resolve and exercise the same shapes as the article', async () => {
  const html = await asset('html')
  const ids = [...html.matchAll(/\bid="([^"]+)"/g)].map(m => m[1])
  assert.equal(new Set(ids).size, ids.length)
  for (const [, hash] of html.matchAll(/href="#([^"]+)"/g)) assert.ok(ids.includes(hash))
  assert.deepEqual([...html.matchAll(/data-shape="(\d+)"/g)].map(m => +m[1]), [13, 8])
  for (const link of ['debugging.html','precision.html','parity.html','https://yunhe12x.github.io/post-training-101/?lang=zh#robotics']) {
    assert.ok(html.includes('href="' + link + '"'))
  }
})
