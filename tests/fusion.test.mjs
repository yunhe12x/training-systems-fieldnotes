import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { runInNewContext } from 'node:vm'

const script = await readFile(new URL('../docs/systems/fusion.js', import.meta.url), 'utf8')
const run = runInNewContext(script + '\nswigluCase')
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-9, a + ' vs ' + b)

test('packed SwiGLU changes another token even when all forward values happen to agree', () => {
  const probe = run(2, 8, 'flat', false)
  assert.deepEqual([...probe.expected], [16, 24])
  assert.deepEqual([...probe.actual], [8, 16])
  near(probe.reference, 6 / (1 + Math.exp(-2)))
  near(probe.output, -2 / (1 + Math.E))
  near(probe.delta, 2)
  const masked = run(2, 8, 'flat', true)
  near(masked.maxError, 0)
  assert.ok(masked.leak > 2 && masked.delta > 4)
})

test('54 layouts, sizes and fixtures preserve the expected token dependencies', () => {
  for (const t of [1, 2, 4]) {
    for (const h of [7, 8, 9]) {
      for (const mode of ['flat', 'stride', 'copy']) {
        for (const constant of [false, true]) {
          const probe = run(t, h, mode, constant)
          const broken = t > 1 && mode === 'flat'
          assert.equal(probe.maxError > 0, broken && !constant)
          assert.equal(probe.leak === null, t === 1)
          assert.equal(probe.delta === null, t === 1)
          assert.equal(Boolean(probe.delta), broken)
          assert.equal(Boolean(probe.leak), broken)
          assert.equal(probe.x.length, 2 * t * h)
          for (const idx of probe.actual) assert.ok(idx >= 0 && idx < probe.x.length)
          if (t === 1) continue
          const response = bump => {
            const [g, u] = probe.actual
            const input = [...probe.x]
            input[h] += bump
            return input[u] * input[g] / (1 + Math.exp(-input[g]))
          }
          near(probe.delta, response(2) - response(0))
          near(probe.leak, (response(1e-5) - response(-1e-5)) / 2e-5)
        }
      }
    }
  }
})
