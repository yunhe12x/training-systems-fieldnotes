import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { runInNewContext } from 'node:vm'

const source = await readFile(new URL('../docs/systems/training-101.js', import.meta.url), 'utf8')
const { gradients, budget, mixture, chunk } = runInNewContext(source + '\nTraining101')

function near(actual, expected, tolerance = 1e-12) {
  assert.ok(Math.abs(actual - expected) < tolerance, `${actual} ≠ ${expected}`)
}

test('BCE reductions match explicit labels and numerical derivatives over the logit slider', () => {
  const batches = [[1, 1, 1, 1, 1, 0], [1, 1], [0], [0]]
  const ranks = [batches[0].concat(batches[1]), [0, 0]]
  const reductions = [batches, ranks, [batches.flat()]]
  const mean = values => values.reduce((a, b) => a + b, 0) / values.length
  for (let z = -2; z <= 2; z += 0.25) {
    const results = gradients(z)
    for (const [index, groups] of reductions.entries()) {
      const loss = point => {
        const p = Math.exp(point) / (1 + Math.exp(point))
        return mean(groups.map(group => mean(group.map(y => -Math.log(y ? p : 1 - p)))))
      }
      const delta = 1e-5
      near(results[index].loss, loss(z))
      near(results[index].grad, (loss(z + delta) - loss(z - delta)) / (2 * delta), 1e-8)
    }
  }
  const [micro, rank, token] = gradients(0)
  near(micro.grad, 1 / 24)
  near(rank.grad, 1 / 16)
  near(token.grad, -1 / 5)
})

test('the video budget counts visible causal pairs and retains only supervised tokens within the window', () => {
  const patches = new Map([[224, 256], [336, 576], [448, 1024]])
  for (const [side, perFrame] of patches) {
    for (const frames of [1, 4, 8, 16]) {
      const pixels = frames * perFrame
      const input = pixels + 384 + 128
      for (const window of [4096, 8192, 16384, input - 128, input - 1, input]) {
        const { vision, full, kept, answer, positions } = budget(frames, side, window)
        const length = Math.min(window, input)
        assert.equal(vision, pixels)
        assert.equal(full, input)
        assert.equal(kept, length)
        const answerTokens = Array.from({ length: 128 }, (_, i) => pixels + 384 + i)
        assert.equal(answer, answerTokens.filter(pos => pos < window).length)
        let visible = 0
        for (let row = 0; row < length; row++) visible += row + 1
        assert.equal(positions, visible)
      }
    }
  }
})

test('mixture reports shares of labels, input length and attention pairs before truncation', () => {
  for (const full of [768, 2816, 16896]) {
    for (let videos = 0; videos <= 20; videos++) {
      const [labels, input, attention] = mixture(videos / 20, full)
      const share = cost => {
        const videoWork = videos * cost(full)
        return videoWork / (videoWork + (20 - videos) * cost(512))
      }
      near(labels, videos / 20)
      near(input, share(n => n))
      near(attention, share(n => (n * n + n) / 2))
      if (videos > 0 && videos < 20) assert.ok(labels < input && input < attention)
    }
  }
})

test('on all 40 trajectory starts, padding and missing future frames have independent masks', () => {
  const steps = Array.from({ length: 40 }, (_, i) => i)
  for (const start of steps) {
    const actual = chunk(start)
    const valid = steps.slice(start, start + 16)
    assert.equal(actual.steps, valid.length)
    assert.equal(actual.denominator, valid.length * 14)
    assert.equal(actual.future, start + 12)
    assert.equal(actual.hasFuture, valid.includes(start + 12))
  }
})
