import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { runInNewContext } from 'node:vm'

const page = ext => readFile(new URL('../docs/systems/ebpf.' + ext, import.meta.url), 'utf8')
const { events, replay, slotOf, interval, distribution, samples } = runInNewContext(
  await page('js') + '\n;({events, replay, slotOf, interval, distribution, samples})'
)
const run = mode => replay(events(mode))

test('every wake slider step conserves elapsed nanoseconds without double-counting', () => {
  for (let us = 160; us <= 8260; us += 10) {
    const trace = replay(events('custom', us))
    assert.equal(trace.elapsed, 8400000)
    assert.equal(trace.totals.on, 300000)
    assert.equal(trace.totals.sleep, (us - 160) * 1000)
    assert.equal(trace.totals.run, (8260 - us) * 1000)
    assert.equal(trace.totals.unknown, 0)
    assert.equal(trace.spans.reduce((sum, span) => sum + span.ns, 0), trace.elapsed)
  }
})

test('preemption, lost wake detail and censoring lead to different inferences', () => {
  assert.equal(run('sleep').totals.sleep, 7900000)
  assert.equal(run('queue').totals.run, 7900000)
  assert.equal(run('preempt').totals.run, 8100000)
  assert.equal(run('preempt').totals.unknown, 0)
  assert.equal(run('loss').totals.unknown, 8100000)
  assert.equal(run('loss').complete, true)
  assert.equal(run('cut').complete, false)
  assert.equal(run('cut').elapsed, 8300000)
  assert.deepEqual(distribution('all', run('loss')), distribution('all', run('sleep')))
  assert.equal(distribution('17', run('cut')).buckets[14], 0)
  assert.equal(distribution('all', run('cut')).pending, 1)
  assert.equal(distribution('31', run('cut')).pending, 0)
})

test('multiple off-CPU spans use the first wake in each interval', () => {
  const rows = [
    ['enter', 100], ['out', 110], ['wake', 120], ['wake', 125], ['resume', 130],
    ['preempt', 200], ['resume', 250], ['out', 280], ['wake', 292], ['resume', 300], ['exit', 310]
  ]
  assert.deepEqual({ ...replay(rows).totals }, { on: 120, sleep: 22, run: 68, unknown: 0 })
  assert.throws(() => replay([['enter', 10], ['resume', 20]]), /switch pair/)
  assert.throws(() => replay([['enter', 10], ['out', 3]]), /clock/)
  assert.throws(() => replay([['enter', 10], ['exit', 20], ['exit', 20]]), /endpoints/)
  assert.throws(() => replay([['enter', 10]]), /endpoint/)
  assert.throws(() => replay([['exit', 10]]), /entry/)
})

test('integer nanoseconds map to half-open microsecond buckets, including the cap', () => {
  assert.throws(() => slotOf(-1), /duration/)
  assert.equal(slotOf(0), 0)
  assert.equal(interval(0), '[0, 1) μs')
  for (let k = 0; k <= 31; k++) {
    const edge = 1000 * 2 ** k
    assert.equal(slotOf(edge - 1), k)
    assert.equal(slotOf(edge), k + 1)
  }
  assert.equal(slotOf(2 ** 32 * 1000), 32)
  assert.equal(interval(12), '[2048, 4096) μs')
})

test('nearest-rank P95 from raw calls agrees with merged counts in every view', () => {
  for (const mode of ['sleep', 'queue', 'preempt', 'loss', 'cut']) {
    const trace = run(mode)
    const both = distribution('all', trace)
    const t17 = distribution('17', trace)
    const t31 = distribution('31', trace)
    assert.deepEqual(both.buckets, t17.buckets.map((n, i) => n + t31.buckets[i]))
    assert.equal(both.exact, trace.complete ? 3400000 : 2700000)
    assert.equal(t17.exact, trace.complete ? 8400000 : 2100000)
    for (const hist of [both, t17, t31]) {
      assert.equal(hist.buckets.reduce((n, m) => n + m), hist.count)
      assert.equal(hist.index, slotOf(hist.exact))
      assert.equal(hist.rank, Math.ceil(hist.count * 0.95))
    }
  }
})

test('the static page and interactive trace share all 21 sample durations', async () => {
  const html = await page('html')
  for (const tid of ['17', '31']) {
    const durations = tid === '17' ? [...samples[tid], run('sleep').elapsed] : samples[tid]
    assert.ok(html.includes(durations.join('，')))
  }
})
