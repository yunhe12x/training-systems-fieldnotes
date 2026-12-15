import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { runInNewContext } from 'node:vm'
import { compile } from '../scripts/build.mjs'

const assets = new URL('../docs/assets/', import.meta.url)
const source = await readFile(new URL('topology.js', assets), 'utf8')
const mesh = runInNewContext(source + '\nMesh')
const { TP, PP, CP } = mesh.options

test('every rank belongs to exactly one group along each axis', () => {
  for (const t of TP)
    for (const p of PP)
      for (const c of CP) {
        const shape = mesh.sizes({ TP: t, PP: p, CP: c })
        assert.equal(shape.TP * shape.PP * shape.CP * shape.DP, 1024)
        for (const axis of Object.keys(shape)) {
          const visited = new Set()
          for (let rank = 0; rank < mesh.total; rank++) {
            if (visited.has(rank)) continue
            const peers = mesh.group(shape, axis, rank)
            assert.equal(peers.length, shape[axis])
            assert.equal(peers[0], rank)
            for (const id of peers) {
              assert.ok(id >= 0 && id < 1024 && !visited.has(id))
              if (axis === 'TP') assert.equal(Math.floor(id / 8), Math.floor(rank / 8))
              visited.add(id)
            }
          }
          assert.equal(visited.size, 1024)
          assert.ok(mesh.group(shape, axis, 1023).includes(1023))
        }
      }
})
test('TP, CP, PP, DP go from fastest to slowest for the illustrative layout', () => {
  const config = { TP: 8, PP: 4, CP: 2 }
  assert.deepEqual([...mesh.group(config, 'TP', 77)], [72, 73, 74, 75, 76, 77, 78, 79])
  assert.deepEqual([...mesh.group(config, 'CP', 77)], [69, 77])
  assert.deepEqual([...mesh.group(config, 'PP', 77)], [77, 93, 109, 125])
  assert.deepEqual(
    [...mesh.group(config, 'DP', 77)],
    Array.from({ length: 16 }, (_, i) => 13 + 64 * i),
  )
})
test('the checked-in site matches the Markdown notes', async () => {
  const bundle = await compile()
  assert.equal(
    bundle,
    await readFile(new URL('notes.js', assets), 'utf8'),
    'run npm run build after editing Markdown',
  )
  const notes = runInNewContext(bundle + '\nNOTES')
  for (const stage of ['pre', 'mid', 'post']) assert.ok(notes.some((n) => n.stage === stage))
  for (const note of notes) {
    assert.match(note.html, /<h3>/)
    assert.doesNotMatch(note.html, /<h[12]>/)
    assert.equal((note.html.match(/class="experiment"/g) || []).length, note.lab ? 1 : 0)
  }
})

const budget = runInNewContext(
  source + '\n' + await readFile(new URL('workload.js', assets), 'utf8') + '\nTrainingBudget',
)
test('token weights match a single concatenated batch, including the equally weighted limit', () => {
  for (let n = 512; n <= 4096; n += 512) {
    const stats = budget.loss(n)
    const tokens = [...Array(4096).fill(2), ...Array(n).fill(4)]
    assert.equal(stats.global, tokens.reduce((a, b) => a + b) / tokens.length)
    assert.equal(stats.weightB, n / tokens.length)
    assert.equal(stats.relativeWeight, 4096 / n)
  }
})
test('CP and sequence length preserve the input-token budget while changing the attention cost', () => {
  const pairs = (l) => l * (l + 1) / 2
  for (const length of [4096, 16384, 32768, 131072]) {
    for (const cp of CP) {
      const r = budget.windowCost(length, cp)
      assert.equal(r.DP * cp, 32)
      assert.equal(r.microbatches * r.DP * length, 4194304)
      assert.equal(r.localLength * cp, length)
      assert.equal(r.pairRatio, (r.sequences * pairs(length)) / (1024 * pairs(4096)))
    }
  }
})

const algorithmCases = runInNewContext(
  (await readFile(new URL('algorithms.js', assets), 'utf8')) + '\nalgorithmCases',
)
test('algorithm examples vary the specified cost while holding other dimensions fixed', () => {
  const { zero, gqa, moe, rope } = algorithmCases
  assert.deepEqual([0, 1, 2, 3].map(i => zero.calculate(i)[0]), ['16 GB', '5.5 GB', '3.75 GB', '2 GB'])
  assert.deepEqual([0, 1, 2, 3].map(i => gqa.calculate(i)[0]), ['128 MiB', '64 MiB', '32 MiB', '16 MiB'])
  assert.deepEqual([0, 1, 2, 3].map(i => moe.calculate(i)[1]), ['8×', '4×', '2×', '1×'])
  assert.deepEqual([0, 1, 2, 3].map(i => rope.calculate(i)[1]), ['-1,023', '-4,095', '-8,191', '-16,383'])
})
