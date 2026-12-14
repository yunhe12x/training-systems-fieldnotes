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
