import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { runInNewContext } from 'node:vm'

const page = name => readFile(new URL('../docs/systems/node-runtime.' + name, import.meta.url), 'utf8')
const nodePaths = runInNewContext(await page('js') + '\nnodePaths')

test('the two jobs reach the same wall time with different critical phases', async () => {
  const html = await page('html')
  const durations = [...html.matchAll(/class="segments">(.+?)<\/div>/g)].map(row =>
    [...row[1].matchAll(/flex:(\d+)">(\d+)</g)].map(([, width, seconds]) => {
      assert.equal(width, seconds)
      return Number(seconds)
    }))
  assert.deepEqual(durations, [[14, 2, 3], [7, 2, 10]])
  for (const times of durations) assert.equal(times.reduce((a, b) => a + b), 19)
})

test('changing the primary network affects rendezvous and the bound Socket channel only', () => {
  for (const transport of ['socket', 'host', 'gdr']) {
    const overlay = nodePaths('overlay', transport)
    const native = nodePaths('native', transport)
    assert.match(overlay.control.join(), /VXLAN/)
    assert.doesNotMatch(native.control.join(), /VXLAN/)
    if (transport === 'socket') {
      assert.match(overlay.tensor.join(), /VXLAN/)
      assert.doesNotMatch(native.tensor.join(), /VXLAN/)
    } else {
      assert.deepEqual(overlay.tensor, native.tensor)
    }
  }
})

test('RDMA and GDR have independent host-memory and VF expectations', () => {
  for (const route of ['overlay', 'native']) {
    const paths = ['socket', 'host', 'gdr'].map(transport => nodePaths(route, transport))
    for (const path of paths) assert.deepEqual(path.control, paths[0].control)
    assert.deepEqual(paths.map(path => path.tensor.includes('VF · RDMA')), [false, true, true])
    assert.deepEqual(paths.map(path => path.tensor.filter(segment => segment === '主机内存').length), [2, 2, 0])
  }
})
