import { test } from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { runInNewContext } from 'node:vm'

const site = new URL('../docs/systems/', import.meta.url)
const script = await readFile(new URL('cluster-sources.js', site), 'utf8')
const { inspect } = runInNewContext(script + '\nPlacement')

test('eight free GPUs can fit one or two Pods and one or two single-NUMA containers', () => {
  for (const [layout, hosts, aligned, step] of [
    ['fragment', 1, 1, 'wait'],
    ['split', 2, 1, 'topology'],
    ['aligned', 2, 2, 'runtime'],
  ]) {
    const snapshot = inspect(layout, true, true)
    assert.equal(snapshot.nodes.flat().reduce((a, b) => a + b, 0), 8)
    assert.equal(snapshot.fit, hosts)
    assert.equal(snapshot.aligned, aligned)
    assert.equal(snapshot.step, step)
    assert.equal(inspect(layout, true, false).step, layout === 'fragment' ? 'partial' : step)
    for (const permit of [true, false]) assert.equal(inspect(layout, false, permit).step, 'queue')
  }
})

test('cluster reading paths pin source ranges and all local fragments have destinations', async () => {
  const html = await readFile(new URL('cluster-sources.html', site), 'utf8')
  const ids = Array.from(html.matchAll(/ id="([^"]+)"/g), match => match[1])
  assert.equal(new Set(ids).size, ids.length)
  const links = Array.from(html.matchAll(/href="([^"]+)"/g), match => match[1])
  for (const target of ['#api', '#scheduler', '#kubelet', '#cri', 'cluster.html#scheduling', 'cluster.html#runtime']) {
    assert.ok(links.includes(target), target)
  }
  for (const href of links.filter(link => link.startsWith('#'))) assert.ok(ids.includes(href.slice(1)), href)
  const checkout = 'https://github.com/kubernetes/kubernetes/blob/93248f9ae092f571eb870b7664c534bfc7d00f03/'
  const sources = links.filter(link => link.includes('/blob/'))
  assert.ok(sources.length >= 40)
  for (const href of sources) {
    assert.ok(href.startsWith(checkout), href)
    const range = /\.(?:go|proto)#L([1-9]\d*)-L([1-9]\d*)$/.exec(href)
    assert.ok(range && Number(range[1]) <= Number(range[2]), href)
  }
})
