import test from 'node:test'
import assert from 'node:assert/strict'
import { readFile } from 'node:fs/promises'
import { runInNewContext } from 'node:vm'
import { existsSync } from 'node:fs'

const base = new URL('../docs/systems/', import.meta.url)
const file = name => readFile(new URL(name,base),'utf8')
const data = JSON.parse(JSON.stringify(runInNewContext(await file('parity-data.js')+'\nparityData')))
const close = (x,y,tol=1e-12) => assert.ok(Math.abs(x-y)<=tol, x + ' != ' + y)

test('counterexample: same loss, opposite gradient, fixed variance restores parity',()=>{
  const a = data.torch64[0], b = data.cases.defaults[0]
  for (const [row, count] of [[a,3],[b,4]]) {
    close(row.std,Math.sqrt(0.3125 / count))
    close(row.loss,0.109375)
    close(row.grad[0],0.375/(4*row.std)-0.3125)
    close(row.grad[1],-0.03125/(4*row.std)-0.0625)
    assert.ok(row.update[0]*row.grad[0]<0)
  }
  assert.ok(a.grad[0]*b.grad[0]<0)
  for(const name of ['eager','aligned','fp32']){
    const f32=name==='fp32'
    const baseRun=f32?data.torch32:data.torch64
    for(const [i,row] of data.cases[name].entries()){
      for(const k of Object.keys(row)){
        const xs=[row[k]].flat(), ys=[baseRun[i][k]].flat()
        assert.equal(xs.length,ys.length)
        xs.forEach((x,j)=>close(x,ys[j],f32?1e-5:1e-12))
      }
    }
  }
})

test('recompute 16 consecutive AdamW updates, including epsilon placement and lost moments',()=>{
  const runs = {...data.cases,torch64:data.torch64,torch32:data.torch32}
  for (const [name,trace] of Object.entries(runs)) {
    let prev = data.inputs.theta0
    let step = 0
    let moments = [[0,0],[0,0]]
    const tol = name.endsWith('32')?1e-6:1e-12
    assert.equal(trace.length,16)
    trace.forEach((row,i)=>{
      if(name==='restart' && i===8){step=0;moments=[[0,0],[0,0]]}
      assert.equal(row.step,++step)
      row.grad.forEach((g,j)=>{
        const [m,v] = moments[j]
        const m1 = .9*m+.1*g, v1=.999*v+.001*g*g
        close(row.m[j],m1,tol)
        close(row.v[j],v1,tol)
        const inner = name==='epsilon'?1e-8:0
        const denom=Math.sqrt(v1/(1-.999**step)+inner)+(inner?0:1e-8)
        const delta=-.001*(m1/(1-.9**step)/denom+.01*prev[j])
        close(row.update[j],delta,tol)
        close(row.theta[j],prev[j]+delta,tol)
        moments[j]=[m1,v1]
      })
      prev=row.theta
    })
  }
})

test('VJP compares the same cotangent and catches a missing dependency except at t=0',()=>{
  for(const row of data.vjp){
    const [g,h]=row.g
    assert.deepEqual(row.late,row.g)
    const ref=[g-row.t*(g+2*h), h-row.t*(-.5*g+.25*h)]
    for(const key of ['analytic','jax','early'])assert.deepEqual(row[key],ref)
    if(row.t!==0)assert.notDeepEqual(row.late,ref)
  }
})

test('all local case links point to files and named sections',async()=>{
  for(const name of ['debugging','parity','fusion','determinism','ebpf']){
    const html=await file(name+'.html')
    for(const [,link] of html.matchAll(/href="([^"]+)"/g)){
      if(link.startsWith('http'))continue
      const url=new URL(link,new URL(name+'.html',base))
      assert.ok(existsSync(url),name+' '+link)
      if(url.hash&&!url.hash.startsWith('#note/')){
        const target=await readFile(url,'utf8')
        assert.ok(target.includes('id="'+url.hash.slice(1)+'"'),name+' '+link)
      }
    }
  }
})
