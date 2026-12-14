// Small projections for the three stages, drawn in their respective ink colors.
;(() => {
  function illustrate(target, draw) {
    const canvas = document.createElement('canvas')
    canvas.className = 'stage-art'
    canvas.setAttribute('aria-hidden', 'true')
    canvas.width = canvas.height = 540
    const c = canvas.getContext('2d')
    const ink = getComputedStyle(target).getPropertyValue('--tint')
    c.scale(3, 3)
    c.translate(90, 90)
    const color = (opacity) => `rgba(${ink},${opacity})`
    function path(points, stroke, fill = 0, width = 0.85, close = true) {
      c.beginPath()
      for (const xy of points) c.lineTo(...xy)
      if (close) c.closePath()
      if (fill) {
        c.fillStyle = typeof fill === 'string' ? fill : color(fill)
        c.fill()
      }
      c.lineWidth = width
      c.strokeStyle = color(stroke)
      c.stroke()
    }
    function dot([x, y], radius) {
      c.beginPath()
      c.arc(x, y, radius, 0, Math.PI * 2)
      c.fillStyle = color(0.95)
      c.fill()
    }
    const grid = (x, y, z) => [x - y, (x + y) * 0.51 - z]
    const aura = c.createRadialGradient(0, 0, 5, 0, 0, 84)
    aura.addColorStop(0, color(0.22))
    aura.addColorStop(1, color(0))
    c.fillStyle = aura
    c.fillRect(-90, -90, 180, 180)
    draw({ c, grid, path, dot, color })
    target.append(canvas)
  }

  illustrate(document.querySelector('.pre'), ({ grid, path, dot }) => {
    for (let z = -1; z <= 1; z++)
      for (let x = -1; x <= 1; x++)
        for (let y = -1; y <= 1; y++) {
          const lift = x === 1 && y === -1 && z === 1 ? 10 : 0
          const p = (a, b, d) => grid(22 * x + 9 * a, 22 * y + 9 * b, 21 * z + 9 * d + lift)
          const top = [p(-1, -1, 1), p(1, -1, 1), p(1, 1, 1), p(-1, 1, 1)]
          const light = x === 0 && y === 0 && z === 1
          const side = [top[2], top[1], p(1, -1, -1), p(1, 1, -1)]
          const front = [top[3], top[2], p(1, 1, -1), p(-1, 1, -1)]
          for (const shape of [top, side, front]) path(shape, 0.1, '#0c1c24')
          path(top, 0.88, light ? 0.72 : 0.17 + z * 0.055)
          path(side, 0.6, 0.05)
          path(front, 0.74, 0.12)
          if (z === 1) dot(top[2], 1.1)
        }
  })

  illustrate(document.querySelector('.mid'), ({ grid, path, dot, c }) => {
    const s = 34
    const points = (z) => [grid(-s, -s, z), grid(s, -s, z), grid(s, s, z), grid(-s, s, z)]
    c.setLineDash([2, 4])
    for (let i = 0; i < 4; i++) path([points(-42)[i], points(42)[i]], 0.72, 0, 0.7)
    c.setLineDash([])
    for (let z = -36; z <= 36; z += 18) {
      const sheet = points(z)
      path(sheet, 0.95, z === 36 ? 0.23 : 0.13, 1.05)
      for (let i = -s; i < s; i += 8.5) {
        path([grid(-s, i, z), grid(s, i, z)], 0.32, 0, 0.55)
        path([grid(i, -s, z), grid(i, s, z)], 0.32, 0, 0.55)
      }
      sheet.forEach((p) => dot(p, 1.65))
      path([grid(-s, s, z - 3), grid(s, s, z - 3), grid(s, -s, z - 3)], 0.55, 0, 0.7, false)
    }
    path([grid(-17, 0, 36), grid(0, -17, 36), grid(17, 0, 36), grid(0, 17, 36)], 1, 0.55)
  })

  illustrate(document.querySelector('.post'), ({ path, dot }) => {
    // Project a torus rotated about two axes.
    function project(u, v) {
      const r = 46 + 19 * Math.cos(v)
      const x = r * Math.cos(u),
        y = r * Math.sin(u),
        z = 19 * Math.sin(v)
      const a = 0.62 * y - 0.78 * z
      return [x * 0.86 + a * 0.51, a * 0.86 - x * 0.51]
    }
    const angle = (i, n) => (i * 2 * Math.PI) / n
    for (let i = 0; i < 40; i++) {
      const u = angle(i, 40)
      const ring = Array.from({ length: 40 }, (_, k) => project(u, angle(k, 40)))
      path(ring, 0.48 + 0.25 * Math.sin(u), 0, 1.05)
      if (i % 4 === 0) dot(ring[0], 2.1)
    }
    for (let i = 0; i < 12; i++) {
      path(
        Array.from({ length: 90 }, (_, k) => project(angle(k, 90), angle(i, 12))),
        0.4,
        0,
        0.75,
      )
    }
    for (let i = 0; i < 9; i++) {
      dot(project(angle(i, 9), Math.PI), 1.45)
    }
  })
})()
