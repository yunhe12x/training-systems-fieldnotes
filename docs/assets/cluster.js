// Oblique view of 16 cabinets. Keep the expensive metalwork on a static layer.
;(() => {
  const W = 850,
    H = 590,
    slope = 0.455
  const origin = [470, 207]
  const iso = (u, v, z = 0) => [origin[0] + u - v, origin[1] + (u + v) * slope - z]
  const canvas = document.querySelector('#cluster')
  const motion = document.querySelector('#motion')
  const detail = document.querySelector('#detail')
  const reduced = matchMedia('(prefers-reduced-motion: reduce)')
  const plate = document.createElement('canvas')
  const scale = 2
  plate.width = W * scale
  plate.height = H * scale
  const c = plate.getContext('2d')
  c.scale(scale, scale)
  const underlay = document.createElement('canvas')
  underlay.width = plate.width
  underlay.height = plate.height
  let seed = 431
  function random() {
    seed = (1664525 * seed + 1013904223) >>> 0
    return seed / 4294967296
  }
  function path(points, stroke, width = 1, fill = null) {
    c.beginPath()
    for (const p of points) c.lineTo(...p)
    if (fill) {
      c.closePath()
      c.fillStyle = fill
      c.fill()
    }
    if (stroke) {
      c.strokeStyle = stroke
      c.lineWidth = width
      c.stroke()
    }
  }
  function gradient(x, y, x2, y2, colors) {
    const g = c.createLinearGradient(x, y, x2, y2)
    colors.forEach((color, i) => g.addColorStop(i / (colors.length - 1), color))
    return g
  }
  function glow(x, y, r, color, stretch = 1) {
    c.save()
    c.translate(x, y)
    c.scale(1, stretch)
    const g = c.createRadialGradient(0, 0, 0, 0, 0, r)
    g.addColorStop(0, color)
    g.addColorStop(1, 'transparent')
    c.fillStyle = g
    c.fillRect(-r, -r, 2 * r, 2 * r)
    c.restore()
  }
  const flows = []
  function cable(points, color, lit) {
    const projected = points.map((p) => iso(...p))
    if (lit) {
      path(projected, '#16e6c00d', 13)
      path(projected, '#16e6c022', 5)
    }
    path(projected, color, lit ? 1.5 : 0.75)
    if (!lit) return
    for (let i = 1; i < projected.length; i++) {
      const [x, y] = projected[i - 1],
        [x2, y2] = projected[i]
      const length = Math.hypot(x2 - x, y2 - y)
      if (length > 50)
        flows.push({ x, y, dx: x2 - x, dy: y2 - y, length, offset: random(), speed: 55 + random() * 58 })
    }
  }
  function floor() {
    glow(435, 295, 415, '#0c505968', 0.68)
    for (let i = -14; i < 26; i++) {
      const a = 36 * i
      path([iso(a, -430), iso(a, 930)], '#43738041', 0.65)
      path([iso(-500, a), iso(810, a)], '#43738041', 0.65)
      for (let j = -5; j < 10; j++) {
        const [x, y] = iso(a, j * 108)
        if (i % 3 === 0) {
          path(
            [
              [x - 4, y],
              [x + 4, y],
            ],
            '#6a96a788',
            0.85,
          )
          path(
            [
              [x, y - 4],
              [x, y + 4],
            ],
            '#6a96a788',
            0.85,
          )
        } else {
          c.fillStyle = '#9cdac57a'
          c.fillRect(x - 0.8, y - 0.8, 1.6, 1.6)
        }
      }
    }
    for (let i = 0; i < 300; i++) {
      c.fillStyle = i % 5 ? '#7aabd65e' : '#35e9bd88'
      c.fillRect(random() * W, random() * H, random() * 1.9, 1.4)
    }
    // Bundles follow the aisles and fan out towards the edge switches.
    for (let j = 0; j < 8; j++) {
      const d = j * 4.4
      const color = [
        '#1faea8',
        '#157570',
        '#65ffda',
        '#19cdb9',
        '#14645f',
        '#439595',
        '#28dfc1',
        '#118280',
      ][j]
      cable(
        [
          [-395, 75 + d],
          [-118 + d, 75 + d],
          [-118 + d, 178 + d],
          [48, 178 + d],
        ],
        color,
        j === 2 || j === 6,
      )
      cable(
        [
          [-200, 304 + d],
          [-76 + d, 304 + d],
          [-76 + d, 384 + d],
          [102 + d, 384 + d],
          [102 + d, 670],
        ],
        color,
        j === 3,
      )
      cable(
        [
          [267 + d, -290],
          [267 + d, 132 + d],
          [435, 132 + d],
        ],
        color,
        j === 1 || j === 6,
      )
      cable(
        [
          [193, -140],
          [193, -39 + d],
          [20, -39 + d],
          [20, 20],
        ],
        color,
        j === 2,
      )
      cable(
        [
          [64, 341],
          [64, 406 + d],
          [262 - d, 406 + d],
          [262 - d, 640],
        ],
        color,
        j === 2 || j === 5,
      )
      cable(
        [
          [141, 370],
          [141, 388 + d],
          [340 - d, 388 + d],
          [340 - d, 170 + d],
          [535, 170 + d],
        ],
        color,
        j === 3,
      )
      cable(
        [
          [220, 282 + d],
          [301 - d, 282 + d],
          [301 - d, 225 + d],
          [525, 225 + d],
        ],
        color,
        j === 0 || j === 5,
      )
      cable(
        [
          [-496, 20 + d],
          [45, 20 + d],
        ],
        color,
        j === 3,
      )
    }
  }
  function plane(x, y, dir, w, h, draw) {
    c.save()
    c.transform(1, dir * slope, 0, 1, x, y)
    draw(w, h)
    c.restore()
  }
  function cabinet(u, v, col, row) {
    const w = 54,
      d = 62,
      h = 135
    const local = (x, y, z) => iso(u + x, v + y, z)
    const shell = (z, margin = 0) => [
      local(-margin, -margin, z),
      local(w + margin, -margin, z),
      local(w + margin, d + margin, z),
      local(-margin, d + margin, z),
    ]
    path(shell(1, 3), '#2f5660', 1.2, '#0b1c23')
    const [x, y] = local(0, d, h)
    // Front rails, eight server trays, recessed grilles and status lights.
    plane(x, y, 1, w, h, () => {
      const rect = (x, y, w, h, color) => {
        c.fillStyle = color
        c.fillRect(x, y, w, h)
      }
      rect(0, 0, w, h, gradient(0, 0, 0, h, ['#496171', '#172e37', '#0b1820', '#09131c']))
      rect(2, 2, w - 4, h - 7, '#02070d')
      rect(0, 1, 1, h - 1, '#78919c')
      rect(w - 1, 0, 1, h, '#3c555d')
      rect(3, 3, w - 6, 5, '#314750')
      rect(5, 4, 21, 2, '#15262c')
      rect(36, 4, 10, 1.5, '#84abb4')
      for (let slot = 0; slot < 8; slot++) {
        const sy = 10 + slot * 14.7
        rect(
          4,
          sy,
          w - 8,
          12.7,
          gradient(0, sy, 0, sy + 12, ['#364e59', '#101e27', '#050911', '#18262f']),
        )
        rect(6, sy + 2, w - 12, 8, '#040b11')
        rect(4, sy + 1, 1.5, 10, '#50656d')
        rect(w - 6, sy + 1, 1.5, 10, '#425969')
        for (let i = 0; i < 9; i++) {
          rect(8 + i * 3.1, sy + 2.5, 1.35, 6.7, i % 3 ? '#14242d' : '#233843')
          rect(8 + i * 3.1, sy + 3, 1.25, 1, '#437080')
        }
        const warm = random() < 0.055
        const lamp = warm ? '#ffb360' : random() > 0.4 ? '#56ffdd' : '#00cebb'
        rect(38, sy + 3, 6, 2.2, lamp)
        rect(38, sy + 7, 2.5, 1.4, random() > 0.4 ? '#9cfff2' : '#348682')
        rect(42, sy + 7, 2, 1.5, '#51b1c4')
        glow(41, sy + 4, 13, warm ? '#ff950044' : '#02ffca69', 0.55)
        const len = 7 + random() * 21
        if (random() > 0.28) {
          rect(7, sy + 10, len, 1.6, random() > 0.5 ? '#4affdd' : '#15bdaa')
          glow(7 + len / 2, sy + 10, len * 0.8, '#10fbd66a', 0.35)
        }
      }
      rect(2, h - 5, w - 4, 2, '#385158')
      rect(5, h - 4, w - 10, 1, '#0eb69d')
    })
    // Side door and its inset mesh panel.
    plane(x + w, y + w * slope, -1, d, h, () => {
      c.fillStyle = gradient(0, 0, d, h * 0.4, ['#1a303f', '#142531', '#0d1b26', '#0b131d'])
      c.fillRect(0, 0, d, h)
      c.strokeStyle = '#354d59'
      c.strokeRect(0, 0, d, h)
      c.strokeStyle = '#060d15'
      c.strokeRect(4, 5, d - 8, h - 10)
      c.strokeStyle = '#203844'
      c.strokeRect(5, 6, d - 10, h - 12)
      c.fillStyle = '#060f19'
      for (let i = 0; i < 34; i++) {
        c.fillRect(10, 12 + i * 3.22, d - 21, 1.45)
      }
      c.fillStyle = '#50616e'
      c.fillRect(0, 0, 1, h)
      c.fillStyle = '#11252c'
      c.fillRect(7, 12, 4, h - 23)
      c.fillStyle = '#178579'
      c.fillRect(3, 7, 1.2, 22)
      c.fillStyle = '#5ee7cb'
      c.fillRect(3, 8, 1.2, 8)
      c.fillStyle = '#90b0bc'
      c.font = '6px Consolas, monospace'
      c.fillText('R-' + String(row * 4 + col + 1).padStart(2, '0'), d - 26, h - 10)
    })
    // Perforated roof and bus strips.
    path(
      shell(h),
      '#6b8795',
      1.25,
      gradient(x, y - 24, x + 75, y + 18, ['#405664', '#243a49', '#1a2f3e']),
    )
    c.save()
    c.transform(1, slope, -1, slope, ...local(0, 0, h))
    c.fillStyle = '#0c1b27'
    c.fillRect(5, 6, w - 10, d - 12)
    c.fillStyle = '#2c4350'
    c.fillRect(6, 7, w - 12, d - 14)
    for (let i = 0; i < 12; i++) {
      c.fillStyle = '#0c1b26'
      c.fillRect(9, 10 + i * 3.6, w - 18, 1.8)
      c.fillStyle = '#45606f'
      c.fillRect(9, 12 + i * 3.6, w - 18, 0.65)
    }
    c.fillStyle = '#354955'
    c.fillRect(25, 9, 3, d - 19)
    c.fillStyle = '#87a3ad'
    for (const a of [3, w - 4]) for (const b of [3, d - 4]) c.fillRect(a, b, 1.5, 1.5)
    c.restore()
    path([local(0, d, h), local(w, d, h), local(w, 0, h)], '#95b6c2', 1)
    path([local(3, d, h - 1), local(w - 4, d, h - 1)], '#a6fff5', 1.25)
  }
  function render() {
    floor()
    underlay.getContext('2d').drawImage(plate, 0, 0)
    c.clearRect(0, 0, W, H)
    for (const u of [-6, 129])
      for (const v of [-5, 210]) {
        const corners = (z) => [
          iso(u, v, z),
          iso(u + 121, v, z),
          iso(u + 121, v + 170, z),
          iso(u, v + 170, z),
        ]
        path(corners(-10), '#147e79', 1.3, '#040f19')
        path(corners(-6), '#41cfb7', 1, '#0b1620')
        path(corners(0), '#628394', 1.5, '#152834')
        for (let i = 0; i < 4; i++)
          cable(
            [
              [u + 6, v + 71 + i * 5, 1],
              [u + 133, v + 71 + i * 5, 1],
            ],
            '#37cfb8',
            false,
          )
      }
    for (const [row, v] of [0, 98, 215, 313].entries()) {
      for (const [col, u] of [0, 56, 134, 190].entries()) cabinet(u, v, col, row)
    }
    canvas.width = plate.width
    canvas.height = plate.height
    const zoom = document.querySelector('#zoom')
    zoom.width = plate.width
    zoom.height = plate.height
    zoom.getContext('2d').drawImage(underlay, 0, 0)
    zoom.getContext('2d').drawImage(plate, 0, 0)
  }
  render()
  const ctx = canvas.getContext('2d')
  ctx.scale(scale, scale)
  let visible = false,
    moving = !reduced.matches,
    frame = 0,
    last = 0,
    time = 0
  function draw() {
    ctx.clearRect(0, 0, W, H)
    ctx.drawImage(underlay, 0, 0, W, H)
    ctx.lineWidth = 1.75
    for (const { x, y, dx, dy, length, offset, speed } of flows) {
      const t = ((time * speed) / length + offset) % 1
      const px = x + t * dx,
        py = y + t * dy
      const tx = px - (dx / length) * 25,
        ty = py - (dy / length) * 25
      const g = ctx.createLinearGradient(tx, ty, px, py)
      g.addColorStop(0, '#00f5c000')
      g.addColorStop(1, '#b6fff4')
      ctx.strokeStyle = g
      ctx.beginPath()
      ctx.moveTo(tx, ty)
      ctx.lineTo(px, py)
      ctx.stroke()
    }
    ctx.drawImage(plate, 0, 0, W, H)
  }
  function tick(now) {
    if (now - last > 1000 / 25) {
      time += Math.min(now - last, 100) / 1000
      draw()
      last = now
    }
    frame = requestAnimationFrame(tick)
  }
  function refresh() {
    cancelAnimationFrame(frame)
    motion.title = moving ? '暂停数据流' : '播放数据流'
    motion.setAttribute('aria-label', motion.title)
    motion.querySelector('use').setAttribute('href', moving ? '#pause' : '#play')
    if (visible && moving && !document.querySelector('dialog[open]')) frame = requestAnimationFrame(tick)
  }
  draw()
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting
    refresh()
  }).observe(canvas)
  const dialogs = new MutationObserver(refresh)
  document.querySelectorAll('dialog').forEach((d) => dialogs.observe(d, { attributeFilter: ['open'] }))
  motion.onclick = () => {
    moving = !moving
    refresh()
  }
  reduced.onchange = () => {
    moving = !reduced.matches
    refresh()
  }
  document.querySelector('#enlarge').onclick = () => detail.showModal()
})()
