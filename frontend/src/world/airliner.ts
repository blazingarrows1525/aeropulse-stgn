// A single-aisle airliner lofted at true scale (1 unit = 1 metre).
// x runs nose-ward, y up, z to the right wing. Every surface is generated here;
// no third-party model or livery is used.
import * as THREE from 'three'

const LEN = 37.6, R = 1.98, NOSE = 17.2
const clamp = THREE.MathUtils.clamp, lerp = THREE.MathUtils.lerp

function bodyAt(s: number) {
  let r = R, cy = 0
  if (s < 0.15) {
    const t = s / 0.15
    r = R * Math.pow(1 - Math.pow(1 - t, 2.25), 0.6)
    cy = -0.62 * Math.pow(1 - t, 1.75)
  } else if (s > 0.66) {
    const t = (s - 0.66) / 0.34
    r = R * (1 - 0.9 * Math.pow(t, 1.62))
    cy = 1.28 * Math.pow(t, 1.5)
  }
  return { r: Math.max(r, 0.012), cy }
}

function fuselage(): THREE.BufferGeometry {
  const ns = 150, nt = 72, pos: number[] = [], uv: number[] = [], idx: number[] = []
  for (let i = 0; i <= ns; i++) {
    const k = i / ns, s = k < 0.3 ? Math.pow(k / 0.3, 1.7) * 0.15 : 0.15 + ((k - 0.3) / 0.7) * 0.85
    const { r, cy } = bodyAt(s)
    for (let j = 0; j <= nt; j++) {
      const a = (j / nt) * Math.PI * 2 // 0 is the keel, so the texture seam is hidden underneath
      pos.push(NOSE - s * LEN, cy - Math.cos(a) * r * 1.035, Math.sin(a) * r)
      uv.push(s, j / nt)
    }
  }
  for (let i = 0; i < ns; i++) for (let j = 0; j < nt; j++) {
    const a = i * (nt + 1) + j, b = a + nt + 1
    idx.push(a, a + 1, b, b, a + 1, b + 1)
  }
  return finish(pos, uv, idx, nt + 1)
}

function finish(pos: number[], uv: number[], idx: number[], ring = 0) {
  const g = new THREE.BufferGeometry()
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3))
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2))
  g.setIndex(idx)
  g.computeVertexNormals()
  if (ring) { // weld normals across the seam
    const n = g.attributes.normal as THREE.BufferAttribute, v = new THREE.Vector3(), w = new THREE.Vector3()
    for (let i = 0; i < n.count; i += ring) {
      v.fromBufferAttribute(n, i); w.fromBufferAttribute(n, i + ring - 1)
      v.add(w).normalize(); n.setXYZ(i, v.x, v.y, v.z); n.setXYZ(i + ring - 1, v.x, v.y, v.z)
    }
  }
  return g
}

interface Section { x: number; y: number; z: number; chord: number; thick: number; cant: number; twist: number; v: number }

/** Loft NACA-style sections. `cant` tips the section from flat (0) to upright (90 degrees). */
function loft(sections: Section[], side: 1 | -1, camber = 0.018): THREE.BufferGeometry {
  const half = 26, ring = half * 2 + 1, pos: number[] = [], uv: number[] = [], idx: number[] = []
  for (const s of sections) {
    const c = Math.cos(s.cant), n = Math.sin(s.cant)
    for (let i = 0; i < ring; i++) {
      const upper = i <= half, k = upper ? i / half : (i - half) / half
      const xc = upper ? (1 + Math.cos(k * Math.PI)) / 2 : (1 - Math.cos(k * Math.PI)) / 2
      const yt = 5 * s.thick * (0.2969 * Math.sqrt(xc) - 0.126 * xc - 0.3516 * xc ** 2 + 0.2843 * xc ** 3 - 0.1036 * xc ** 4)
      const yc = camber * 4 * xc * (1 - xc)
      let dx = -xc * s.chord, dy = (yc + (upper ? yt : -yt)) * s.chord
      const ct = Math.cos(s.twist), st = Math.sin(s.twist)
      ;[dx, dy] = [dx * ct - dy * st, dx * st + dy * ct]
      pos.push(s.x + dx, s.y + dy * c, (s.z - dy * n) * side)
      uv.push(upper ? xc * 0.5 : 1 - xc * 0.5, s.v)
    }
  }
  for (let i = 0; i < sections.length - 1; i++) for (let j = 0; j < ring - 1; j++) {
    const a = i * ring + j, b = a + ring
    if (side > 0) idx.push(a, b, a + 1, b, b + 1, a + 1)
    else idx.push(a, a + 1, b, b, a + 1, b + 1)
  }
  const last = (sections.length - 1) * ring // close the tip
  for (let j = 1; j < ring - 2; j++) side > 0 ? idx.push(last, last + j + 1, last + j) : idx.push(last, last + j, last + j + 1)
  return finish(pos, uv, idx)
}

function wing(side: 1 | -1) {
  const S: Section[] = [], dih = 0.089, tip = 15.6
  for (let i = 0; i <= 16; i++) {
    const z = lerp(0.6, tip, i / 16)
    const chord = z < 5.9 ? lerp(7.3, 4.1, clamp((z - 0.6) / 5.3, 0, 1)) : lerp(4.1, 1.68, (z - 5.9) / (tip - 5.9))
    // A little upward flex toward the tip, as a loaded wing carries in flight.
    S.push({ x: 4.55 - (z - 0.6) * 0.515, y: -1.05 + z * dih + Math.pow(z / tip, 2.4) * 0.55, z, chord, thick: lerp(0.152, 0.106, z / tip), cant: dih, twist: lerp(-0.055, 0.02, z / tip), v: (z / tip) * 0.86 })
  }
  const e = S[S.length - 1]
  for (let i = 1; i <= 12; i++) { // blended winglet
    const t = i / 12, a = lerp(dih, 1.36, Math.min(1, t * 1.9)), p = S[S.length - 1], d = 0.235
    S.push({ x: p.x - d * (0.52 + t * 0.42), y: p.y + Math.sin(a) * d, z: p.z + Math.cos(a) * d, chord: lerp(e.chord, 0.62, Math.pow(t, 0.85)), thick: 0.09, cant: a, twist: 0, v: 0.86 + t * 0.14 })
  }
  return loft(S, side)
}

function stabiliser(side: 1 | -1) {
  const S: Section[] = []
  for (let i = 0; i <= 8; i++) {
    const t = i / 8
    S.push({ x: -15.0 - t * 3.55, y: 1.35 + t * 0.62, z: 0.2 + t * 6.0, chord: lerp(3.6, 1.35, t), thick: 0.095, cant: 0.1, twist: 0, v: t })
  }
  return loft(S, side, 0)
}

function fin() {
  const S: Section[] = []
  for (let i = 0; i <= 12; i++) {
    const t = i / 12, dorsal = Math.pow(1 - Math.min(1, t / 0.2), 2) * 2.5
    S.push({ x: -11.7 + dorsal - t * 5.55, y: 1.45 + t * 6.35, z: 0, chord: lerp(5.9, 2.0, t) + dorsal, thick: lerp(0.105, 0.09, t), cant: Math.PI / 2, twist: 0, v: t })
  }
  return loft(S, 1, 0)
}

function canvas(w: number, h: number) {
  const c = document.createElement('canvas'); c.width = w; c.height = h
  return [c, c.getContext('2d')!] as const
}

function tex(c: HTMLCanvasElement, srgb: boolean) {
  const t = new THREE.CanvasTexture(c)
  t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace
  t.anisotropy = 12
  return t
}

function paintFuselage() {
  const W = 4096, H = 2048, [c, g] = canvas(W, H), [rc, rg] = canvas(W, H)
  const X = (m: number) => ((NOSE - m) / LEN) * W // station in metres from the wing origin
  const Y = (deg: number) => H - (deg / 360) * H // degrees up from the keel, right side first
  g.fillStyle = '#eef1f2'; g.fillRect(0, 0, W, H)
  rg.fillStyle = 'rgb(0,78,0)'; rg.fillRect(0, 0, W, H)
  // Grey belly
  for (const [a, b] of [[0, 52], [308, 360]]) { g.fillStyle = '#a9b4bb'; g.fillRect(0, Y(b), W, Y(a) - Y(b)) }
  // Tail band: deep altitude blue swept with the fin, signal-yellow leading stripe
  const swoop = (off: number, col: string) => {
    g.fillStyle = col
    for (const dir of [1, -1]) {
      g.beginPath()
      const at = (d: number) => Y(180 + dir * d)
      g.moveTo(X(-9.2 + off), at(0)); g.bezierCurveTo(X(-10.6 + off), at(40), X(-13.0 + off), at(80), X(-15.6 + off), at(131))
      g.lineTo(W, at(131)); g.lineTo(W, at(0)); g.closePath(); g.fill()
    }
  }
  swoop(0.55, '#ffc400'); swoop(0, '#0e3a5c')
  // Skin panel joints
  g.strokeStyle = 'rgba(60,78,90,0.22)'; g.lineWidth = 1.6
  for (let m = -17; m < 15.2; m += 2.55) { g.beginPath(); g.moveTo(X(m), 0); g.lineTo(X(m), H); g.stroke() }
  for (const d of [62, 118, 150, 210, 242, 298]) { g.beginPath(); g.moveTo(X(13), Y(d)); g.lineTo(X(-16), Y(d)); g.stroke() }
  // Belly streaks
  for (let i = 0; i < 240; i++) {
    const x = Math.random() * W, y = (Math.random() < 0.5 ? Math.random() * 0.12 : 0.88 + Math.random() * 0.12) * H, l = 60 + Math.random() * 260
    const s = g.createLinearGradient(x, 0, x + l, 0); s.addColorStop(0, 'rgba(48,56,62,0.12)'); s.addColorStop(1, 'rgba(48,56,62,0)')
    g.fillStyle = s; g.fillRect(x, y, l, 2 + Math.random() * 5)
  }
  const box = (ctx: CanvasRenderingContext2D, m: number, deg: number, w: number, h: number, r: number) => {
    const pw = (w / LEN) * W, ph = (h / (2 * Math.PI * R)) * H
    ctx.beginPath(); ctx.roundRect(X(m) - pw / 2, Y(deg) - ph / 2, pw, ph, r); return ctx
  }
  for (const deg of [104, 256]) {
    for (let m = 11.4; m > -12.6; m -= 0.533) { // cabin windows
      if (Math.abs(m - 0.4) < 0.2) continue
      g.fillStyle = '#c4ccd1'; box(g, m, deg, 0.33, 0.47, 12).fill()
      g.fillStyle = '#0a141b'; box(g, m, deg, 0.23, 0.35, 10).fill()
      rg.fillStyle = 'rgb(0,16,0)'; box(rg, m, deg, 0.23, 0.35, 10).fill()
    }
    g.strokeStyle = 'rgba(40,56,68,0.75)'; g.lineWidth = 3.2
    for (const m of [12.75, -13.9]) { box(g, m, deg - (deg < 180 ? 8 : -8), 0.88, 1.92, 16).stroke(); g.fillStyle = '#0a141b'; box(g, m, deg + (deg < 180 ? 5 : -5), 0.16, 0.24, 6).fill() }
    for (const m of [1.35, 0.35]) box(g, m, deg, 0.62, 1.0, 12).stroke()
  }
  // Flight-deck glazing: three panes a side, wrapped round the nose
  const pane = (pts: number[][]) => {
    for (const dir of [1, -1]) for (const ctx of [g, rg]) {
      ctx.beginPath(); pts.forEach(([m, d], i) => { const x = X(m), y = Y(180 + dir * d); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y) }); ctx.closePath()
      ctx.fillStyle = ctx === g ? '#081019' : 'rgb(0,10,0)'; ctx.fill()
      if (ctx === g) { ctx.strokeStyle = '#59666f'; ctx.lineWidth = 5; ctx.stroke() }
    }
  }
  pane([[15.42, 3], [14.72, 3], [14.62, 30], [15.32, 39]])
  pane([[15.26, 43], [14.56, 34], [14.0, 45], [14.52, 66], [15.1, 62]])
  pane([[14.4, 67], [13.9, 48], [13.42, 53], [13.62, 69]])
  // Titles, one per side, each turned to read correctly from outside
  g.fillStyle = '#0e3a5c'; g.font = '800 178px Overpass, Arial, sans-serif'; g.textBaseline = 'middle'
  const aspect = (W / LEN) / (H / (2 * Math.PI * R))
  g.save(); g.translate(X(10.9), Y(136)); g.scale(-aspect, 1); g.textAlign = 'right'; g.fillText('AEROPULSE', 0, 0); g.restore()
  g.save(); g.translate(X(10.9), Y(224)); g.scale(aspect, -1); g.textAlign = 'left'; g.fillText('AEROPULSE', 0, 0); g.restore()
  return { map: tex(c, true), roughnessMap: tex(rc, false) }
}

function paintWing() {
  const W = 1024, H = 2048, [c, g] = canvas(W, H)
  g.fillStyle = '#b9c1c6'; g.fillRect(0, 0, W, H)
  const y = (v: number) => H - v * H
  const chordX = (xc: number, under: boolean) => (under ? 1 - xc * 0.5 : xc * 0.5) * W
  for (const under of [false, true]) {
    g.fillStyle = '#d5dade'; const a = chordX(0, under), b = chordX(0.12, under) // bare-metal slats
    g.fillRect(Math.min(a, b), 0, Math.abs(b - a), H)
    g.strokeStyle = 'rgba(42,54,62,0.55)'; g.lineWidth = 2.4
    const line = (x0: number, v0: number, x1: number, v1: number) => { g.beginPath(); g.moveTo(chordX(x0, under), y(v0)); g.lineTo(chordX(x1, under), y(v1)); g.stroke() }
    line(0.12, 0.05, 0.14, 0.84); line(0.72, 0.09, 0.70, 0.62); line(0.70, 0.63, 0.72, 0.83)
    for (const v of [0.09, 0.32, 0.62, 0.83]) line(0.71, v, 1, v)
    for (const v of [0.2, 0.36, 0.5, 0.66, 0.82]) line(0, v, 0.13, v)
    g.strokeStyle = 'rgba(42,54,62,0.16)'; g.lineWidth = 1.4
    for (let v = 0.06; v < 0.84; v += 0.045) line(0.14, v, 0.70, v)
    for (const x of [0.28, 0.42, 0.56]) line(x, 0.05, x, 0.84)
  }
  g.fillStyle = '#0e3a5c'; g.fillRect(0, 0, W, H * 0.095) // winglet
  g.fillStyle = '#ffc400'; g.fillRect(0, H * 0.095, W, H * 0.012)
  return tex(c, true)
}

function engine(mats: Mats) {
  const g = new THREE.Group()
  const lathe = (pts: number[][], m: THREE.Material) => {
    const geo = new THREE.LatheGeometry(pts.map(([x, r]) => new THREE.Vector2(r, x)), 64)
    geo.rotateZ(-Math.PI / 2)
    const mesh = new THREE.Mesh(geo, m); mesh.castShadow = true; g.add(mesh); return mesh
  }
  lathe([[-2.35, 0.70], [-1.9, 0.86], [-1.0, 1.05], [0.2, 1.13], [1.2, 1.11], [1.68, 1.03]], mats.nacelle)
  lathe([[1.68, 1.03], [1.84, 0.985], [1.90, 0.93], [1.85, 0.875], [1.7, 0.85]], mats.metal)
  lathe([[1.7, 0.85], [1.2, 0.83], [0.95, 0.845]], mats.duct)
  lathe([[-2.35, 0.70], [-2.2, 0.66], [-1.2, 0.7]], mats.dark)
  lathe([[-3.05, 0.30], [-2.7, 0.42], [-2.1, 0.52], [-1.2, 0.56]], mats.hot)
  lathe([[-3.6, 0.012], [-3.2, 0.13], [-2.8, 0.24], [-2.4, 0.27]], mats.hot)
  const disc = new THREE.Mesh(new THREE.CircleGeometry(0.84, 48), mats.dark); disc.rotation.y = Math.PI / 2; disc.position.x = 0.86; g.add(disc)
  const fan = new THREE.Group(); fan.name = 'fan'; fan.position.x = 1.0
  const blade = new THREE.PlaneGeometry(0.25, 0.62, 3, 8), p = blade.attributes.position as THREE.BufferAttribute
  for (let i = 0; i < p.count; i++) {
    const r = p.getY(i) + 0.31, tw = lerp(0.35, 1.05, r / 0.62), x = p.getX(i) * lerp(0.7, 1.12, r / 0.62)
    p.setXYZ(i, Math.cos(tw) * x, r + 0.21, Math.sin(tw) * x)
  }
  blade.computeVertexNormals()
  const blades = new THREE.InstancedMesh(blade, mats.blade, 24), m4 = new THREE.Matrix4()
  for (let i = 0; i < 24; i++) blades.setMatrixAt(i, m4.makeRotationX((i / 24) * Math.PI * 2))
  fan.add(blades)
  const cone = new THREE.LatheGeometry([[0, 0.23], [0.14, 0.21], [0.3, 0.13], [0.42, 0.01]].map(([x, r]) => new THREE.Vector2(r, x)), 32); cone.rotateZ(-Math.PI / 2)
  fan.add(new THREE.Mesh(cone, mats.dark))
  const swirl = new THREE.Mesh(new THREE.TorusGeometry(0.13, 0.014, 8, 24, 3.6), mats.white); swirl.rotation.y = Math.PI / 2; swirl.position.x = 0.28; fan.add(swirl)
  g.add(fan)
  return g
}

function gear(mats: Mats) {
  const g = new THREE.Group(), cyl = (r: number, h: number, m: THREE.Material) => { const c = new THREE.Mesh(new THREE.CylinderGeometry(r, r, h, 20), m); c.castShadow = true; return c }
  const wheel = (r: number, w: number) => {
    const o = new THREE.Group()
    const pts = [[-w / 2, r * 0.55], [-w / 2, r * 0.86], [-w * 0.36, r * 0.98], [0, r], [w * 0.36, r * 0.98], [w / 2, r * 0.86], [w / 2, r * 0.55]].map(([x, y]) => new THREE.Vector2(y, x))
    const tyre = new THREE.Mesh(new THREE.LatheGeometry(pts, 36), mats.rubber); tyre.rotation.x = Math.PI / 2; tyre.castShadow = true
    const hub = cyl(r * 0.56, w * 0.82, mats.nacelle); hub.rotation.x = Math.PI / 2
    o.add(tyre, hub); return o
  }
  const leg = (x: number, z: number, top: number, r: number, gap: number, foot: number) => {
    const s = cyl(0.115, top - foot - r, mats.nacelle); s.position.set(x, (top + foot + r) / 2, z); g.add(s)
    const oleo = cyl(0.07, 0.7, mats.metal); oleo.position.set(x, foot + r + 0.3, z); g.add(oleo)
    const brace = cyl(0.045, 1.5, mats.nacelle); brace.position.set(x + 0.42, foot + r + 1.0, z); brace.rotation.z = 0.6; g.add(brace)
    const axle = cyl(0.06, gap * 2 + 0.2, mats.metal); axle.rotation.x = Math.PI / 2; axle.position.set(x, foot + r, z); g.add(axle)
    for (const d of [-gap, gap]) { const w = wheel(r, r * 0.68); w.position.set(x, foot + r, z + d); g.add(w) }
  }
  leg(12.1, 0, -1.55, 0.38, 0.25, GEAR_Y)
  for (const z of [-3.8, 3.8]) {
    leg(-0.75, z, -0.7, 0.58, 0.46, GEAR_Y)
    const door = new THREE.Mesh(new THREE.BoxGeometry(1.1, 1.35, 0.05), mats.wing); door.position.set(-0.75, -1.6, z * 1.09); door.castShadow = true; g.add(door)
  }
  for (const z of [-0.42, 0.42]) { const d = new THREE.Mesh(new THREE.BoxGeometry(1.5, 0.62, 0.04), mats.white); d.position.set(12.6, -2.2, z); g.add(d) }
  return g
}

/** Height of the tyre contact patch below the fuselage axis. */
export const GEAR_Y = -3.62

type Mats = Record<'body' | 'wing' | 'nacelle' | 'metal' | 'duct' | 'dark' | 'hot' | 'blade' | 'white' | 'rubber' | 'fin' | 'glow', THREE.Material>

export interface Airliner { group: THREE.Group; fans: THREE.Object3D[]; gear: THREE.Group; strobes: THREE.Mesh[]; beacon: THREE.Mesh; landing: THREE.Mesh[]; dispose(): void }

export function buildAirliner(): Airliner {
  const paint = paintFuselage(), wingMap = paintWing()
  const P = (o: THREE.MeshPhysicalMaterialParameters) => new THREE.MeshPhysicalMaterial(o)
  const mats: Mats = {
    body: P({ map: paint.map, roughnessMap: paint.roughnessMap, roughness: 1, clearcoat: 0.75, clearcoatRoughness: 0.12 }),
    wing: P({ map: wingMap, roughness: 0.5, metalness: 0.08, clearcoat: 0.2, clearcoatRoughness: 0.35 }),
    fin: P({ color: '#0e3a5c', roughness: 0.4, clearcoat: 0.45, clearcoatRoughness: 0.25 }),
    nacelle: P({ color: '#e6eaec', roughness: 0.34, clearcoat: 0.6, clearcoatRoughness: 0.15, side: THREE.DoubleSide }),
    metal: P({ color: '#dfe3e6', roughness: 0.14, metalness: 1, side: THREE.DoubleSide }),
    duct: P({ color: '#59636a', roughness: 0.55, metalness: 0.4, side: THREE.DoubleSide }),
    dark: P({ color: '#0c1115', roughness: 0.6, side: THREE.DoubleSide }),
    hot: P({ color: '#6d655d', roughness: 0.36, metalness: 0.95, side: THREE.DoubleSide }),
    blade: P({ color: '#394249', roughness: 0.3, metalness: 0.85, side: THREE.DoubleSide }),
    white: P({ color: '#eef1f2', roughness: 0.35 }),
    rubber: P({ color: '#15181a', roughness: 0.88 }),
    glow: new THREE.MeshBasicMaterial({ color: '#ffffff', toneMapped: false }),
  }
  const group = new THREE.Group()
  const add = (geo: THREE.BufferGeometry, m: THREE.Material) => { const o = new THREE.Mesh(geo, m); o.castShadow = o.receiveShadow = true; group.add(o); return o }
  add(fuselage(), mats.body)
  add(fin(), mats.fin)
  const fairing = add(new THREE.SphereGeometry(1, 48, 32), P({ color: '#a9b4bb', roughness: 0.4, clearcoat: 0.4 })); fairing.scale.set(6.1, 0.98, 2.02); fairing.position.set(0.6, -1.32, 0)
  const fans: THREE.Object3D[] = []
  for (const side of [1, -1] as const) {
    add(wing(side), mats.wing); add(stabiliser(side), mats.wing)
    const e = engine(mats); e.position.set(4.15, -2.12, 5.75 * side); group.add(e); fans.push(e.getObjectByName('fan')!)
    const pylon = add(new THREE.SphereGeometry(1, 24, 16), mats.nacelle); pylon.scale.set(2.7, 0.62, 0.17); pylon.position.set(2.5, -1.02, 5.75 * side); pylon.rotation.z = -0.1
    for (const [z, l] of [[3.4, 1.7], [8.3, 1.45], [11.3, 1.15]]) { // flap-track fairings
      const f = add(new THREE.SphereGeometry(1, 20, 14), mats.wing); f.scale.set(l, 0.2, 0.15); f.position.set(4.55 - (z - 0.6) * 0.515 - (z < 5.9 ? 4.9 : 3.1), -1.22 + z * 0.093, z * side)
    }
  }
  const g = gear(mats); group.add(g)
  const lamp = (x: number, y: number, z: number, col: string, r = 0.075) => { const m = new THREE.Mesh(new THREE.SphereGeometry(r, 12, 10), new THREE.MeshBasicMaterial({ color: col, toneMapped: false })); m.position.set(x, y, z); group.add(m); return m }
  lamp(-3.35, 0.95, 15.85, '#3dff8a'); lamp(-3.35, 0.95, -15.85, '#ff3a30')
  const strobes = [lamp(-4.9, 0.95, 15.85, '#ffffff', 0.1), lamp(-4.9, 0.95, -15.85, '#ffffff', 0.1), lamp(-20.4, 1.3, 0, '#ffffff', 0.09)]
  const beacon = lamp(1.2, 2.1, 0, '#ff3a24', 0.11)
  const landing = [lamp(4.4, -0.95, 2.35, '#fff6e0', 0.13), lamp(4.4, -0.95, -2.35, '#fff6e0', 0.13)]
  return {
    group, fans, gear: g, strobes, beacon, landing,
    dispose() {
      group.traverse((o) => { const m = o as THREE.Mesh; if (m.isMesh) { m.geometry.dispose(); (Array.isArray(m.material) ? m.material : [m.material]).forEach((x) => x.dispose()) } })
      paint.map.dispose(); paint.roughnessMap.dispose(); wingMap.dispose()
    },
  }
}
