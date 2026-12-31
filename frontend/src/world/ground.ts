// Pavement for the gate and runway scenes: procedural concrete and asphalt whose
// roughness responds to rain, plus painted markings drawn to FAA proportions.
import * as THREE from 'three'

function make(w: number, h: number, draw: (g: CanvasRenderingContext2D) => void, srgb: boolean, repeat?: [number, number]) {
  const c = document.createElement('canvas'); c.width = w; c.height = h
  draw(c.getContext('2d')!)
  const t = new THREE.CanvasTexture(c)
  t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace
  t.anisotropy = 16
  if (repeat) { t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(...repeat) }
  return t
}

function speckle(g: CanvasRenderingContext2D, n: number, w: number, h: number, light: string, dark: string) {
  for (let i = 0; i < n; i++) { g.fillStyle = Math.random() < 0.5 ? light : dark; const r = Math.random() * 1.7 + 0.4; g.fillRect(Math.random() * w, Math.random() * h, r, r) }
}

/** Physical pavement with a wetness uniform: puddles form in the low spots first. */
export function pavement(kind: 'concrete' | 'asphalt' | 'grass', size: number, slab: number) {
  const S = 1024, rep: [number, number] = [size / slab, size / slab]
  const col = kind === 'concrete' ? ['#a3a6a4', 'rgba(255,255,255,0.13)', 'rgba(20,24,28,0.16)'] : kind === 'grass' ? ['#66753f', 'rgba(196,196,120,0.20)', 'rgba(24,38,14,0.34)'] : ['#4b4f53', 'rgba(255,255,255,0.12)', 'rgba(0,0,0,0.28)']
  const map = make(S, S, (g) => {
    g.fillStyle = col[0]; g.fillRect(0, 0, S, S)
    for (let i = 0; i < 42; i++) {
      const x = Math.random() * S, y = Math.random() * S, r = 60 + Math.random() * 230, s = g.createRadialGradient(x, y, 0, x, y, r)
      s.addColorStop(0, Math.random() < 0.55 ? 'rgba(30,34,38,0.10)' : 'rgba(255,255,255,0.07)'); s.addColorStop(1, 'rgba(0,0,0,0)')
      g.fillStyle = s; g.fillRect(0, 0, S, S)
    }
    speckle(g, 42000, S, S, col[1], col[2])
    if (kind === 'grass') for (let i = 0; i < 26000; i++) { g.strokeStyle = Math.random() < 0.5 ? col[1] : col[2]; const x = Math.random() * S, y = Math.random() * S; g.beginPath(); g.moveTo(x, y); g.lineTo(x + Math.random() * 5 - 2.5, y - 3 - Math.random() * 8); g.stroke() }
    if (kind === 'concrete') { // 2 x 2 slabs with sealed joints
      for (let i = 0; i < 4; i++) { g.fillStyle = `rgba(${Math.random() < 0.5 ? '255,255,255' : '20,26,30'},${Math.random() * 0.07})`; g.fillRect((i % 2) * S / 2, (i >> 1) * S / 2, S / 2, S / 2) }
      g.strokeStyle = 'rgba(34,38,41,0.75)'; g.lineWidth = 3.4
      for (const k of [0, S / 2, S]) { g.beginPath(); g.moveTo(k, 0); g.lineTo(k, S); g.moveTo(0, k); g.lineTo(S, k); g.stroke() }
      for (let i = 0; i < 5; i++) { const x = Math.random() * S, y = Math.random() * S, r = 8 + Math.random() * 26, s = g.createRadialGradient(x, y, 0, x, y, r); s.addColorStop(0, 'rgba(14,16,18,0.42)'); s.addColorStop(1, 'rgba(14,16,18,0)'); g.fillStyle = s; g.fillRect(x - r, y - r, r * 2, r * 2) }
    }
  }, true, rep)
  const mat = new THREE.MeshStandardMaterial({ map, roughness: 0.92, metalness: 0 })
  const wet = { value: 0 }
  mat.onBeforeCompile = (s) => {
    s.uniforms.uWet = wet
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vW;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvW = (modelMatrix * vec4(position, 1.0)).xyz;')
    s.fragmentShader = s.fragmentShader
      .replace('#include <common>', `#include <common>
        varying vec3 vW; uniform float uWet;
        float h2(vec2 p){ return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453); }
        float vn(vec2 p){ vec2 i = floor(p), f = fract(p); f = f*f*(3.0-2.0*f); return mix(mix(h2(i), h2(i+vec2(1,0)), f.x), mix(h2(i+vec2(0,1)), h2(i+vec2(1,1)), f.x), f.y); }
        float pool(vec2 p){ return vn(p*0.09)*0.55 + vn(p*0.27+7.0)*0.3 + vn(p*0.8+3.0)*0.15; }`)
      .replace('#include <map_fragment>', `#include <map_fragment>
        float low = pool(vW.xz);
        float broad = vn(vW.xz * 0.021) - 0.5;
        diffuseColor.rgb *= 1.0 + broad * 0.22;
        float puddle = smoothstep(0.66 - uWet * 0.34, 0.74 - uWet * 0.30, low) * step(0.02, uWet);
        diffuseColor.rgb *= mix(1.0, 0.56, uWet * 0.75 + puddle * 0.25);`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
        roughnessFactor = mix(mix(roughnessFactor, 0.42, uWet), 0.045, puddle);`)
  }
  return { mat, wet, dispose() { map.dispose(); mat.dispose() } }
}

const paintMat = (map: THREE.Texture) => new THREE.MeshStandardMaterial({ map, transparent: true, roughness: 0.62, polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2, depthWrite: false })

function worn(g: CanvasRenderingContext2D, w: number, h: number, n: number) {
  g.globalCompositeOperation = 'destination-out'
  for (let i = 0; i < n; i++) { g.fillStyle = `rgba(0,0,0,${Math.random() * 0.5})`; const r = Math.random() * 3.2 + 0.5; g.fillRect(Math.random() * w, Math.random() * h, r * 2.4, r) }
  g.globalCompositeOperation = 'source-over'
}

/** Stand lead-in line, stop bar and safety envelope for one narrow-body stand. */
export function standMarkings() {
  const W = 2048, H = 2048, m = W / 64 // 64 m square centred on the stand
  const map = make(W, H, (g) => {
    const X = (x: number) => W / 2 + x * m, Y = (z: number) => H / 2 + z * m
    const line = (pts: number[][], w: number, col: string, dash: number[] = []) => { g.strokeStyle = col; g.lineWidth = w * m; g.setLineDash(dash.map((d) => d * m)); g.beginPath(); pts.forEach(([x, z], i) => (i ? g.lineTo(X(x), Y(z)) : g.moveTo(X(x), Y(z)))); g.stroke() }
    line([[-32, 0], [16.5, 0]], 0.42, '#1b1d1e'); line([[-32, 0], [16.5, 0]], 0.18, '#f0b400')
    line([[12.1, -2.4], [12.1, 2.4]], 0.5, '#1b1d1e'); line([[12.1, -2.3], [12.1, 2.3]], 0.28, '#f0b400')
    line([[-30, -21], [21, -21], [25, -14], [25, 14], [21, 21], [-30, 21]], 0.2, '#c0301f')
    line([[-30, -22], [21.4, -22], [26, -14.4], [26, 14.4], [21.4, 22], [-30, 22]], 0.16, '#eceeee', [1.6, 1.1])
    g.save(); g.translate(X(17.6), Y(-3.1)); g.rotate(Math.PI / 2); g.fillStyle = '#f0b400'; g.font = `800 ${2.6 * m}px Overpass, Arial`; g.fillText('B12', 0, 0); g.restore()
    worn(g, W, H, 26000)
  }, true)
  return paintMat(map)
}

export const RUNWAY = { width: 45, length: 900 }

/** Threshold bars, designator, touchdown zone and centreline. x runs along the runway. */
export function runwayMarkings() {
  const W = 8192, H = 512, sx = W / RUNWAY.length, sz = H / RUNWAY.width
  const map = make(W, H, (g) => {
    const rect = (x: number, z: number, l: number, w: number) => { g.fillStyle = '#eef0f0'; g.fillRect(x * sx, (z + RUNWAY.width / 2 - w / 2) * sz, l * sx, w * sz) }
    for (const s of [-1, 1]) {
      rect(0, s * 21.9, RUNWAY.length, 0.9)
      for (let i = 0; i < 6; i++) rect(8, s * (3.0 + i * 3.25), 45, 1.75)
      rect(300, s * 9, 45, 6)
      for (const [x, n] of [[150, 3], [450, 2], [600, 2], [750, 1]]) for (let i = 0; i < n; i++) rect(x, s * (9 + i * 3.2), 22.5, 1.8)
    }
    for (let x = 95; x < RUNWAY.length; x += 60) rect(x, 0, 36, 0.9)
    for (const s of [-1, 1]) for (let i = 0; i < 900; i++) { // tyre rubber in the touchdown zone
      g.fillStyle = `rgba(16,17,18,${Math.random() * 0.13})`; g.fillRect((110 + Math.random() * 330) * sx, (22.5 + s * (3.6 + (Math.random() + Math.random() - 1) * 2.6)) * sz, (25 + Math.random() * 90) * sx, 0.3 * sz)
    }
    worn(g, W, H, 0)
  }, true)
  return paintMat(map)
}

export function signTexture(lines: string[], fg: string, bg: string, w = 1024, h = 512) {
  return make(w, h, (g) => {
    g.fillStyle = bg; g.fillRect(0, 0, w, h); g.fillStyle = fg; g.textAlign = 'center'; g.textBaseline = 'middle'
    const [big, small] = lines
    let fs = h * 0.46; g.font = `700 ${fs}px B612, sans-serif`
    g.fillText(big, w / 2, h * (small ? 0.36 : 0.52), w * 0.92)
    if (small) { fs = h * 0.2; g.font = `700 ${fs}px B612, sans-serif`; while (g.measureText(small).width > w * 0.92 && fs > 20) { fs -= 3; g.font = `700 ${fs}px B612, sans-serif` } g.fillText(small, w / 2, h * 0.78) }
  }, true)
}
