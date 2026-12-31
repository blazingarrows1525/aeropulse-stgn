// Contiguous US on an Albers equal-area projection, 1 unit = 50 km.
import { feature, mesh } from 'topojson-client'
import atlas from 'us-atlas/states-10m.json'
import * as THREE from 'three'

const rad = Math.PI / 180, p1 = 29.5 * rad, p2 = 45.5 * rad, p0 = 38 * rad, l0 = -96 * rad
const n = (Math.sin(p1) + Math.sin(p2)) / 2, C = Math.cos(p1) ** 2 + 2 * n * Math.sin(p1)
const rho = (p: number) => Math.sqrt(C - 2 * n * Math.sin(p)) / n, r0 = rho(p0), K = 6371 / 50

export function project(lon: number, lat: number): [number, number] {
  const r = rho(lat * rad), a = n * (lon * rad - l0)
  return [r * Math.sin(a) * K, -(r0 - r * Math.cos(a)) * K]
}
function unproject(x: number, z: number): [number, number] {
  const X = x / K, Y = r0 + z / K, r = Math.hypot(X, Y), a = Math.atan2(X, Y)
  return [(a / n + l0) / rad, Math.asin((C - (r * n) ** 2) / (2 * n)) / rad]
}

export const isLower48 = (a: { lat: number; lon: number }) => a.lon > -126 && a.lon < -66 && a.lat > 24 && a.lat < 50
export const MAP = { w: 104, h: 66 }
const SKIP = new Set(['02', '15', '60', '66', '69', '72', '78'])

type Ring = [number, number][]
export interface Land { top: THREE.BufferGeometry; wall: THREE.BufferGeometry; tint: THREE.CanvasTexture; height: (x: number, z: number) => number }

export async function buildLand(): Promise<Land> {
  const topo = atlas as any
  const states = (feature(topo, topo.objects.states) as any).features.filter((f: any) => !SKIP.has(String(f.id).padStart(2, '0')))
  const rings = (g: any): Ring[] => (g.type === 'Polygon' ? g.coordinates : g.coordinates.flat())
  const img = new Image(); img.src = '/textures/earth-topology.png'; await img.decode()
  const ec = document.createElement('canvas'); ec.width = img.width; ec.height = img.height
  const eg = ec.getContext('2d', { willReadFrequently: true })!; eg.drawImage(img, 0, 0)
  const ed = eg.getImageData(0, 0, img.width, img.height).data
  const el = (x: number, y: number) => ed[(Math.min(img.height - 1, Math.max(0, y)) * img.width + ((x + img.width) % img.width)) * 4] / 255
  const cubic = (a: number, b: number, c: number, d: number, t: number) => b + 0.5 * t * (c - a + t * (2 * a - 5 * b + 4 * c - d + t * (3 * (b - c) + d - a)))
  const elevation = (lon: number, lat: number) => {
    const u = ((lon + 180) / 360) * img.width - 0.5, v = ((90 - lat) / 180) * img.height - 0.5, iu = Math.floor(u), iv = Math.floor(v), fu = u - iu, fv = v - iv
    const row = (j: number) => cubic(el(iu - 1, iv + j), el(iu, iv + j), el(iu + 1, iv + j), el(iu + 2, iv + j), fu)
    return Math.max(0, cubic(row(-1), row(0), row(1), row(2), fv))
  }
  const height = (x: number, z: number) => { const [lo, la] = unproject(x, z); return elevation(lo, la) * 5.2 }

  // Printed relief-map sheet: hypsometric tint, state lines, land mask in alpha.
  const W = 4096, H = Math.round((W * MAP.h) / MAP.w), cv = document.createElement('canvas'); cv.width = W; cv.height = H
  const g = cv.getContext('2d')!, px = (x: number) => (x / MAP.w + 0.5) * W, pz = (z: number) => (z / MAP.h + 0.5) * H
  const sw = 832, sh = 528, small = document.createElement('canvas'); small.width = sw; small.height = sh
  const sg = small.getContext('2d')!, id = sg.createImageData(sw, sh)
  const stops: [number, number[]][] = [[0, [186, 201, 187]], [0.07, [203, 212, 190]], [0.18, [222, 217, 188]], [0.34, [214, 196, 160]], [0.55, [190, 170, 143]], [0.8, [232, 230, 226]]]
  for (let j = 0; j < sh; j++) for (let i = 0; i < sw; i++) {
    const x = ((i + 0.5) / sw - 0.5) * MAP.w, z = ((j + 0.5) / sh - 0.5) * MAP.h, e = height(x, z) / 5.2
    const slope = (height(x + 0.35, z + 0.35) - height(x - 0.35, z - 0.35)) * 40
    let k = 0; while (k < stops.length - 2 && e > stops[k + 1][0]) k++
    const t = Math.min(1, Math.max(0, (e - stops[k][0]) / (stops[k + 1][0] - stops[k][0]))), o = (j * sw + i) * 4
    for (let c = 0; c < 3; c++) id.data[o + c] = Math.max(0, Math.min(255, stops[k][1][c] + (stops[k + 1][1][c] - stops[k][1][c]) * t - slope))
    id.data[o + 3] = 255
  }
  sg.putImageData(id, 0, 0)
  const path = new Path2D()
  for (const f of states) for (const r of rings(f.geometry)) { r.forEach(([lo, la], i) => { const [x, z] = project(lo, la); i ? path.lineTo(px(x), pz(z)) : path.moveTo(px(x), pz(z)) }); path.closePath() }
  g.save(); g.clip(path); g.imageSmoothingQuality = 'high'; g.drawImage(small, 0, 0, W, H); g.restore()
  g.strokeStyle = 'rgba(38,62,78,0.42)'; g.lineWidth = 2.6; g.lineJoin = 'round'; g.beginPath()
  const inner = mesh(topo, topo.objects.states, (a: any, b: any) => a !== b && !SKIP.has(String(a.id)) && !SKIP.has(String(b.id))) as any
  for (const l of inner.coordinates as Ring[]) l.forEach(([lo, la], i) => { const [x, z] = project(lo, la); i ? g.lineTo(px(x), pz(z)) : g.moveTo(px(x), pz(z)) })
  g.stroke()
  const tint = new THREE.CanvasTexture(cv); tint.colorSpace = THREE.SRGBColorSpace; tint.anisotropy = 16

  const top = new THREE.PlaneGeometry(MAP.w, MAP.h, 416, 264); top.rotateX(-Math.PI / 2)
  const p = top.attributes.position as THREE.BufferAttribute
  for (let i = 0; i < p.count; i++) p.setY(i, height(p.getX(i), p.getZ(i)))
  top.computeVertexNormals()

  const pos: number[] = [], idx: number[] = []
  const shore = mesh(topo, topo.objects.states, (a: any, b: any) => a === b && !SKIP.has(String(a.id))) as any
  for (const l of shore.coordinates as Ring[]) {
    const s = pos.length / 3
    l.forEach(([lo, la]) => { const [x, z] = project(lo, la); pos.push(x, height(x, z) + 0.01, z, x, -1.3, z) })
    for (let i = 0; i < l.length - 1; i++) { const a = s + i * 2; idx.push(a, a + 1, a + 2, a + 2, a + 1, a + 3) }
  }
  const wall = new THREE.BufferGeometry(); wall.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); wall.setIndex(idx); wall.computeVertexNormals()
  return { top, wall, tint, height }
}

const RAMP = ['#dfe8ea', '#ffd35c', '#ff7a3d', '#b3123a'].map((c) => new THREE.Color(c)), AT = [0, 0.38, 0.68, 1]
/** Sequential scale shared by the pins and the on-screen legend. */
export function ramp(t: number, out = new THREE.Color()) {
  t = Math.min(1, Math.max(0, t)); let i = 0; while (i < 2 && t > AT[i + 1]) i++
  return out.copy(RAMP[i]).lerp(RAMP[i + 1], (t - AT[i]) / (AT[i + 1] - AT[i]))
}
