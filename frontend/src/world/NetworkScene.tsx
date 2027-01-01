// The US as a physical relief model. Each pin is an airport; its height and
// colour are the value the current mode supplies.
import { Html, OrbitControls } from '@react-three/drei'
import { useFrame, useThree, type ThreeEvent } from '@react-three/fiber'
import { useEffect, useMemo, useRef, useState } from 'react'
import * as THREE from 'three'
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js'
import { buildLand, isLower48, project, ramp, type Land } from './geo'
import { skyTarget, stage } from './Stage'
import type { AirportNode, LiveAircraft, RouteEdge } from '../lib/api'

export interface LearnedEdge { source: string; target: string; weight: number }
export interface Pins { value: Record<string, number>; max: number; category?: Record<string, number>; labels: string[]; hub?: string; pulse: number; unit: string; selected?: string }
const CAT = ['#36b37e', '#4c8dff', '#ef4444', '#d946ef'].map((c) => new THREE.Color(c))

function tinyJet() {
  const part = (g: THREE.BufferGeometry, m: THREE.Matrix4) => g.applyMatrix4(m).toNonIndexed()
  const M = (x: number, y: number, z: number, sx = 1, sy = 1, sz = 1) => new THREE.Matrix4().compose(new THREE.Vector3(x, y, z), new THREE.Quaternion(), new THREE.Vector3(sx, sy, sz))
  const tri = (pts: number[][]) => { const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute([...pts, pts[0], pts[2], pts[1]].flat(), 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(new Array(12).fill(0), 2)); g.computeVertexNormals(); return g }
  const body = new THREE.CapsuleGeometry(0.052, 0.86, 6, 14); body.rotateZ(Math.PI / 2)
  return mergeGeometries([part(body, M(0, 0, 0)),
    tri([[0.17, -0.01, 0], [-0.24, 0.02, 0.52], [-0.10, -0.01, 0]]), tri([[0.17, -0.01, 0], [-0.10, -0.01, 0], [-0.24, 0.02, -0.52]]),
    tri([[-0.34, 0.03, 0], [-0.5, 0.04, 0.19], [-0.46, 0.03, 0]]), tri([[-0.34, 0.03, 0], [-0.46, 0.03, 0], [-0.5, 0.04, -0.19]]),
    tri([[-0.28, 0.03, 0], [-0.5, 0.24, 0], [-0.46, 0.03, 0]])])!
}

export function NetworkScene({
  airports, routes, pins, onPick, learnedEdges = [], liveAircraft = [],
}: {
  airports: AirportNode[]; routes: RouteEdge[]; pins: Pins; onPick: (iata: string) => void; learnedEdges?: LearnedEdge[]; liveAircraft?: LiveAircraft[]
}) {
  const [land, setLand] = useState<Land | null>(null), [hover, setHover] = useState<string | null>(null)
  const { camera, size, gl } = useThree(), controls = useRef<any>(null), bars = useRef<THREE.InstancedMesh>(null!), caps = useRef<THREE.InstancedMesh>(null!), jets = useRef<THREE.InstancedMesh>(null!), liveJets = useRef<THREE.InstancedMesh>(null!), ring = useRef<THREE.Mesh>(null!)
  const nodes = useMemo(() => airports.filter(isLower48).map((a) => { const [x, z] = project(a.lon, a.lat); return { ...a, x, z, y: 0, r: 0.27 + Math.sqrt(a.pagerank) * 1.6 } }), [airports])
  const by = useMemo(() => new Map(nodes.map((n) => [n.iata, n])), [nodes])
  const heights = useRef(new Float32Array(nodes.length)), pulse = useRef(-9)
  const jetGeo = useMemo(tinyJet, [])
  useEffect(() => { let on = true; buildLand().then((l) => { if (!on) return; nodes.forEach((a) => { a.y = l.height(a.x, a.z) }); setLand(l) }); return () => { on = false } }, [nodes])
  useEffect(() => () => { land?.top.dispose(); land?.wall.dispose(); land?.tint.dispose() }, [land])

  const legs = useMemo(() => routes.map((r) => ({ a: by.get(r.origin), b: by.get(r.dest), late: r.del15_rate, vol: r.flights })).filter((r) => r.a && r.b && Math.hypot(r.a.x - r.b.x, r.a.z - r.b.z) > 6).slice(0, 110)
    .map((r, i) => {
      const A = new THREE.Vector3(r.a!.x, 0.4, r.a!.z), B = new THREE.Vector3(r.b!.x, 0.4, r.b!.z), mid = A.clone().lerp(B, 0.5); mid.y = 2.4 + A.distanceTo(B) * 0.17
      return { from: r.a!.iata, curve: new THREE.QuadraticBezierCurve3(A, mid, B), len: A.distanceTo(B), phase: (i * 0.618) % 1 }
    }), [routes, by])
  const arcs = useMemo(() => {
    const pos: number[] = []
    legs.forEach((l) => { const p = l.curve.getPoints(36); for (let i = 0; i < 36; i++) pos.push(...p[i].toArray(), ...p[i + 1].toArray()) })
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); return g
  }, [legs])
  useEffect(() => () => arcs.dispose(), [arcs])

  // Graph WaveNet learned adjacency corridors rendered when toggled on.
  const learnedArcs = useMemo(() => {
    if (!learnedEdges.length) return null
    const pos: number[] = []
    learnedEdges.slice(0, 32).forEach((e) => {
      const a = by.get(e.source), b = by.get(e.target)
      if (!a || !b) return
      const A = new THREE.Vector3(a.x, 1.3, a.z), B = new THREE.Vector3(b.x, 1.3, b.z), mid = A.clone().lerp(B, 0.5)
      mid.y = 4.5 + A.distanceTo(B) * 0.22
      const p = new THREE.QuadraticBezierCurve3(A, mid, B).getPoints(32)
      for (let i = 0; i < 32; i++) pos.push(...p[i].toArray(), ...p[i + 1].toArray())
    })
    if (!pos.length) return null
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3)); return g
  }, [learnedEdges, by])
  useEffect(() => () => { learnedArcs?.dispose() }, [learnedArcs])

  useEffect(() => {
    const cam = camera as THREE.PerspectiveCamera, free = Math.max(300, size.width - stage.left)
    const d = THREE.MathUtils.clamp((152 * size.height) / free, 92, 320)
    cam.fov = 34; cam.position.set(0, d * 0.66, d * 0.76); cam.updateProjectionMatrix()
    controls.current?.target.set(0, 0, 3); controls.current?.update()
    skyTarget.shadow = 62; skyTarget.fog = 0.0011
    return () => { skyTarget.fog = 0 }
  }, [camera, size.width, size.height])
  useEffect(() => { pulse.current = performance.now() }, [pins.pulse])

  const o = useMemo(() => new THREE.Object3D(), []), c = useMemo(() => new THREE.Color(), []), v = useMemo(() => ({ a: new THREE.Vector3(), b: new THREE.Vector3() }), [])
  useFrame(({ clock }, dt) => {
    if (!land || !bars.current) return
    const hub = pins.hub ? by.get(pins.hub) : undefined, since = (performance.now() - pulse.current) / 1000, front = stage.still ? 1e3 : since * 34
    nodes.forEach((n, i) => {
      const reached = !hub || Math.hypot(n.x - hub.x, n.z - hub.z) < front, t = reached ? (pins.value[n.iata] ?? 0) / pins.max : 0
      heights.current[i] += (Math.min(1, Math.max(0, t)) - heights.current[i]) * (stage.still ? 1 : 1 - Math.exp(-dt * 6))
      const h = 0.25 + heights.current[i] * 10.5
      o.position.set(n.x, n.y + h / 2, n.z); o.scale.set(n.r * (n.iata === pins.selected ? 1.35 : 1), h, n.r * (n.iata === pins.selected ? 1.35 : 1)); o.rotation.set(0, 0, 0); o.updateMatrix(); bars.current.setMatrixAt(i, o.matrix)
      bars.current.setColorAt(i, n.iata === pins.selected ? c.set('#ffc400') : ramp(heights.current[i], c))
      o.position.set(n.x, n.y + 0.06, n.z); o.scale.set(n.r * 2.1, 0.12, n.r * 2.1); o.updateMatrix(); caps.current.setMatrixAt(i, o.matrix)
      const k = pins.category?.[n.iata]; caps.current.setColorAt(i, k == null ? c.set(n.iata === pins.hub ? '#ffc400' : '#0e3a5c') : CAT[Math.round(k)] ?? CAT[0])
    })
    for (const m of [bars.current, caps.current]) { m.instanceMatrix.needsUpdate = true; if (m.instanceColor) m.instanceColor.needsUpdate = true }
    bars.current.computeBoundingSphere()
    legs.forEach((l, i) => {
      const t = stage.still ? l.phase : (l.phase + clock.elapsedTime * (0.9 / l.len)) % 1
      l.curve.getPoint(t, v.a); l.curve.getPoint(Math.min(1, t + 0.01), v.b)
      const d = v.b.sub(v.a), e = Math.min(1, t * 12, (1 - t) * 12)
      o.position.copy(v.a); o.rotation.set(0, Math.atan2(-d.z, d.x), Math.atan2(d.y, Math.hypot(d.x, d.z)), 'YZX'); o.scale.setScalar(liveAircraft.length ? 0 : 1.45 * e); o.updateMatrix(); jets.current.setMatrixAt(i, o.matrix)
    })
    o.rotation.order = 'XYZ'; jets.current.instanceMatrix.needsUpdate = true
    if (liveJets.current && liveAircraft.length) {
      liveAircraft.slice(0, 160).forEach((ac, i) => {
        const [x, z] = project(ac.lon, ac.lat)
        const h = 3.2 + Math.min(4.5, Math.max(0.6, (ac.alt_m || 9000) / 3000))
        o.position.set(x, h, z); o.rotation.set(0, -(ac.heading || 0) * (Math.PI / 180) + Math.PI / 2, 0); o.scale.setScalar(1.7); o.updateMatrix()
        liveJets.current.setMatrixAt(i, o.matrix)
      })
      liveJets.current.instanceMatrix.needsUpdate = true
    }
    const m = ring.current.material as THREE.MeshBasicMaterial; ring.current.visible = !!hub && since < 3.2 && !stage.still
    if (hub) { ring.current.position.set(hub.x, 1.9, hub.z); ring.current.scale.setScalar(Math.max(0.1, front)); m.opacity = 0.7 * Math.max(0, 1 - since / 3.2) }
  })

  const pick = (e: ThreeEvent<MouseEvent>) => { e.stopPropagation(); if (e.delta < 6 && e.instanceId != null) onPick(nodes[e.instanceId].iata) }
  const shown = [...(hover ? [hover] : []), ...(pins.selected ? [pins.selected] : []), ...pins.labels].reduce<string[]>((keep, id) => {
    const n = by.get(id)
    return n && !keep.some((k) => { const m = by.get(k)!; return Math.abs(m.x - n.x) < 11 && Math.abs(m.z - n.z) < 5.5 }) ? [...keep, id] : keep
  }, [])
  return <group>
    <OrbitControls ref={controls} makeDefault enablePan={false} minDistance={40} maxDistance={360} minPolarAngle={0.25} maxPolarAngle={1.32} minAzimuthAngle={-0.9} maxAzimuthAngle={0.9} enableDamping dampingFactor={0.07} enableZoom={!stage.coarse} rotateSpeed={0.6} zoomSpeed={0.6} />
    <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, -1.3, 0]} receiveShadow><circleGeometry args={[2600, 64]} /><meshPhysicalMaterial color="#2f6b8f" roughness={0.2} metalness={0.05} /></mesh>
    {land && <>
      <mesh geometry={land.top} receiveShadow castShadow><meshStandardMaterial map={land.tint} alphaTest={0.5} roughness={0.92} /></mesh>
      <mesh geometry={land.wall} castShadow><meshStandardMaterial color="#9aa48f" roughness={0.95} side={THREE.DoubleSide} /></mesh>
      <lineSegments geometry={arcs}><lineBasicMaterial color="#0e3a5c" transparent opacity={0.18} depthWrite={false} /></lineSegments>
      {learnedArcs && <lineSegments geometry={learnedArcs}><lineBasicMaterial color="#ffc400" transparent opacity={0.85} depthWrite={false} /></lineSegments>}
      <instancedMesh ref={bars} args={[undefined, undefined, nodes.length]} castShadow onClick={pick} onPointerMove={(e) => { e.stopPropagation(); if (e.instanceId != null) { setHover(nodes[e.instanceId].iata); gl.domElement.style.cursor = 'pointer' } }} onPointerOut={() => { setHover(null); gl.domElement.style.cursor = '' }}>
        <cylinderGeometry args={[0.82, 1, 1, 28]} /><meshPhysicalMaterial roughness={0.36} clearcoat={0.6} clearcoatRoughness={0.2} />
      </instancedMesh>
      <instancedMesh ref={caps} args={[undefined, undefined, nodes.length]} receiveShadow onClick={pick}><cylinderGeometry args={[1, 1, 1, 28]} /><meshStandardMaterial roughness={0.5} /></instancedMesh>
      <instancedMesh ref={jets} args={[jetGeo, undefined, legs.length]} castShadow frustumCulled={false}><meshStandardMaterial color="#f6f9fa" roughness={0.35} /></instancedMesh>
      {liveAircraft.length > 0 && <instancedMesh ref={liveJets} args={[jetGeo, undefined, Math.min(160, liveAircraft.length)]} castShadow frustumCulled={false}><meshStandardMaterial color="#ffc400" emissive="#ffc400" emissiveIntensity={0.35} roughness={0.3} /></instancedMesh>}
      <mesh ref={ring} rotation={[-Math.PI / 2, 0, 0]}><ringGeometry args={[0.965, 1, 128]} /><meshBasicMaterial color="#ffc400" transparent depthWrite={false} side={THREE.DoubleSide} /></mesh>
      {shown.map((id) => { const n = by.get(id); if (!n) return null; const val = pins.value[id] ?? 0
        return <Html key={id} position={[n.x, n.y + 1.5 + Math.min(1, val / pins.max) * 10.5, n.z]} center zIndexRange={[1, 0]} style={{ pointerEvents: 'none' }}><span className={`tag ${id === pins.hub || id === pins.selected || id === hover ? 'hot' : ''}`}>{id} {pins.hub ? val.toFixed(1) : val.toFixed(0)}{pins.unit}</span></Html> })}
    </>}
  </group>
}
