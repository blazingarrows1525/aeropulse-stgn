// The accuracy scale is a runway: distance along it is ROC-AUC. The leaked 2015
// score sits beyond a yellow X, which on a real airfield marks closed pavement.
import { useFrame, useThree } from '@react-three/fiber'
import { useEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import { RUNWAY, pavement, runwayMarkings, signTexture } from './ground'
import { skyTarget, stage } from './Stage'

export interface Mark { id: string; label: string; auc: number; tone: 'ours' | 'base' | 'void' }
const LO = 0.55, HI = 0.92
export const along = (auc: number) => 70 + ((auc - LO) / (HI - LO)) * (RUNWAY.length - 110)

function Board({ m, side, on }: { m: Mark; side: number; on: boolean }) {
  const [fg, bg] = m.tone === 'ours' ? ['#14120a', '#ffc400'] : m.tone === 'void' ? ['#ffffff', '#b3121f'] : ['#ffc400', '#0a0d0f']
  const map = useMemo(() => signTexture([m.auc.toFixed(3), m.label], fg, bg), [m, fg, bg]), x = along(m.auc), g = useRef<THREE.Group>(null!)
  useEffect(() => () => map.dispose(), [map])
  useFrame((_, dt) => { const s = g.current.scale.x + ((on ? 1.22 : 1) - g.current.scale.x) * (1 - Math.exp(-dt * 8)); g.current.scale.setScalar(s) })
  return <group ref={g} position={[x, 0, side * 29.5]} rotation={[0, -Math.PI / 2 - side * 0.2, 0]}>
    <mesh position={[0, 3.1, 0]} castShadow><boxGeometry args={[9.4, 4.7, 0.7]} /><meshStandardMaterial color="#23292d" roughness={0.5} metalness={0.4} /></mesh>
    <mesh position={[0, 3.1, 0.37]}><planeGeometry args={[9, 4.3]} /><meshStandardMaterial map={map} emissiveMap={map} emissive="#ffffff" emissiveIntensity={0.42} roughness={0.5} /></mesh>
    {[-3.4, 3.4].map((o) => <mesh key={o} position={[o, 0.4, 0]} castShadow><cylinderGeometry args={[0.14, 0.14, 0.8, 12]} /><meshStandardMaterial color="#e2a900" /></mesh>)}
  </group>
}

export function RunwayScene({ marks, focus }: { marks: Mark[]; focus: string }) {
  const { camera, size } = useThree(), tar = useMemo(() => { const p = pavement('asphalt', RUNWAY.length, 22); p.mat.map!.repeat.set((RUNWAY.length + 60) / 22, (RUNWAY.width + 14) / 22); return p }, []), paint = useMemo(runwayMarkings, [])
  const grass = useMemo(() => { return pavement('grass', 3000, 42) }, [])
  const lights = useRef<THREE.InstancedMesh>(null!), v = useMemo(() => ({ x: 0, look: new THREE.Vector3(), first: true }), [])
  const n = Math.floor(RUNWAY.length / 30) + 1, voidX = along(0.885)
  useEffect(() => {
    const o = new THREE.Object3D(), c = new THREE.Color()
    for (let i = 0; i < n * 2; i++) { const x = (i >> 1) * 30; o.position.set(x, 0.24, (i % 2 ? 1 : -1) * 24); o.updateMatrix(); lights.current.setMatrixAt(i, o.matrix); lights.current.setColorAt(i, c.set(x < 5 ? '#35ff9a' : x > voidX - 25 ? '#ff3b30' : x > RUNWAY.length - 330 ? '#ffd45c' : '#fffbe8')) }
    lights.current.instanceMatrix.needsUpdate = true; if (lights.current.instanceColor) lights.current.instanceColor.needsUpdate = true
    skyTarget.shadow = 75; skyTarget.fog = 0.0007
    return () => { skyTarget.fog = 0; tar.dispose(); paint.map?.dispose(); paint.dispose(); grass.dispose() }
  }, [n, voidX, tar, paint, grass])
  useFrame((_, dt) => {
    const cam = camera as THREE.PerspectiveCamera, k = v.first ? 1 : 1 - Math.exp(-dt * 1.9), m = marks.find((q) => q.id === focus) ?? marks[0], i = marks.indexOf(m), side = i % 2 ? 1 : -1
    v.first = false; v.x += (along(m.auc) - v.x) * k
    stage.yaw += (stage.yawTo - stage.yaw) * k; stage.pitch += (stage.pitchTo - stage.pitch) * k
    const free = Math.max(300, size.width - stage.left), back = THREE.MathUtils.clamp((74 * size.height) / free, 66, 130), a = stage.yaw * 0.5
    const zt = side * 6, px = v.x - Math.cos(a) * back, pz = Math.sin(a) * back
    cam.position.x += (px - cam.position.x) * (k === 1 ? 1 : Math.min(1, k * 1.4)); cam.position.y += (15 + stage.pitch * 34 - cam.position.y) * k; cam.position.z += (pz + zt - cam.position.z) * k
    cam.position.y = Math.max(2.5, cam.position.y)
    v.look.set(v.x + 10, 2.5, side * (free < 620 ? 25 : 9)); if (cam.fov !== 38) { cam.fov = 38; cam.updateProjectionMatrix() }
    cam.lookAt(v.look)
  })
  const cross = (r: number) => <mesh rotation={[-Math.PI / 2, 0, r]} position={[voidX - 8, 0.05, 0]}><planeGeometry args={[46, 5.4]} /><meshStandardMaterial color="#ffc400" roughness={0.6} polygonOffset polygonOffsetFactor={-3} /></mesh>
  return <group>
    <mesh rotation={[-Math.PI / 2, 0, 0]} position={[450, -0.06, 0]} receiveShadow material={grass.mat}><planeGeometry args={[3000, 3000]} /></mesh>
    <mesh rotation={[-Math.PI / 2, 0, 0]} position={[RUNWAY.length / 2, 0, 0]} receiveShadow material={tar.mat}><planeGeometry args={[RUNWAY.length + 60, RUNWAY.width + 14]} /></mesh>
    <mesh rotation={[-Math.PI / 2, 0, 0]} position={[RUNWAY.length / 2, 0.02, 0]} receiveShadow material={paint}><planeGeometry args={[RUNWAY.length, RUNWAY.width]} /></mesh>
    {cross(Math.PI / 4)}{cross(-Math.PI / 4)}
    <instancedMesh ref={lights} args={[undefined, undefined, n * 2]} frustumCulled={false}><sphereGeometry args={[0.24, 12, 10]} /><meshBasicMaterial toneMapped={false} /></instancedMesh>
    {marks.map((m, i) => <Board key={m.id} m={m} side={i % 2 ? 1 : -1} on={m.id === focus} />)}
  </group>
}
