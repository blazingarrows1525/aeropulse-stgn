import { useFrame, useThree } from '@react-three/fiber'
import { useEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import { buildAirliner, type Airliner } from './airliner'
import { stage } from './Stage'

export function useAirliner(): Airliner {
  const plane = useMemo(() => buildAirliner(), [])
  useEffect(() => () => plane.dispose(), [plane])
  useFrame(({ clock }, dt) => {
    const t = clock.elapsedTime
    const s = t % 1.15
    plane.strobes.forEach((m) => { m.visible = s < 0.05 || (s > 0.14 && s < 0.19) })
    plane.beacon.visible = (t + 0.4) % 1.0 < 0.12
    if (!stage.still) plane.fans.forEach((f) => { f.rotation.x += dt * 21 })
  })
  return plane
}

export interface Shot { at: number; pos: [number, number, number]; look: [number, number, number]; fov: number; /** Which side the copy sits on: -1 left, 1 right, 0 none. */ copy?: number }

const side = { now: 0 }
/** Interpolate a list of camera positions by scroll progress. */
export function shotAt(shots: Shot[], p: number, pos: THREE.Vector3, look: THREE.Vector3) {
  let i = 0
  while (i < shots.length - 2 && p > shots[i + 1].at) i++
  const a = shots[i], b = shots[i + 1] ?? a, u = THREE.MathUtils.clamp((p - a.at) / Math.max(1e-4, b.at - a.at), 0, 1)
  const k = u * u * u * (u * (u * 6 - 15) + 10)
  pos.set(...a.pos).lerp(look.set(...b.pos), k)
  look.set(a.look[0] + (b.look[0] - a.look[0]) * k, a.look[1] + (b.look[1] - a.look[1]) * k, a.look[2] + (b.look[2] - a.look[2]) * k)
  side.now = (a.copy ?? 0) + ((b.copy ?? 0) - (a.copy ?? 0)) * k
  return a.fov + (b.fov - a.fov) * k
}

export function CruiseScene({ shots, story }: { shots: Shot[]; story?: boolean }) {
  const plane = useAirliner(), { camera, size } = useThree(), rig = useRef<THREE.Group>(null!)
  const v = useMemo(() => ({ pos: new THREE.Vector3(), look: new THREE.Vector3(), off: new THREE.Vector3(), s: new THREE.Spherical(), p: 0, first: true }), [])
  useEffect(() => { plane.gear.visible = false; plane.landing.forEach((l) => { l.visible = false }) }, [plane])
  useFrame(({ clock }, dt) => {
    const t = clock.elapsedTime, cam = camera as THREE.PerspectiveCamera, k = v.first ? 1 : 1 - Math.exp(-Math.min(dt, 0.1) * 4.5)
    v.first = false
    v.p += (stage.scroll - v.p) * k
    stage.yaw += (stage.yawTo - stage.yaw) * k; stage.pitch += (stage.pitchTo - stage.pitch) * k
    const fov = shotAt(shots, v.p, v.pos, v.look)
    if (story) { // keep the aircraft in the half of the frame the placard leaves free
      const wide = size.width > 760, w = Math.min(size.width * 0.5, 680)
      stage.left = wide ? Math.max(0, -side.now) * w : 0; stage.right = wide ? Math.max(0, side.now) * w : 0
      stage.bottom = wide ? 0 : Math.abs(side.now) * size.height * 0.5
    }
    v.s.setFromVector3(v.off.copy(v.pos).sub(v.look))
    v.s.theta += stage.yaw; v.s.phi = THREE.MathUtils.clamp(v.s.phi + stage.pitch, 0.5, 2.3)
    const portrait = size.width / size.height
    if (portrait < 1) v.s.radius *= THREE.MathUtils.lerp(2.15, 1, THREE.MathUtils.clamp((portrait - 0.46) / 0.54, 0, 1))
    cam.position.setFromSpherical(v.s).add(v.look)
    if (cam.fov !== fov) { cam.fov = fov; cam.updateProjectionMatrix() }
    cam.lookAt(v.look)
    if (!stage.still) { // slow air: millimetres of roll and heave, not a bobbing toy
      rig.current.position.y = Math.sin(t * 0.43) * 0.16 + Math.sin(t * 0.97) * 0.05
      rig.current.rotation.x = Math.sin(t * 0.31) * 0.012
      rig.current.rotation.z = 0.035 + Math.sin(t * 0.37) * 0.004
    }
  })
  return <group ref={rig}><primitive object={plane.group} /></group>
}
