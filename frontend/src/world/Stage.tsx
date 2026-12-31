// The one persistent WebGL stage. Views change the sky, camera and contents;
// the renderer, atmosphere and aircraft stay alive between them.
import { Canvas, useFrame, useThree } from '@react-three/fiber'
import { useEffect, useMemo, useRef, type ReactNode } from 'react'
import * as THREE from 'three'
import { SkyRenderer, buildNoise, type SkyState } from './sky'

/** Mutable per-frame inputs. Kept outside React so scroll and drag never re-render. */
export const stage = {
  scroll: 0,
  yaw: 0, pitch: 0, yawTo: 0, pitchTo: 0,
  /** Pixels taken by panels; scenes centre themselves in what is left. */
  left: 0, right: 0, bottom: 0,
  still: typeof matchMedia !== 'undefined' && matchMedia('(prefers-reduced-motion: reduce)').matches,
  coarse: typeof matchMedia !== 'undefined' && matchMedia('(pointer: coarse)').matches,
}

export const fairSky = (over: Partial<SkyState> = {}): SkyState => ({
  sun: new THREE.Vector3(-0.70, 0.27, 0.62), cover: 0.6, storm: 0, base: -330, top: -120, scale: 620, haze: 0, flash: 0, ...over,
})

export const skyTarget: { current: SkyState; drift: number; shadow: number; fog: number } = { current: fairSky(), drift: 0.012, shadow: 30, fog: 0 }

function Atmosphere() {
  const { gl, scene, camera, size } = useThree()
  const light = useRef<THREE.DirectionalLight>(null!), hemi = useRef<THREE.HemisphereLight>(null!)
  const sky = useMemo(() => new SkyRenderer(gl, buildNoise(64)), [gl])
  const live = useRef(fairSky({ ...skyTarget.current, sun: skyTarget.current.sun.clone() }))
  const baked = useRef({ key: '', at: -9 }), drift = useRef(0), flash = useRef({ next: 3, level: 0 }), slow = useRef({ n: 0, t: 0 })

  useEffect(() => {
    scene.add(sky.display); scene.fog = new THREE.FogExp2('#ffffff', 0)
    sky.resolution = stage.coarse ? 0.34 : 0.5; sky.steps = stage.coarse ? 34 : 52
    return () => { scene.remove(sky.display); scene.environment = null; sky.dispose() }
  }, [sky, scene])

  useFrame(({ clock }, dt) => {
    const t = clock.elapsedTime, a = live.current, b = skyTarget.current, step = Math.min(dt, 0.1)
    const k = 1 - Math.exp(-step * 2.4)
    // Jump the cloud layer when it moves from below to above the camera; blend everything else.
    if (Math.sign(a.base) !== Math.sign(b.base)) { a.base = b.base; a.top = b.top; a.scale = b.scale; sky.reset() }
    a.sun.lerp(b.sun, k).normalize()
    for (const f of ['cover', 'storm', 'base', 'top', 'scale', 'haze'] as const) a[f] += (b[f] - a[f]) * k
    if (a.storm > 0.55 && !stage.still) {
      if (t > flash.current.next) { flash.current.level = 1; flash.current.next = t + 2.5 + Math.random() * 6 }
    }
    flash.current.level *= Math.exp(-step * 7)
    a.flash = flash.current.level * a.storm
    if (!stage.still) drift.current += step * skyTarget.drift
    sky.apply(a, t, drift.current)

    const key = [a.sun.x, a.sun.y, a.cover, a.storm, a.haze].map((v) => v.toFixed(2)).join()
    if (key !== baked.current.key && t - baked.current.at > 0.35) {
      baked.current = { key, at: t }
      scene.environment = sky.bakeEnvironment(new THREE.Vector3(0, 0, 0))
    }
    scene.environmentIntensity = 0.95 + a.flash * 0.8
    const s = skyTarget.shadow
    light.current.position.copy(a.sun).multiplyScalar(s * 3)
    if (light.current.position.y < s * 0.35) light.current.position.y = s * 0.35
    light.current.color.copy(sky.sunColor).multiplyScalar(1 / Math.max(0.001, Math.max(sky.sunColor.r, sky.sunColor.g, sky.sunColor.b)))
    light.current.intensity = Math.max(sky.sunColor.r, sky.sunColor.g, sky.sunColor.b) * 1.15
    const sc = light.current.shadow.camera
    if (sc.right !== s) { sc.left = -s; sc.right = s; sc.top = s; sc.bottom = -s; sc.near = 1; sc.far = s * 7; sc.updateProjectionMatrix() }
    hemi.current.intensity = 0.12 + sky.night * 0.25
    const fog = scene.fog as THREE.FogExp2
    fog.color.copy(sky.horizon); fog.density += (skyTarget.fog * (1 + a.haze * 14) - fog.density) * k
    const cam = camera as THREE.PerspectiveCamera, ox = -(stage.left - stage.right) / 2, oy = stage.bottom / 2
    if (ox || oy) { const v = cam.view; if (!v?.enabled || v.offsetX !== ox || v.offsetY !== oy || v.fullWidth !== size.width || v.fullHeight !== size.height) cam.setViewOffset(size.width, size.height, ox, oy, size.width, size.height) }
    else if (cam.view?.enabled) cam.clearViewOffset()
    sky.render(cam, size.width, size.height)

    // Drop cloud resolution once if this device cannot hold a comfortable rate. Long gaps
    // are a covered or background window, not a slow GPU, so they do not count.
    const m = slow.current
    if (t > 3 && m.n >= 0 && dt < 0.25) { m.n++; m.t += dt; if (m.n === 90) { if (m.t / 90 > 1 / 34) { sky.resolution = 0.3; sky.steps = 30; gl.setPixelRatio(1) } m.n = -1 } }
  }, -1)

  return <>
    <directionalLight ref={light} castShadow shadow-mapSize={stage.coarse ? [1024, 1024] : [2048, 2048]} shadow-bias={-0.0004} shadow-normalBias={0.05} />
    <hemisphereLight ref={hemi} args={['#cfe0ea', '#5b6a73', 0.12]} />
  </>
}

export function Stage({ children, label }: { children: ReactNode; label: string }) {
  return (
    <Canvas
      className="stage" role="img" aria-label={label} shadows dpr={[1, 1.75]}
      camera={{ fov: 32, near: 0.5, far: 6000, position: [44, 4, 34] }}
      gl={{ antialias: true, powerPreference: 'high-performance', toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 0.86 }}
    >
      <Atmosphere />
      {children}
    </Canvas>
  )
}
