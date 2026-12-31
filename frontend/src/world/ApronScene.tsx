// The gate. Rain, fog, cloud, wind and daylight here come from the forecast's
// own weather inputs, so what you see is what the model was given.
import { useFrame, useThree } from '@react-three/fiber'
import { useEffect, useMemo, useRef } from 'react'
import * as THREE from 'three'
import { GEAR_Y } from './airliner'
import { useAirliner } from './CruiseScene'
import { pavement, standMarkings } from './ground'
import { skyTarget, stage } from './Stage'

export interface ApronWeather { hour: number; rain: number; snow: number; wind: number }

function Precipitation({ rain, snow, wind }: { rain: number; snow: number; wind: number }) {
  const N = stage.coarse ? 1800 : 5200
  const geo = useMemo(() => {
    const g = new THREE.InstancedBufferGeometry(), q = new THREE.PlaneGeometry(1, 1)
    g.index = q.index; g.setAttribute('position', q.attributes.position)
    g.setAttribute('seed', new THREE.InstancedBufferAttribute(new Float32Array(N * 3).map(() => Math.random()), 3))
    return g
  }, [N])
  const mat = useMemo(() => new THREE.ShaderMaterial({
    transparent: true, depthWrite: false,
    uniforms: { t: { value: 0 }, amt: { value: 0 }, snow: { value: 0 }, wind: { value: 0 }, col: { value: new THREE.Color() } },
    vertexShader: `attribute vec3 seed; uniform float t, amt, snow, wind; varying float a;
      void main(){
        float keep = step(fract(seed.x * 91.7 + seed.y * 13.1), amt);
        float sp = mix(19.0, 1.7, snow) * (0.8 + seed.z * 0.4);
        vec3 p = vec3((seed.x - 0.5) * 76.0, 0.0, (seed.z - 0.5) * 66.0);
        float f = fract(seed.y - t * sp / 26.0);
        p.y = f * 26.0 - 3.6;
        p.x += (1.0 - f) * wind * mix(0.55, 5.0, snow) + snow * sin(t * 0.9 + seed.y * 40.0) * 0.5;
        vec4 mv = viewMatrix * vec4(p, 1.0);
        vec2 s = mix(vec2(0.014, 0.85), vec2(0.075), snow);
        mv.xy += position.xy * s * keep + vec2(position.y * wind * -0.022 * (1.0 - snow), 0.0);
        a = keep * smoothstep(1.0, 9.0, -mv.z); gl_Position = projectionMatrix * mv; }`,
    fragmentShader: `uniform vec3 col; uniform float snow; varying float a; void main(){ gl_FragColor = vec4(col, a * mix(0.26, 0.8, snow));\n#include <colorspace_fragment>\n}`,
  }), [])
  useEffect(() => () => { geo.dispose(); mat.dispose() }, [geo, mat])
  useFrame(({ clock, scene }, dt) => {
    const u = mat.uniforms, k = 1 - Math.exp(-dt * 2)
    u.t.value = stage.still ? 1 : clock.elapsedTime
    u.amt.value += (Math.max(rain, snow) - u.amt.value) * k
    u.snow.value = snow > rain ? 1 : 0; u.wind.value += (wind - u.wind.value) * k
    u.col.value.copy((scene.fog as THREE.FogExp2)?.color ?? new THREE.Color('#fff')).multiplyScalar(1.5).addScalar(0.16)
  })
  return <mesh geometry={geo} material={mat} frustumCulled={false} renderOrder={5} />
}

function Mast({ x, z, lit }: { x: number; z: number; lit: boolean }) {
  return <group position={[x, GEAR_Y, z]}>
    <mesh position={[0, 11, 0]} castShadow><cylinderGeometry args={[0.13, 0.26, 22, 12]} /><meshStandardMaterial color="#8d979d" roughness={0.45} metalness={0.7} /></mesh>
    <group position={[0, 22, 0]} rotation={[0, Math.atan2(-x, -z), 0]}>
      <mesh><boxGeometry args={[3.4, 0.24, 0.34]} /><meshStandardMaterial color="#59646b" roughness={0.6} /></mesh>
      {[-1.2, -0.4, 0.4, 1.2].map((o) => <mesh key={o} position={[o, -0.18, 0.2]} rotation={[0.7, 0, 0]}><boxGeometry args={[0.56, 0.1, 0.4]} /><meshBasicMaterial color={lit ? '#fff2d2' : '#c9d2d6'} toneMapped={!lit} /></mesh>)}
    </group>
  </group>
}

/** Glazed terminal frontage with the jet bridge docked at door 1L. */
function Terminal({ lit }: { lit: boolean }) {
  const glass = useMemo(() => new THREE.MeshPhysicalMaterial({ color: '#142a38', roughness: 0.06, metalness: 0.75, envMapIntensity: 1.25 }), [])
  const frame = useMemo(() => new THREE.MeshStandardMaterial({ color: '#d5dadd', roughness: 0.5, metalness: 0.25 }), [])
  const mullions = useMemo(() => { const g = new THREE.BoxGeometry(0.14, 9.6, 0.22), m = new THREE.InstancedMesh(g, frame, 60), o = new THREE.Object3D(); for (let i = 0; i < 60; i++) { o.position.set(0, 0, -88.5 + i * 3); o.rotation.y = Math.PI / 2; o.updateMatrix(); m.setMatrixAt(i, o.matrix) } m.castShadow = true; return m }, [frame])
  useEffect(() => { glass.emissive.set(lit ? '#ffcf8a' : '#000000'); glass.emissiveIntensity = lit ? 0.34 : 0 }, [glass, lit])
  useEffect(() => () => { glass.dispose(); frame.dispose(); mullions.geometry.dispose() }, [glass, frame, mullions])
  const box = (p: [number, number, number], s: [number, number, number], m: THREE.Material, r: [number, number, number] = [0, 0, 0]) => <mesh position={p} rotation={r} material={m} castShadow receiveShadow><boxGeometry args={s} /></mesh>
  return <group>
    <group position={[62, GEAR_Y, 0]}>
      {box([9, 2.2, 0], [18, 4.4, 180], frame)}
      {box([8.4, 9.3, 0], [16.6, 9.6, 180], glass)}
      <primitive object={mullions} position={[0, 9.3, 0]} />
      {box([0, 9.3, 0], [0.2, 0.16, 180], frame)}
      {box([5.6, 14.6, 0], [24, 0.55, 186], frame)}
    </group>
    <group>
      {box([39, 0.75, -9.6], [46.4, 2.7, 2.7], frame, [0, -0.02, 0])}
      {box([39, 0.95, -8.2], [44, 1.25, 0.08], glass, [0, -0.02, 0])}
      {box([15.4, 0.75, -6.7], [3.5, 2.9, 6.2], frame, [0, 0.14, 0])}
      {box([13.1, 0.62, -3.5], [2.7, 2.65, 1.7], new THREE.MeshStandardMaterial({ color: '#23292d', roughness: 0.95 }))}
      {box([16.4, -2.0, -8.1], [0.5, 3.0, 0.5], frame)}{box([16.4, -3.2, -8.1], [1.1, 0.8, 3.0], new THREE.MeshStandardMaterial({ color: '#1c2023', roughness: 0.9 }))}
    </group>
  </group>
}

export function ApronScene({ weather }: { weather: ApronWeather }) {
  const plane = useAirliner(), { camera, size } = useThree()
  const floor = useMemo(() => pavement('concrete', 420, 15), []), marks = useMemo(() => standMarkings(), [])
  const night = weather.hour < 6.6 || weather.hour > 18.4, lamp = useRef<THREE.SpotLight>(null!), v = useRef({ az: 0.74, el: 0.075, first: true })
  useEffect(() => { plane.gear.visible = true; plane.group.rotation.set(0, 0, 0); return () => { floor.dispose(); marks.map?.dispose(); marks.dispose() } }, [plane, floor, marks])
  useEffect(() => { lamp.current.target.position.set(0, -3, 0); lamp.current.target.updateMatrixWorld() }, [])
  useFrame((_, dt) => {
    const cam = camera as THREE.PerspectiveCamera, k = v.current.first ? 1 : 1 - Math.exp(-dt * 4); v.current.first = false
    floor.wet.value += ((weather.rain > 0 ? 0.55 + weather.rain * 0.45 : weather.snow * 0.3) - floor.wet.value) * (1 - Math.exp(-dt * 1.4))
    marks.color.setScalar(1 - floor.wet.value * 0.3)
    stage.yaw += (stage.yawTo - stage.yaw) * k; stage.pitch += (stage.pitchTo - stage.pitch) * k
    const free = Math.max(300, size.width - stage.left - stage.right), az = THREE.MathUtils.clamp(v.current.az - stage.yaw * 0.8, -1.3, 0.95), el = THREE.MathUtils.clamp(v.current.el + stage.pitch * 0.5, 0.03, 0.7)
    const d = THREE.MathUtils.clamp((42 * size.height) / (free * 1.05), 44, 88)
    cam.position.set(Math.cos(el) * Math.sin(az) * d + 1, GEAR_Y + 1.5 + Math.sin(el) * d, Math.cos(el) * Math.cos(az) * d)
    if (cam.fov !== 36) { cam.fov = 36; cam.updateProjectionMatrix() }
    cam.lookAt(1.5, 0.4, 0)
    skyTarget.shadow = 32
  })
  return <group>
    <primitive object={plane.group} />
    <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, GEAR_Y, 0]} receiveShadow material={floor.mat}><planeGeometry args={[420, 420]} /></mesh>
    <mesh rotation={[-Math.PI / 2, 0, 0]} position={[0, GEAR_Y + 0.012, 0]} receiveShadow material={marks}><planeGeometry args={[64, 64]} /></mesh>
    {[[4.3, 7.4], [4.3, -7.4], [-5.2, 16.6], [-5.2, -16.6], [-20.8, 0], [18.6, 1.4]].map(([x, z]) => <group key={`${x}${z}`} position={[x, GEAR_Y, z]}>
      <mesh position={[0, 0.36, 0]} castShadow><coneGeometry args={[0.17, 0.7, 20]} /><meshStandardMaterial color="#e8541e" roughness={0.6} /></mesh>
      <mesh position={[0, 0.42, 0]}><cylinderGeometry args={[0.075, 0.115, 0.17, 20]} /><meshStandardMaterial color="#f4f6f7" roughness={0.5} /></mesh>
      <mesh position={[0, 0.02, 0]}><boxGeometry args={[0.44, 0.05, 0.44]} /><meshStandardMaterial color="#1b1f22" roughness={0.9} /></mesh>
    </group>)}
    <Terminal lit={night} />
    <Mast x={-30} z={-33} lit={night} /><Mast x={27} z={-34} lit={night} />
    <spotLight ref={lamp} position={[-27, 20, 26]} angle={0.75} penumbra={0.7} decay={1.2} distance={130} color="#ffe3b4" intensity={night ? 260 : 0} />
    <pointLight position={[27, 17, -30]} color="#ffe3b4" intensity={night ? 700 : 0} distance={110} decay={1.7} />
    <Precipitation {...weather} />
  </group>
}
