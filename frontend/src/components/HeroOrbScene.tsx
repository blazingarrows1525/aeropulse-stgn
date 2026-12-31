import React, { useEffect, useMemo, useRef, useState } from 'react'
import { Canvas, useFrame, useLoader } from '@react-three/fiber'
import { Html, OrbitControls, Stars } from '@react-three/drei'
import * as THREE from 'three'
import type { AirportNode, RouteEdge } from '../lib/api'
import { triggerTactile } from '../lib/feedback'

const R = 2.08

// Exact Three.js SphereGeometry equirectangular UV alignment so markers sit pixel-exact on NASA Blue Marble!
function latLonToEarthVec(lat: number, lon: number, r = R): THREE.Vector3 {
  const phi = ((lon + 180) * Math.PI) / 180
  const theta = ((90 - lat) * Math.PI) / 180
  return new THREE.Vector3(
    -r * Math.cos(phi) * Math.sin(theta),
    r * Math.cos(theta),
    r * Math.sin(phi) * Math.sin(theta)
  )
}

const EARTH_VERT = `
  varying vec2 vUv;
  varying vec3 vNormalW;
  varying vec3 vPosW;
  void main() {
    vUv = uv;
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vPosW = wp.xyz;
    vNormalW = normalize(mat3(modelMatrix) * normal);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`

const EARTH_FRAG = `
  uniform sampler2D uDay;
  uniform sampler2D uNight;
  uniform sampler2D uWater;
  uniform vec3 uSunDir;
  varying vec2 vUv;
  varying vec3 vNormalW;
  varying vec3 vPosW;

  void main() {
    vec3 N = normalize(vNormalW);
    vec3 L = normalize(uSunDir);
    vec3 V = normalize(cameraPosition - vPosW);

    float ndl = dot(N, L);
    float dayMix = smoothstep(-0.22, 0.28, ndl);

    vec3 dayCol = texture2D(uDay, vUv).rgb;
    // Grade NASA Blue Marble toward institutional smoked-titanium cinema palette
    float luma = dot(dayCol, vec3(0.299, 0.587, 0.114));
    dayCol = mix(vec3(luma), dayCol, 0.65) * vec3(0.78, 0.84, 0.92);

    // Night city lights in tungsten champagne gold!
    vec3 nightCol = texture2D(uNight, vUv).rgb;
    nightCol = pow(nightCol, vec3(0.95)) * vec3(2.4, 1.85, 0.95);

    // Ocean specular glint from real water mask
    float water = texture2D(uWater, vUv).r;
    vec3 H = normalize(L + V);
    float spec = pow(max(dot(N, H), 0.0), 42.0) * water * max(ndl, 0.0) * 0.42;

    // Subtle twilight amber rim along terminator line
    float terminator = exp(-pow(ndl * 5.2, 2.0)) * 0.22;
    vec3 twilight = vec3(0.90, 0.55, 0.24) * terminator;

    // Soft atmospheric fresnel rim inside surface
    float fres = pow(1.0 - max(dot(N, V), 0.0), 3.4);
    vec3 rimCol = vec3(0.42, 0.52, 0.64) * fres * 0.42;

    vec3 color = mix(nightCol * 1.15 + vec3(0.015, 0.018, 0.024), dayCol * (0.28 + 0.92 * max(ndl, 0.0)), dayMix);
    color += vec3(spec) + twilight + rimCol;
    gl_FragColor = vec4(color, 1.0);
  }
`

const ATMOS_VERT = `
  varying vec3 vNormal;
  varying vec3 vView;
  void main() {
    vec4 wp = modelMatrix * vec4(position, 1.0);
    vNormal = normalize(mat3(modelMatrix) * normal);
    vView = normalize(cameraPosition - wp.xyz);
    gl_Position = projectionMatrix * viewMatrix * wp;
  }
`

const ATMOS_FRAG = `
  varying vec3 vNormal;
  varying vec3 vView;
  void main() {
    float d = max(dot(-vNormal, vView), 0.0);
    float rim = pow(d, 4.2) * 0.9;
    vec3 col = mix(vec3(0.28, 0.44, 0.66), vec3(0.89, 0.74, 0.42), pow(d, 6.0) * 0.28);
    gl_FragColor = vec4(col, rim * 0.58);
  }
`

const ARC_VERT = `
  varying vec2 vUv;
  void main() {
    vUv = uv;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
  }
`

const ARC_FRAG = `
  uniform float uTime;
  uniform float uSpeed;
  uniform float uPhase;
  uniform vec3 uColor;
  varying vec2 vUv;
  void main() {
    float p = fract(uTime * uSpeed + uPhase);
    float dist = abs(vUv.x - p);
    dist = min(dist, 1.0 - dist);
    float pulse = exp(-dist * 18.0);
    float fadeEnds = smoothstep(0.0, 0.06, vUv.x) * (1.0 - smoothstep(0.94, 1.0, vUv.x));
    float alpha = (0.16 + 0.84 * pulse) * fadeEnds;
    vec3 col = mix(uColor, vec3(1.0, 0.96, 0.86), pulse * 0.65);
    gl_FragColor = vec4(col, alpha);
  }
`

interface Ripple { id: number; pos: THREE.Vector3; quat: THREE.Quaternion; t0: number }

function SatelliteEarthScene({
  airports, routes, overlayRef, onSelectHub,
}: {
  airports: AirportNode[]
  routes: RouteEdge[]
  overlayRef: React.RefObject<HTMLDivElement | null>
  onSelectHub?: (hub: AirportNode) => void
}) {
  const earthGrpRef = useRef<THREE.Group>(null)
  const cloudRef = useRef<THREE.Mesh>(null)
  const rippleRefs = useRef<(THREE.Mesh | null)[]>([])
  const [selected, setSelected] = useState<AirportNode | null>(null)
  const [hovered, setHovered] = useState<string | null>(null)
  const [ripples, setRipples] = useState<Ripple[]>([])
  const clockRef = useRef(0)

  const [dayTex, nightTex, waterTex, cloudTex] = useLoader(THREE.TextureLoader, [
    '/textures/earth-blue-marble.jpg',
    '/textures/earth-night.jpg',
    '/textures/earth-water.png',
    '/textures/earth-clouds.png',
  ])

  useEffect(() => {
    dayTex.colorSpace = THREE.SRGBColorSpace
    nightTex.colorSpace = THREE.SRGBColorSpace
    dayTex.anisotropy = 4
    nightTex.anisotropy = 4
  }, [dayTex, nightTex])

  const earthMat = useMemo(() => new THREE.ShaderMaterial({
    vertexShader: EARTH_VERT,
    fragmentShader: EARTH_FRAG,
    uniforms: {
      uDay: { value: dayTex },
      uNight: { value: nightTex },
      uWater: { value: waterTex },
      // Dramatic terminator grazing North America so golden US cities & Atlantic daylight both shine!
      uSunDir: { value: new THREE.Vector3(-3.8, 2.4, 3.0).normalize() },
    },
  }), [dayTex, nightTex, waterTex])

  const atmosMat = useMemo(() => new THREE.ShaderMaterial({
    vertexShader: ATMOS_VERT,
    fragmentShader: ATMOS_FRAG,
    side: THREE.BackSide,
    blending: THREE.AdditiveBlending,
    transparent: true,
    depthWrite: false,
  }), [])

  const byIata = useMemo(() => {
    const m = new Map<string, AirportNode>()
    airports.forEach((a) => m.set(a.iata, a))
    return m
  }, [airports])

  const arcItems = useMemo(() => {
    return routes.slice(0, 56).map((rt, i) => {
      const a = byIata.get(rt.origin)
      const b = byIata.get(rt.dest)
      if (!a || !b) return null
      const p1 = latLonToEarthVec(a.lat, a.lon, R + 0.008)
      const p2 = latLonToEarthVec(b.lat, b.lon, R + 0.008)
      const dist = p1.distanceTo(p2)
      const mid = p1.clone().add(p2).multiplyScalar(0.5).normalize().multiplyScalar(R + 0.08 + dist * 0.28)
      const curve = new THREE.QuadraticBezierCurve3(p1, mid, p2)
      const geo = new THREE.TubeGeometry(curve, 32, i < 18 ? 0.0052 : 0.0032, 6, false)
      const hex = rt.del15_rate >= 0.22 ? '#ff5722' : rt.del15_rate >= 0.17 ? '#e5be67' : '#9cb3c9'
      const mat = new THREE.ShaderMaterial({
        vertexShader: ARC_VERT,
        fragmentShader: ARC_FRAG,
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        uniforms: {
          uTime: { value: 0 },
          uSpeed: { value: 0.14 + (i % 7) * 0.03 },
          uPhase: { value: (i * 0.193) % 1 },
          uColor: { value: new THREE.Color(hex) },
        },
      })
      return { geo, mat }
    }).filter(Boolean) as { geo: THREE.TubeGeometry; mat: THREE.ShaderMaterial }[]
  }, [routes, byIata])

  useEffect(() => () => {
    earthMat.dispose()
    atmosMat.dispose()
    arcItems.forEach((it) => { it.geo.dispose(); it.mat.dispose() })
  }, [earthMat, atmosMat, arcItems])

  const spawnRipple = (localVec: THREE.Vector3) => {
    const nrm = localVec.clone().normalize()
    const quat = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), nrm)
    const id = Date.now() + Math.random()
    setRipples((prev) => [...prev.slice(-4), { id, pos: nrm.multiplyScalar(R + 0.015), quat, t0: clockRef.current }])
    window.setTimeout(() => setRipples((prev) => prev.filter((r) => r.id !== id)), 1400)
  }

  useFrame((state, delta) => {
    const t = state.clock.elapsedTime
    clockRef.current = t
    if (earthGrpRef.current && !selected) {
      earthGrpRef.current.rotation.y += delta * 0.022
    }
    if (cloudRef.current) cloudRef.current.rotation.y += delta * 0.008
    arcItems.forEach((it) => { it.mat.uniforms.uTime.value = t })
    ripples.forEach((rp, i) => {
      const m = rippleRefs.current[i]
      if (!m) return
      const p = Math.min(1, (t - rp.t0) / 1.35)
      const s = 0.5 + p * 6.0
      m.scale.set(s, s, 1)
      ;(m.material as THREE.MeshBasicMaterial).opacity = (1 - p) * 0.9
    })
  })

  return (
    // Oriented so North America & glowing golden US corridor face viewer dead-center
    <group position={[1.08, -0.05, 0]} rotation={[0.42, -0.06, -0.08]}>
      <group ref={earthGrpRef}>
        <mesh
          material={earthMat}
          onClick={(e) => {
            e.stopPropagation()
            if (earthGrpRef.current) {
              spawnRipple(earthGrpRef.current.worldToLocal(e.point.clone()))
              triggerTactile('tap')
            }
          }}
        >
          <sphereGeometry args={[R, 96, 96]} />
        </mesh>

        {/* Real wispy satellite clouds */}
        <mesh ref={cloudRef}>
          <sphereGeometry args={[R + 0.022, 64, 64]} />
          <meshBasicMaterial map={cloudTex} transparent opacity={0.18} depthWrite={false} blending={THREE.AdditiveBlending} />
        </mesh>

        {/* Precision orbital telemetry rings */}
        <mesh rotation={[Math.PI / 2.08, 0.14, 0]}>
          <torusGeometry args={[R * 1.24, 0.0028, 8, 160]} />
          <meshBasicMaterial color="#e5be67" transparent opacity={0.28} />
        </mesh>
        <mesh rotation={[Math.PI / 1.9, -0.25, 0]}>
          <torusGeometry args={[R * 1.34, 0.002, 8, 160]} />
          <meshBasicMaterial color="#9cb3c9" transparent opacity={0.16} />
        </mesh>

        {/* GLSL Animated Laser Route Arcs */}
        {arcItems.map((it, i) => (
          <mesh key={i} geometry={it.geo} material={it.mat} />
        ))}

        {/* Razor-thin optical hub spires + precision reticle rings */}
        {airports.slice(0, 80).map((a) => {
          const p = latLonToEarthVec(a.lat, a.lon, R + 0.005)
          const nrm = p.clone().normalize()
          const h = Math.min(0.28, 0.028 + Math.sqrt(a.total_flights / 4_000_000) * 0.24)
          const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 1, 0), nrm)
          const rq = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), nrm)
          const isHot = hovered === a.iata || selected?.iata === a.iata
          const col = isHot ? '#ffffff' : a.pagerank > 0.028 ? '#ff5722' : a.pagerank > 0.015 ? '#e5be67' : '#9cb3c9'
          return (
            <group key={a.iata}>
              <mesh
                position={p.clone().add(nrm.clone().multiplyScalar(h / 2))}
                quaternion={q}
                onPointerOver={(e) => { e.stopPropagation(); setHovered(a.iata); document.body.style.cursor = 'pointer' }}
                onPointerOut={() => { setHovered(null); document.body.style.cursor = 'auto' }}
                onClick={(e) => {
                  e.stopPropagation()
                  setSelected(a)
                  spawnRipple(p)
                  triggerTactile('confirm')
                  onSelectHub?.(a)
                }}
              >
                <cylinderGeometry args={[0.0035, isHot ? 0.014 : 0.0085, h, 8]} />
                <meshBasicMaterial color={col} transparent opacity={isHot ? 1 : 0.88} />
              </mesh>
              <mesh position={p.clone().add(nrm.clone().multiplyScalar(h))} >
                <sphereGeometry args={[isHot ? 0.024 : 0.012, 10, 10]} />
                <meshBasicMaterial color={col} />
              </mesh>
              <mesh position={p.clone().add(nrm.clone().multiplyScalar(0.004))} quaternion={rq}>
                <ringGeometry args={[0.015, isHot ? 0.042 : 0.024, 24]} />
                <meshBasicMaterial color={col} transparent opacity={isHot ? 0.95 : 0.42} side={THREE.DoubleSide} />
              </mesh>
              {selected?.iata === a.iata && (
                <Html portal={overlayRef} position={p.clone().add(nrm.clone().multiplyScalar(h + 0.16))} center>
                  <div className="pointer-events-auto ti-panel reticle-box px-3 py-2 text-[11px] font-mono-num min-w-[170px]">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-display font-bold text-sm text-[#e5be67]">{a.iata}</span>
                      <button onClick={() => setSelected(null)} className="text-[#787e87] hover:text-white">×</button>
                    </div>
                    <div className="text-[#b8bcc2]">{a.city}</div>
                    <div className="text-[#f2f1ec] mt-1">{(a.total_flights / 1e6).toFixed(2)}M flights · PR {a.pagerank.toFixed(3)}</div>
                  </div>
                </Html>
              )}
            </group>
          )
        })}

        {/* Touch-spawned expanding 3D surface shockwave rings */}
        {ripples.map((rp, i) => (
          <mesh key={rp.id} ref={(el) => { rippleRefs.current[i] = el }} position={rp.pos} quaternion={rp.quat}>
            <ringGeometry args={[0.03, 0.052, 48]} />
            <meshBasicMaterial color="#e5be67" transparent opacity={0.9} side={THREE.DoubleSide} blending={THREE.AdditiveBlending} />
          </mesh>
        ))}
      </group>

      {/* Atmospheric Fresnel Rayleigh Rim Halo */}
      <mesh material={atmosMat} scale={1.12}>
        <sphereGeometry args={[R, 64, 64]} />
      </mesh>
    </group>
  )
}

export const HeroOrbScene: React.FC<{
  airports: AirportNode[]
  routes: RouteEdge[]
  onSelectHub?: (hub: AirportNode) => void
  className?: string
}> = ({ airports, routes, onSelectHub, className = '' }) => {
  const overlayRef = useRef<HTMLDivElement>(null)
  return (
    <div className={`relative w-full h-full stage-3d ${className}`}>
      <Canvas
        camera={{ position: [0.25, 0.85, 6.25], fov: 38 }}
        dpr={[1, 2]}
        gl={{ antialias: true, powerPreference: 'high-performance', toneMapping: THREE.ACESFilmicToneMapping, toneMappingExposure: 1.12 }}
      >
        <color attach="background" args={['#07080a']} />
        <Stars radius={60} depth={40} count={2600} factor={2.1} saturation={0.05} fade speed={0.25} />
        <React.Suspense fallback={null}>
          <SatelliteEarthScene airports={airports} routes={routes} overlayRef={overlayRef} onSelectHub={onSelectHub} />
        </React.Suspense>
        <OrbitControls enableZoom minDistance={3.6} maxDistance={9.5} enablePan={false} enableDamping dampingFactor={0.06} />
      </Canvas>
      <div ref={overlayRef} className="pointer-events-none absolute inset-0 overflow-hidden" />
    </div>
  )
}
