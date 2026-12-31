// Atmosphere and volumetric cloud renderer shared by every scene.
// The sky is ray-marched at reduced resolution into its own target, then drawn
// behind the scene, and also baked to an environment map so the aircraft is lit
// and reflected by the same sky the viewer sees.
import * as THREE from 'three'

export interface SkyState {
  sun: THREE.Vector3
  cover: number // 0 clear, 1 overcast
  storm: number // 0 fair, 1 thunderstorm
  base: number // cloud layer bottom, metres relative to the scene origin
  top: number
  scale: number // metres per noise tile
  haze: number // 0 clear, 1 dense fog
  flash: number
}

const hash = (n: number) => { const s = Math.sin(n * 127.1) * 43758.5453; return s - Math.floor(s) }

/** Tileable 3D noise: R = billowy base shape, G = fine erosion detail. */
export function buildNoise(size = 64): THREE.Data3DTexture {
  const worley = (cells: number, seed: number) => {
    const pts = new Float32Array(cells ** 3 * 3)
    for (let i = 0; i < cells ** 3; i++) for (let k = 0; k < 3; k++) pts[i * 3 + k] = hash(i * 3 + k + seed)
    const out = new Float32Array(size ** 3)
    for (let z = 0; z < size; z++) for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
      const px = (x / size) * cells, py = (y / size) * cells, pz = (z / size) * cells
      const cx = Math.floor(px), cy = Math.floor(py), cz = Math.floor(pz)
      let m = 9
      for (let k = -1; k <= 1; k++) for (let j = -1; j <= 1; j++) for (let i = -1; i <= 1; i++) {
        const id = ((((cz + k + cells) % cells) * cells + ((cy + j + cells) % cells)) * cells + ((cx + i + cells) % cells)) * 3
        const dx = cx + i + pts[id] - px, dy = cy + j + pts[id + 1] - py, dz = cz + k + pts[id + 2] - pz
        const d = dx * dx + dy * dy + dz * dz
        if (d < m) m = d
      }
      out[(z * size + y) * size + x] = 1 - Math.min(1, Math.sqrt(m))
    }
    return out
  }
  const value = (cells: number, seed: number) => {
    const g = new Float32Array(cells ** 3).map((_, i) => hash(i + seed))
    const s = (t: number) => t * t * (3 - 2 * t)
    const at = (x: number, y: number, z: number) => g[((z % cells) * cells + (y % cells)) * cells + (x % cells)]
    return (x: number, y: number, z: number) => {
      const px = (x / size) * cells, py = (y / size) * cells, pz = (z / size) * cells
      const ix = Math.floor(px), iy = Math.floor(py), iz = Math.floor(pz)
      const fx = s(px - ix), fy = s(py - iy), fz = s(pz - iz)
      const l = (a: number, b: number, t: number) => a + (b - a) * t
      return l(
        l(l(at(ix, iy, iz), at(ix + 1, iy, iz), fx), l(at(ix, iy + 1, iz), at(ix + 1, iy + 1, iz), fx), fy),
        l(l(at(ix, iy, iz + 1), at(ix + 1, iy, iz + 1), fx), l(at(ix, iy + 1, iz + 1), at(ix + 1, iy + 1, iz + 1), fx), fy), fz)
    }
  }
  const w1 = worley(4, 11), w2 = worley(8, 37), w3 = worley(15, 71)
  const v1 = value(4, 5), v2 = value(8, 17), v3 = value(16, 29)
  const data = new Uint8Array(size ** 3 * 4)
  let i = 0
  for (let z = 0; z < size; z++) for (let y = 0; y < size; y++) for (let x = 0; x < size; x++, i++) {
    const billow = w1[i] * 0.6 + w2[i] * 0.28 + w3[i] * 0.12
    const soft = v1(x, y, z) * 0.55 + v2(x, y, z) * 0.3 + v3(x, y, z) * 0.15
    data[i * 4] = 255 * Math.min(1, Math.max(0, billow * 0.72 + soft * 0.42 - 0.08))
    data[i * 4 + 1] = 255 * (w2[i] * 0.45 + w3[i] * 0.55)
    data[i * 4 + 2] = 255 * soft
    data[i * 4 + 3] = 255
  }
  const t = new THREE.Data3DTexture(data, size, size, size)
  t.wrapS = t.wrapT = t.wrapR = THREE.RepeatWrapping
  t.minFilter = t.magFilter = THREE.LinearFilter
  t.unpackAlignment = 1
  t.needsUpdate = true
  return t
}

const COMMON = /* glsl */ `
precision highp float;
precision highp sampler3D;
uniform sampler3D uNoise;
uniform float uTime, uCover, uStorm, uBase, uTop, uScale, uHaze, uFlash, uDrift;
uniform vec3 uSun, uZenith, uHorizon, uSunCol, uGround;
uniform int uSteps;

vec3 atmosphere(vec3 rd) {
  float mu = max(dot(rd, uSun), 0.0);
  float h = max(rd.y, 0.0);
  vec3 c = mix(uHorizon, uZenith, 1.0 - exp(-h * 8.5));
  c = mix(c, uGround, smoothstep(0.0, -0.22, rd.y) * 0.75);
  float clear = 1.0 - max(uStorm, uHaze) * 0.92;
  float low = 1.0 - smoothstep(0.0, 0.5, uSun.y);
  c += uSunCol * (pow(mu, 5.0) * 0.10 * (0.6 + low) + pow(mu, 60.0) * 0.28 + pow(mu, 900.0) * 2.2) * clear;
  c += uSunCol * smoothstep(0.99990, 0.99996, mu) * 22.0 * clear;
  return mix(c, uHorizon, uHaze * 0.9);
}

float density(vec3 p, bool fine) {
  float h = (p.y - uBase) / (uTop - uBase);
  if (h <= 0.0 || h >= 1.0) return 0.0;
  vec3 q = p / uScale + vec3(uDrift, 0.0, uDrift * 0.18);
  float macro = texture(uNoise, vec3(q.x * 0.137, 0.31, q.z * 0.137)).b;
  float n = texture(uNoise, q).r;
  float anvil = mix(smoothstep(1.0, 0.25, h), 1.0 - pow(h, 6.0), uStorm);
  float prof = smoothstep(0.0, 0.10, h) * anvil;
  float cov = clamp(uCover + (macro - 0.5) * 1.15, 0.0, 1.0);
  float d = clamp((n * prof - (1.0 - cov)) / max(cov, 0.05), 0.0, 1.0);
  if (fine && d > 0.0) {
    float e = texture(uNoise, q * 5.3 + vec3(0.0, uTime * 0.003, 0.0)).g;
    d = clamp(d - (1.0 - e) * 0.24 * (1.0 - d * 0.7), 0.0, 1.0);
  }
  return d;
}

float hg(float c, float g) { float k = 1.0 + g * g - 2.0 * g * c; return (1.0 - g * g) / (12.566 * k * sqrt(k)); }

vec3 sky(vec3 ro, vec3 rd, float jitter) {
  vec3 bg = atmosphere(rd);
  if (uCover < 0.01) return bg;
  float a = (uBase - ro.y) / rd.y, b = (uTop - ro.y) / rd.y;
  float t0 = max(min(a, b), 0.0), t1 = max(a, b);
  bool inside = ro.y > uBase && ro.y < uTop;
  if (abs(rd.y) < 1e-4) { if (!inside) return bg; t0 = 0.0; t1 = 1e5; }
  float far = uScale * 26.0;
  if (t1 <= 0.0 || t0 > far) return bg;
  t1 = min(t1, far);

  float sigma = 34.0 / uScale;
  float thick = uTop - uBase;
  float mu = dot(rd, uSun);
  float phase = mix(hg(mu, 0.62), hg(mu, -0.18), 0.42) * 6.2 + 0.32;
  vec3 ambTop = mix(uZenith, uHorizon, 0.42) * 0.95, ambLow = mix(uZenith, uGround, 0.55) * 0.62;
  float T = 1.0, t = t0, tMean = 0.0, wSum = 0.0;
  vec3 L = vec3(0.0);
  float n = float(uSteps);
  float dt = max((t1 - t0) / n, thick / n);
  t += dt * jitter;
  for (int i = 0; i < 96; i++) {
    if (i >= uSteps || t > t1 || T < 0.015) break;
    vec3 p = ro + rd * t;
    float d = density(p, true);
    if (d > 0.002) {
      float tau = 0.0, s = thick * 0.07;
      for (int j = 0; j < 5; j++) { tau += density(p + uSun * s, j < 2) * s * 0.9; s *= 1.75; }
      tau *= sigma;
      float h = clamp((p.y - uBase) / thick, 0.0, 1.0);
      float direct = exp(-tau) + 0.30 * exp(-tau * 0.25) + 0.07 * exp(-tau * 0.06);
      float powder = 1.0 - 0.55 * exp(-d * 6.0);
      vec3 li = uSunCol * direct * phase * powder * mix(1.0, 0.22, uStorm) * 0.66;
      li += mix(ambLow, ambTop, h) * mix(0.85, 0.40, uStorm);
      li += vec3(0.75, 0.85, 1.0) * uFlash * exp(-length(p.xz - ro.xz - vec2(uScale * 1.5, -uScale * 2.0)) / (uScale * 2.2)) * 5.0;
      float ab = 1.0 - exp(-d * sigma * dt);
      L += T * ab * li;
      wSum += T * ab; tMean += T * ab * t;
      T *= 1.0 - ab;
    }
    t += dt;
  }
  float dist = wSum > 0.0 ? tMean / wSum : t0;
  float air = 1.0 - exp(-dist / (uScale * 11.0) * (1.0 + uHaze * 9.0));
  vec3 col = L + bg * T;
  return mix(col, mix(bg, uHorizon, 0.6), air * (1.0 - T));
}`

const VERT = /* glsl */ `out vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 1.0, 1.0); }`

const VIEW_FRAG = COMMON + /* glsl */ `
in vec2 vUv; out vec4 frag;
uniform mat4 uInvProj, uCamWorld; uniform sampler2D uPrev; uniform float uBlend, uFrame; uniform vec2 uRes;
void main() {
  vec4 v = uInvProj * vec4(vUv * 2.0 - 1.0, 1.0, 1.0);
  vec3 rd = normalize((uCamWorld * vec4(normalize(v.xyz / v.w), 0.0)).xyz);
  vec2 px = gl_FragCoord.xy + 5.588238 * mod(uFrame, 64.0);
  float j = fract(52.9829189 * fract(dot(px, vec2(0.06711056, 0.00583715))));
  vec3 c = sky(uCamWorld[3].xyz, rd, j);
  c = min(c, vec3(30.0));
  frag = vec4(mix(texture(uPrev, vUv).rgb, c, uBlend), 1.0);
}`

const ENV_FRAG = COMMON + /* glsl */ `
in vec2 vUv; out vec4 frag; uniform vec3 uEye;
void main() {
  float phi = (vUv.x - 0.5) * 6.2831853, th = (vUv.y - 0.5) * 3.1415927;
  vec3 rd = vec3(cos(th) * cos(phi), sin(th), cos(th) * sin(phi));
  frag = vec4(min(sky(uEye, rd, 0.5), vec3(14.0)), 1.0);
}`

/** Sky palette from sun height. Linear RGB. */
export function palette(s: SkyState) {
  const e = s.sun.y
  const day = THREE.MathUtils.smoothstep(e, 0.02, 0.45), night = 1 - THREE.MathUtils.smoothstep(e, -0.18, 0.04)
  const mix = (a: number[], b: number[], t: number) => a.map((v, i) => v + (b[i] - v) * t)
  let zen = mix([0.035, 0.115, 0.34], [0.026, 0.135, 0.40], day)
  let hor = mix([0.98, 0.60, 0.34], [0.52, 0.72, 0.88], day)
  let sun = mix([4.4, 2.5, 1.25], [4.0, 3.6, 3.1], day)
  let gnd = mix([0.10, 0.16, 0.25], [0.07, 0.19, 0.31], day)
  zen = mix(zen, [0.004, 0.008, 0.02], night); hor = mix(hor, [0.018, 0.028, 0.05], night)
  sun = mix(sun, [0.10, 0.13, 0.19], night); gnd = mix(gnd, [0.008, 0.011, 0.018], night)
  const lum = (hor[0] + hor[1] + hor[2]) / 3, grey = [lum * 0.40, lum * 0.45, lum * 0.50], k = s.storm * 0.9
  zen = mix(zen, grey.map((v) => v * 0.55), k); hor = mix(hor, grey, k); gnd = mix(gnd, grey.map((v) => v * 0.6), k)
  const fogCol = [lum * 0.9, lum * 0.95, lum]
  hor = mix(hor, fogCol, s.haze * 0.8); zen = mix(zen, fogCol, s.haze * 0.75)
  return { zen, hor, sun: sun.map((v) => v * (1 - 0.86 * Math.max(s.storm, s.haze * 0.8))), gnd, night }
}

export class SkyRenderer {
  readonly display: THREE.Mesh
  readonly horizon = new THREE.Color()
  readonly sunColor = new THREE.Color()
  night = 0
  private quad = new THREE.Mesh(new THREE.PlaneGeometry(2, 2))
  private scene = new THREE.Scene()
  private cam = new THREE.OrthographicCamera()
  private rts: THREE.WebGLRenderTarget[]
  private envRT = new THREE.WebGLRenderTarget(256, 128, { type: THREE.HalfFloatType, colorSpace: THREE.LinearSRGBColorSpace })
  private view: THREE.ShaderMaterial
  private env: THREE.ShaderMaterial
  private pmrem: THREE.PMREMGenerator
  private envMap: THREE.WebGLRenderTarget | null = null
  private last = new THREE.Matrix4()
  private frame = 0
  private flip = 0
  resolution = 0.5

  constructor(private gl: THREE.WebGLRenderer, noise: THREE.Data3DTexture) {
    const shared = {
      uNoise: { value: noise }, uTime: { value: 0 }, uDrift: { value: 0 }, uCover: { value: 0 }, uStorm: { value: 0 }, uBase: { value: 0 },
      uTop: { value: 1 }, uScale: { value: 1 }, uHaze: { value: 0 }, uFlash: { value: 0 }, uSun: { value: new THREE.Vector3(0, 1, 0) },
      uZenith: { value: new THREE.Color() }, uHorizon: { value: this.horizon }, uSunCol: { value: this.sunColor }, uGround: { value: new THREE.Color() },
    }
    const opts = { vertexShader: VERT, glslVersion: THREE.GLSL3, depthTest: false, depthWrite: false, toneMapped: false }
    this.view = new THREE.ShaderMaterial({
      ...opts, fragmentShader: VIEW_FRAG,
      uniforms: { ...shared, uSteps: { value: 56 }, uInvProj: { value: new THREE.Matrix4() }, uCamWorld: { value: new THREE.Matrix4() }, uPrev: { value: null }, uBlend: { value: 1 }, uFrame: { value: 0 }, uRes: { value: new THREE.Vector2() } },
    })
    this.env = new THREE.ShaderMaterial({ ...opts, fragmentShader: ENV_FRAG, uniforms: { ...shared, uSteps: { value: 28 }, uEye: { value: new THREE.Vector3() } } })
    this.quad.frustumCulled = false
    this.scene.add(this.quad)
    this.rts = [0, 1].map(() => new THREE.WebGLRenderTarget(4, 4, { type: THREE.HalfFloatType, depthBuffer: false }))
    this.pmrem = new THREE.PMREMGenerator(gl)
    this.display = new THREE.Mesh(new THREE.PlaneGeometry(2, 2), new THREE.ShaderMaterial({
      uniforms: { uSky: { value: null } }, depthTest: false, depthWrite: false,
      vertexShader: 'varying vec2 vUv; void main(){ vUv = uv; gl_Position = vec4(position.xy, 1.0, 1.0); }',
      fragmentShader: 'uniform sampler2D uSky; varying vec2 vUv; void main(){ gl_FragColor = vec4(texture2D(uSky, vUv).rgb, 1.0);\n#include <tonemapping_fragment>\n#include <colorspace_fragment>\n}',
    }))
    this.display.frustumCulled = false
    this.display.renderOrder = -1000
  }

  set steps(n: number) { this.view.uniforms.uSteps.value = n }

  apply(s: SkyState, time: number, drift: number) {
    const u = this.view.uniforms, p = palette(s)
    u.uTime.value = time; u.uDrift.value = drift
    u.uCover.value = s.cover; u.uStorm.value = s.storm; u.uBase.value = s.base; u.uTop.value = s.top
    u.uScale.value = s.scale; u.uHaze.value = s.haze; u.uFlash.value = s.flash
    u.uSun.value.copy(s.sun).normalize()
    u.uZenith.value.fromArray(p.zen); this.horizon.fromArray(p.hor); this.sunColor.fromArray(p.sun); u.uGround.value.fromArray(p.gnd)
    this.night = p.night
  }

  render(camera: THREE.PerspectiveCamera, w: number, h: number) {
    const rw = Math.max(2, Math.round(w * this.resolution)), rh = Math.max(2, Math.round(h * this.resolution))
    const resized = this.rts[0].width !== rw || this.rts[0].height !== rh
    if (resized) this.rts.forEach((r) => r.setSize(rw, rh))
    camera.updateMatrixWorld()
    const u = this.view.uniforms, a = this.last.elements, b = camera.matrixWorld.elements
    let turn = 0
    for (let i = 0; i < 12; i++) turn += Math.abs(a[i] - b[i])
    this.last.copy(camera.matrixWorld)
    // Accumulate over frames when the view is steady; follow the camera at once when it turns.
    u.uBlend.value = resized || this.frame === 0 ? 1 : Math.min(1, 0.12 + turn * 18)
    u.uInvProj.value.copy(camera.projectionMatrixInverse); u.uCamWorld.value.copy(camera.matrixWorld)
    u.uFrame.value = this.frame++
    const src = this.rts[this.flip], dst = this.rts[1 - this.flip]
    this.flip = 1 - this.flip
    u.uPrev.value = src.texture
    this.pass(this.view, dst)
    ;(this.display.material as THREE.ShaderMaterial).uniforms.uSky.value = dst.texture
  }

  reset() { this.frame = 0 }

  bakeEnvironment(eye: THREE.Vector3): THREE.Texture {
    this.env.uniforms.uEye.value.copy(eye)
    this.pass(this.env, this.envRT)
    this.envRT.texture.mapping = THREE.EquirectangularReflectionMapping
    const next = this.pmrem.fromEquirectangular(this.envRT.texture, this.envMap ?? undefined)
    this.envMap = next
    return next.texture
  }

  private pass(mat: THREE.Material, target: THREE.WebGLRenderTarget) {
    const prev = this.gl.getRenderTarget()
    this.quad.material = mat
    this.gl.setRenderTarget(target)
    this.gl.render(this.scene, this.cam)
    this.gl.setRenderTarget(prev)
  }

  dispose() {
    this.rts.forEach((r) => r.dispose()); this.envRT.dispose(); this.envMap?.dispose(); this.pmrem.dispose()
    this.view.dispose(); this.env.dispose(); (this.display.material as THREE.Material).dispose()
  }
}

/** Sun direction for a local clock hour, tilted for a mid-latitude northern sky. */
export function sunAtHour(hour: number, out = new THREE.Vector3()) {
  const a = ((hour - 6) / 12) * Math.PI
  return out.set(Math.cos(a) * 0.9, Math.sin(a) * 0.72, 0.52).normalize()
}
