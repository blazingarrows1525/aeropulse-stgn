import * as THREE from 'three'

// Simplified real-world continental outlines [lon, lat] for crisp offline procedural Earth canvas textures
export const WORLD_POLYGONS: [number, number][][] = [
  // North America
  [[-168,66],[-162,55],[-140,60],[-130,54],[-124,49],[-124,42],[-122,37],[-117,32],[-112,28],[-106,22],[-97,18],[-92,15],[-86,10],[-79,8],[-82,16],[-87,21],[-97,22],[-96,29],[-89,30],[-82,25],[-80,32],[-75,35],[-70,42],[-65,45],[-60,47],[-67,52],[-56,51],[-64,59],[-78,62],[-82,53],[-95,58],[-100,68],[-122,70],[-142,70],[-160,71],[-168,66]],
  // Greenland
  [[-52,60],[-43,60],[-20,70],[-18,81],[-42,83],[-68,78],[-56,66],[-52,60]],
  // South America
  [[-79,9],[-72,12],[-62,10],[-50,0],[-35,-6],[-38,-14],[-42,-23],[-50,-30],[-58,-38],[-66,-45],[-69,-55],[-74,-52],[-73,-40],[-71,-28],[-76,-15],[-81,-5],[-79,9]],
  // Europe
  [[-9,37],[-9,43],[-2,43],[-4,48],[2,51],[8,54],[10,58],[5,62],[18,70],[30,70],[40,66],[52,66],[60,55],[44,44],[30,45],[26,40],[20,39],[14,45],[12,38],[4,43],[0,38],[-9,37]],
  // UK / Ireland
  [[-6,50],[2,51],[0,58],[-6,58],[-6,50]],
  // Africa
  [[-17,15],[-12,28],[-6,36],[10,37],[16,32],[25,31],[33,31],[43,12],[51,12],[42,2],[40,-10],[35,-24],[28,-33],[18,-34],[14,-22],[12,-6],[9,4],[0,5],[-8,5],[-15,10],[-17,15]],
  // Asia
  [[27,40],[42,42],[56,56],[60,68],[85,73],[115,74],[145,70],[170,66],[160,56],[140,54],[130,42],[122,38],[122,30],[114,22],[108,16],[102,10],[100,2],[104,1],[100,14],[90,22],[80,10],[72,20],[62,25],[50,30],[36,36],[27,40]],
  // Japan
  [[130,31],[136,34],[142,41],[145,44],[140,44],[135,36],[130,31]],
  // Australia
  [[114,-22],[122,-17],[132,-12],[142,-11],[148,-20],[154,-28],[150,-37],[140,-38],[132,-32],[122,-34],[115,-34],[114,-22]],
  // Cuba / Caribbean
  [[-84,22],[-74,20],[-76,19],[-85,21],[-84,22]],
]

// High-recognition continental US polygon [lon, lat] for the 3D sculpted Airspace Operations Table
export const US_OUTLINE: [number, number][] = [
  [-124.7, 48.9], [-124.5, 42.0], [-122.4, 37.8], [-120.6, 34.6], [-117.1, 32.5],
  [-111.0, 31.3], [-106.5, 31.8], [-103.0, 29.0], [-99.2, 27.5], [-97.1, 25.9],
  [-97.0, 28.0], [-93.8, 29.7], [-89.4, 29.1], [-86.5, 30.4], [-83.0, 29.5],
  [-81.8, 25.1], [-80.1, 25.8], [-80.4, 28.5], [-81.3, 31.0], [-78.5, 33.8],
  [-75.5, 35.2], [-75.9, 37.0], [-74.0, 40.5], [-71.8, 41.3], [-69.9, 41.7],
  [-70.6, 43.0], [-67.0, 44.8], [-67.8, 47.4], [-71.5, 45.0], [-75.0, 45.0],
  [-79.0, 43.2], [-83.0, 42.4], [-82.5, 45.8], [-86.8, 45.9], [-88.0, 46.8],
  [-92.2, 46.8], [-95.1, 49.0], [-104.0, 49.0], [-117.0, 49.0], [-124.7, 48.9],
]

// Bounding box for continental US 3D table
export const US_BOUNDS = { lonMin: -126.5, lonMax: -65.5, latMin: 24.0, latMax: 50.2 }

export function usLonLatToTable(lon: number, lat: number, width = 14, depth = 7.6): [number, number] {
  const x = ((lon - US_BOUNDS.lonMin) / (US_BOUNDS.lonMax - US_BOUNDS.lonMin) - 0.5) * width
  // Three.js +Z goes toward viewer (south); north = -Z
  const z = (0.5 - (lat - US_BOUNDS.latMin) / (US_BOUNDS.latMax - US_BOUNDS.latMin)) * depth
  return [x, z]
}

export function latLonToSphere(lat: number, lon: number, r: number): THREE.Vector3 {
  const phi = ((90 - lat) * Math.PI) / 180
  const theta = ((lon + 180) * Math.PI) / 180
  return new THREE.Vector3(
    -r * Math.sin(phi) * Math.cos(theta),
    r * Math.cos(phi),
    r * Math.sin(phi) * Math.sin(theta)
  )
}

export function createEarthTextures(isNight: boolean): { map: THREE.CanvasTexture; bumpMap: THREE.CanvasTexture } {
  const w = 1024
  const h = 512
  const canvas = document.createElement('canvas')
  canvas.width = w
  canvas.height = h
  const ctx = canvas.getContext('2d')!

  const bump = document.createElement('canvas')
  bump.width = w
  bump.height = h
  const bctx = bump.getContext('2d')!

  // Ocean gradient — architectural ceramic/chart aesthetic (never neon blue-black)
  const og = ctx.createLinearGradient(0, 0, 0, h)
  if (isNight) {
    og.addColorStop(0, '#1e2834')
    og.addColorStop(0.5, '#17202b')
    og.addColorStop(1, '#1d2732')
  } else {
    og.addColorStop(0, '#c8d6e3')
    og.addColorStop(0.5, '#b6c9da')
    og.addColorStop(1, '#c5d4e2')
  }
  ctx.fillStyle = og
  ctx.fillRect(0, 0, w, h)

  bctx.fillStyle = '#202020'
  bctx.fillRect(0, 0, w, h)

  // Subtle nautical graticule grid lines on ocean
  ctx.strokeStyle = isNight ? 'rgba(180,200,220,0.09)' : 'rgba(27,77,122,0.13)'
  ctx.lineWidth = 1
  for (let lon = -180; lon <= 180; lon += 15) {
    const x = ((lon + 180) / 360) * w
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, h); ctx.stroke()
  }
  for (let lat = -75; lat <= 75; lat += 15) {
    const y = ((90 - lat) / 180) * h
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(w, y); ctx.stroke()
  }

  // Draw continents with crisp embossed shoreline
  const drawPoly = (target: CanvasRenderingContext2D, poly: [number, number][]) => {
    target.beginPath()
    poly.forEach(([lon, lat], i) => {
      const x = ((lon + 180) / 360) * w
      const y = ((90 - lat) / 180) * h
      if (i === 0) target.moveTo(x, y)
      else target.lineTo(x, y)
    })
    target.closePath()
  }

  for (const poly of WORLD_POLYGONS) {
    drawPoly(ctx, poly)
    ctx.fillStyle = isNight ? '#2b313a' : '#f1f3f5'
    ctx.fill()
    ctx.lineWidth = 1.6
    ctx.strokeStyle = isNight ? 'rgba(111,163,207,0.42)' : 'rgba(27,77,122,0.38)'
    ctx.stroke()

    drawPoly(bctx, poly)
    bctx.fillStyle = '#cfcfcf'
    bctx.fill()
  }

  // Subtle highlight around US airspace corridor
  const us = WORLD_POLYGONS[0]
  if (us) {
    ctx.save()
    ctx.strokeStyle = isNight ? 'rgba(240,90,43,0.4)' : 'rgba(217,72,30,0.30)'
    ctx.lineWidth = 1.2
    ctx.setLineDash([4, 4])
    ctx.strokeRect(((US_BOUNDS.lonMin + 180) / 360) * w, ((90 - US_BOUNDS.latMax) / 180) * h,
      ((US_BOUNDS.lonMax - US_BOUNDS.lonMin) / 360) * w, ((US_BOUNDS.latMax - US_BOUNDS.latMin) / 180) * h)
    ctx.restore()
  }

  const map = new THREE.CanvasTexture(canvas)
  map.colorSpace = THREE.SRGBColorSpace
  map.anisotropy = 4
  const bumpMap = new THREE.CanvasTexture(bump)
  return { map, bumpMap }
}

/**
 * Procedural 3D miniature commercial airliner (nose points along +Z for clean lookAt orientation).
 * Shared by Hero Globe, 3D US Airspace Table, and Live Gate Predictor Diorama!
 */
export function buildAirlinerGeometry(liveryHex = '#f7f9fb', accentHex = '#d9481e', darkHex = '#1b4d7a'): THREE.Group {
  const g = new THREE.Group()
  const bodyMat = new THREE.MeshStandardMaterial({ color: liveryHex, roughness: 0.28, metalness: 0.25 })
  const accentMat = new THREE.MeshStandardMaterial({ color: accentHex, roughness: 0.3, metalness: 0.15 })
  const wingMat = new THREE.MeshStandardMaterial({ color: '#d5dde5', roughness: 0.35, metalness: 0.5 })
  const glassMat = new THREE.MeshStandardMaterial({ color: darkHex, roughness: 0.15, metalness: 0.85 })

  // Fuselage along +Z
  const fuse = new THREE.Mesh(new THREE.CapsuleGeometry(0.11, 0.9, 8, 16), bodyMat)
  fuse.rotation.x = Math.PI / 2
  fuse.castShadow = true
  g.add(fuse)

  // Cockpit windshield
  const cockpit = new THREE.Mesh(new THREE.BoxGeometry(0.13, 0.06, 0.12), glassMat)
  cockpit.position.set(0, 0.055, 0.44)
  cockpit.rotation.x = 0.28
  g.add(cockpit)

  // Swept main wings
  const wingShape = new THREE.Shape()
  wingShape.moveTo(0, 0.18)
  wingShape.lineTo(0.76, -0.26)
  wingShape.lineTo(0.76, -0.37)
  wingShape.lineTo(0, -0.14)
  wingShape.closePath()
  const wingGeo = new THREE.ExtrudeGeometry(wingShape, { depth: 0.025, bevelEnabled: true, bevelThickness: 0.008, bevelSize: 0.008, bevelSegments: 1 })
  wingGeo.rotateX(-Math.PI / 2)
  const rightWing = new THREE.Mesh(wingGeo, wingMat)
  rightWing.position.set(0.06, -0.02, 0.06)
  rightWing.castShadow = true
  g.add(rightWing)
  const leftWing = rightWing.clone()
  leftWing.scale.x = -1
  leftWing.position.x = -0.06
  g.add(leftWing)

  // Winglets (aviation signal orange!)
  const wletGeo = new THREE.BoxGeometry(0.02, 0.11, 0.09)
  const wr = new THREE.Mesh(wletGeo, accentMat)
  wr.position.set(0.82, 0.04, -0.26)
  wr.rotation.z = -0.18
  g.add(wr)
  const wl = wr.clone()
  wl.position.x = -0.82
  wl.rotation.z = 0.18
  g.add(wl)

  // Twin under-wing turbofan engines
  const engGeo = new THREE.CylinderGeometry(0.052, 0.048, 0.22, 12)
  engGeo.rotateX(Math.PI / 2)
  for (const s of [-1, 1]) {
    const eng = new THREE.Mesh(engGeo, accentMat)
    eng.position.set(s * 0.31, -0.075, 0.02)
    eng.castShadow = true
    g.add(eng)
  }

  // Horizontal stabilizer
  const hstab = new THREE.Mesh(new THREE.BoxGeometry(0.56, 0.022, 0.14), wingMat)
  hstab.position.set(0, 0.02, -0.45)
  g.add(hstab)

  // Vertical tail fin (signature orange livery!)
  const finShape = new THREE.Shape()
  finShape.moveTo(0, 0)
  finShape.lineTo(-0.22, 0)
  finShape.lineTo(-0.34, 0.3)
  finShape.lineTo(-0.20, 0.3)
  finShape.closePath()
  const finGeo = new THREE.ExtrudeGeometry(finShape, { depth: 0.026, bevelEnabled: true, bevelThickness: 0.005, bevelSize: 0.005, bevelSegments: 1 })
  finGeo.rotateY(-Math.PI / 2)
  const fin = new THREE.Mesh(finGeo, accentMat)
  fin.position.set(0.013, 0.05, -0.26)
  fin.castShadow = true
  g.add(fin)

  return g
}

export function createUSReliefGeometry(width = 14, depth = 7.6, height = 0.28): THREE.ExtrudeGeometry {
  const shape = new THREE.Shape()
  US_OUTLINE.forEach(([lon, lat], i) => {
    const [x, z] = usLonLatToTable(lon, lat, width, depth)
    // Shape uses XY; rotating -PI/2 around X maps shape +Y -> -Z (north!)
    const sy = -z
    if (i === 0) shape.moveTo(x, sy)
    else shape.lineTo(x, sy)
  })
  shape.closePath()
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: height,
    bevelEnabled: true,
    bevelThickness: 0.08,
    bevelSize: 0.08,
    bevelSegments: 3,
  })
  geo.rotateX(-Math.PI / 2)
  return geo
}
