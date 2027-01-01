// Thousands of plants from a few scanned models. Each species is drawn as its real model near you and, further off, as
// an impostor: one upright quad that shows the model as photographed from the nearest of VIEWS directions. The photographs are taken here,
// at load, so they cost no download. Each frame every plant in view is sorted into one list or the other.
import * as THREE from 'three';
import { tileCorners } from './tiles.js';

const VIEWS = 8;
const CELL = 8;                        // m
const FADE = 2.5;                      // m over which a plant dissolves from one form to the next
const time = { value: 0 };
export const tick = (dt) => { time.value += dt; };

const DITHER = 'fract( 52.9829189 * fract( dot( gl_FragCoord.xy, vec2( 0.06711056, 0.00583715 ) ) ) )';
const LIT_THROUGH = /* glsl */`
#include <lights_fragment_end>
reflectedLight.directDiffuse += diffuseColor.rgb * vec3( 1.1, 1.15, 0.6 ) * RECIPROCAL_PI * sunlight * THROUGH * ( 0.35 + 0.65 * saturate( - dot( normal, sunward ) ) );`;

// Near plants: they dissolve with aFade; leaves also sway, let the sun through, and are lit as part of the crown (a card's
// back is as bright as its front).
function patch(material, leaf) {
  if (leaf) (material.defines ??= {}).ONE_TAP = '';
  material.onBeforeCompile = (s) => {
    s.uniforms.time = time;
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nattribute float aFade; varying float vFade; uniform float time;')
      .replace('#include <begin_vertex>', `#include <begin_vertex>\nvFade = aFade;${leaf ? `
        vec3 root = ( instanceMatrix * vec4( position, 1.0 ) ).xyz;
        transformed += 0.012 * min( position.y, 4.0 ) * vec3( sin( 1.3 * time + 0.7 * root.x + 0.4 * root.y ), 0.4 * sin( 2.1 * time + root.z + root.x ), cos( 1.1 * time + 0.8 * root.z ) );` : ''}`);
    s.fragmentShader = s.fragmentShader.replace('#include <common>', '#include <common>\nvarying float vFade;')
      .replace('#include <alphatest_fragment>', `#include <alphatest_fragment>\nif ( ${DITHER} >= vFade ) discard;`);
    if (leaf) {
      s.fragmentShader = s.fragmentShader.replace('#include <normal_fragment_begin>', THREE.ShaderChunk.normal_fragment_begin.replace('gl_FrontFacing ? 1.0 : - 1.0', '1.0'))
        .replace('#include <lights_fragment_end>', LIT_THROUGH.replace('THROUGH', '0.55'));
    }
  };
  material.customProgramCacheKey = () => `plant-${leaf}`;
  return material;
}

// The model photographed from VIEWS directions, side by side: colour (gamma 2, alpha = cover) and world-space normals.
function photograph(renderer, parts, reach, top, [width, height]) {
  const shots = ['vec4( sqrt( c.rgb ), 1.0 )', 'vec4( normalize( vN ) * 0.5 + 0.5, 1.0 )'].map((out, k) => {
    const target = new THREE.WebGLRenderTarget(VIEWS * width, height, { samples: 4, generateMipmaps: true, minFilter: THREE.LinearMipmapLinearFilter, anisotropy: 4 });
    const scene = new THREE.Scene(), camera = new THREE.OrthographicCamera(-reach, reach, top, 0, 0.1, 100);
    for (const p of parts) {
      scene.add(new THREE.Mesh(p.geometry, new THREE.ShaderMaterial({
        side: THREE.DoubleSide, uniforms: { map: { value: p.material.map } }, defines: p.geometry.attributes.color ? { TINT: 1 } : {},
        vertexShader: 'attribute vec4 color; varying vec2 vUv; varying vec3 vN, vC;\nvoid main() { vUv = uv; vN = normal;\n#ifdef TINT\nvC = color.rgb;\n#else\nvC = vec3( 1.0 );\n#endif\ngl_Position = projectionMatrix * modelViewMatrix * vec4( position, 1.0 ); }',
        fragmentShader: `uniform sampler2D map; varying vec2 vUv; varying vec3 vN, vC; void main() { vec4 c = texture2D( map, vUv, -2.5 ); if ( c.a < 0.5 ) discard; // sharper than the photo needs: averaged leaf cards would fill in
 c.rgb *= vC; gl_FragColor = ${out}; }`,
      })));
    }
    const clear = renderer.getClearColor(new THREE.Color()), alpha = renderer.getClearAlpha();
    renderer.setRenderTarget(target);
    renderer.setClearColor(0, 0);
    target.scissorTest = true;
    for (let i = 0; i < VIEWS; i++) {
      const a = (i / VIEWS) * 2 * Math.PI;
      camera.position.set(50 * Math.sin(a), 0, 50 * Math.cos(a));
      camera.lookAt(0, 0, 0);
      target.viewport.set(i * width, 0, width, height);
      target.scissor.set(i * width, 0, width, height);
      renderer.setRenderTarget(target);
      renderer.render(scene, camera);
    }
    renderer.setRenderTarget(null);
    renderer.setClearColor(clear, alpha);
    return target.texture;
  });
  return { color: shots[0], normal: shots[1] };
}

function impostorMaterial(photos) {
  const m = new THREE.MeshStandardMaterial({ roughness: 1, side: THREE.DoubleSide });
  m.defines.ONE_TAP = '';
  m.onBeforeCompile = (s) => {
    Object.assign(s.uniforms, { photo: { value: photos.color }, bumps: { value: photos.normal } });
    s.vertexShader = s.vertexShader.replace('#include <common>', `#include <common>
      attribute vec4 iSpot; attribute vec3 iShape; attribute float aFade; varying float vFade, vTurn, vView; varying vec2 vAt;`)
      .replace('#include <begin_vertex>', `
      vec2 away = normalize( cameraPosition.xz - iSpot.xz ); // from the plant to you
      vec3 transformed = iSpot.xyz + vec3( away.y, 0.0, - away.x ) * position.x * iShape.x + vec3( 0.0, position.y * iShape.y, 0.0 );
      vTurn = iSpot.w; vFade = aFade; vAt = vec2( position.x + 0.5, position.y );
      vView = mod( ( atan( away.x, away.y ) - iSpot.w ) / 6.2831853 * ${VIEWS}.0, ${VIEWS}.0 );`);
    s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>
      uniform sampler2D photo, bumps; varying float vFade, vTurn, vView; varying vec2 vAt;
      vec2 cell( float k ) { return vec2( ( mod( k, ${VIEWS}.0 ) + clamp( vAt.x, 0.01, 0.99 ) ) / ${VIEWS}.0, vAt.y ); }`)
      .replace('#include <map_fragment>', `
      float k = floor( vView + 0.5 ); // the nearest photograph
      vec4 shot = texture2D( photo, cell( k ), -0.7 );
      if ( shot.a < 0.35 || ${DITHER} < vFade ) discard; // the pixels the model has taken over
      vec3 seenColor = shot.rgb / shot.a; // premultiplied by its cover
      diffuseColor.rgb = seenColor * seenColor * mix( 0.6, 1.0, smoothstep( 0.0, 0.8, vAt.y ) );`)
      .replace('#include <normal_fragment_maps>', `
      vec4 shotN = texture2D( bumps, cell( k ), -0.7 );
      vec3 seen = shotN.xyz / max( shotN.a, 0.01 ) * 2.0 - 1.0;
      float c = cos( vTurn ), n = sin( vTurn );
      normal = normalize( ( viewMatrix * vec4( c * seen.x + n * seen.z, seen.y, c * seen.z - n * seen.x, 0.0 ) ).xyz );`)
      .replace('#include <lights_fragment_end>', LIT_THROUGH.replace('THROUGH', '0.3'));
  };
  return m;
}

// A large still mesh as separate tiles, so that those out of view are not drawn. They share its vertices.
export function tiled(mesh, size = 24) {
  const group = new THREE.Group(), p = new THREE.Vector3();
  for (const corners of tileCorners(mesh.geometry, size)) {
    const part = new THREE.BufferGeometry(), box = new THREE.Box3();
    for (const [name, attribute] of Object.entries(mesh.geometry.attributes)) part.setAttribute(name, attribute);
    part.setIndex(corners);
    for (const i of corners) box.expandByPoint(p.fromBufferAttribute(mesh.geometry.attributes.position, i));
    part.boundingSphere = box.getBoundingSphere(new THREE.Sphere());
    const tile = new THREE.Mesh(part, mesh.material);
    Object.assign(tile, { castShadow: mesh.castShadow, receiveShadow: mesh.receiveShadow, renderOrder: mesh.renderOrder });
    Object.assign(tile.userData, mesh.userData);
    group.add(tile);
  }
  return group;
}

// One species' plants. `parts`: its meshes; `range`: m out to which the model is drawn; `photo`: pixels of each photograph
// that stands in for it from there out to `until` m, or nothing.
export function createSpecies(renderer, scene, parts, spots, { range, until, photo }) {
  const n = spots.length, box = new THREE.Box3();
  for (const p of parts) { p.geometry.computeBoundingBox(); box.union(p.geometry.boundingBox); }
  const reach = Math.max(box.max.x, -box.min.x, box.max.z, -box.min.z), top = box.max.y;
  const matrices = new THREE.InstancedBufferAttribute(new Float32Array(16 * n), 16).setUsage(THREE.DynamicDrawUsage);
  const fades = new THREE.InstancedBufferAttribute(new Float32Array(n), 1).setUsage(THREE.DynamicDrawUsage);
  const m = new THREE.Matrix4(), q = new THREE.Quaternion(), all = new Float32Array(16 * n);
  spots.forEach((s, i) => m.compose(new THREE.Vector3(s.x, s.y, s.z), q.setFromAxisAngle(THREE.Object3D.DEFAULT_UP, s.turn), new THREE.Vector3().setScalar(s.scale)).toArray(all, 16 * i));
  const near = parts.map((p) => {
    p.geometry.setAttribute('aFade', fades);
    const mesh = new THREE.InstancedMesh(p.geometry, patch(p.material, p.leaf), n);
    mesh.instanceMatrix = matrices;
    mesh.frustumCulled = false;
    mesh.receiveShadow = true;
    mesh.castShadow = p.casts;
    mesh.userData.still = true;
    scene.add(mesh);
    return mesh;
  });
  let far = null, spotAt, shape, farFades;
  if (photo) {
    const geo = new THREE.InstancedBufferGeometry();
    geo.setAttribute('position', new THREE.Float32BufferAttribute([-0.5, 0, 0, 0.5, 0, 0, 0.5, 1, 0, -0.5, 1, 0], 3));
    geo.setAttribute('normal', new THREE.Float32BufferAttribute([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1], 3));
    geo.setIndex([0, 1, 2, 0, 2, 3]);
    spotAt = new THREE.InstancedBufferAttribute(new Float32Array(4 * n), 4).setUsage(THREE.DynamicDrawUsage);
    shape = new THREE.InstancedBufferAttribute(new Float32Array(3 * n), 3).setUsage(THREE.DynamicDrawUsage);
    farFades = new THREE.InstancedBufferAttribute(new Float32Array(n), 1).setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('iSpot', spotAt); geo.setAttribute('iShape', shape); geo.setAttribute('aFade', farFades);
    far = new THREE.Mesh(geo, impostorMaterial(photograph(renderer, parts, reach, top, photo)));
    far.frustumCulled = false;
    far.receiveShadow = true;
    scene.add(far);
  }
  // The spots in CELL m squares, so that whole squares out of view are skipped, and the rest are drawn nearest first: leaves
  // hidden behind nearer ones then cost no shading.
  const squares = new Map();
  spots.forEach((s, i) => {
    const key = `${Math.floor(s.x / CELL)},${Math.floor(s.z / CELL)}`;
    if (!squares.has(key)) squares.set(key, { plants: [], box: new THREE.Box3(), ball: new THREE.Sphere(), away: 0 });
    const c = squares.get(key), r = reach * s.scale;
    c.plants.push(i);
    c.box.expandByPoint(new THREE.Vector3(s.x - r, s.y, s.z - r)).expandByPoint(new THREE.Vector3(s.x + r, s.y + top * s.scale, s.z + r));
  });
  const cells = [...squares.values()];
  for (const c of cells) c.box.getBoundingSphere(c.ball);
  const ball = new THREE.Sphere(), last = photo ? until : range;
  return {
    reach, top, spots,
    // Sorts the plants for this view; with no camera, every plant is drawn as its model (for the one-time shadows).
    update(eye, frustum) {
      let a = 0, b = 0;
      if (eye) {
        for (const c of cells) c.away = Math.hypot(c.ball.center.x - eye.x, c.ball.center.z - eye.z);
        cells.sort((c, d) => c.away - d.away);
      }
      for (const c of cells) {
        if (eye && (c.away - c.ball.radius > last || !frustum.intersectsSphere(c.ball))) continue;
        for (const i of c.plants) {
          const s = spots[i], d = eye ? Math.hypot(s.x - eye.x, s.z - eye.z) : 0;
          if (eye) {
            if (d > last) continue;
            ball.center.set(s.x, s.y + top * s.scale / 2, s.z);
            ball.radius = Math.hypot(reach, top / 2) * s.scale;
            if (!frustum.intersectsSphere(ball)) continue;
          }
          const fade = THREE.MathUtils.clamp((range - d) / FADE, 0, 1);
          if (fade > 0) {
            for (let k = 0; k < 16; k++) matrices.array[16 * a + k] = all[16 * i + k];
            fades.array[a++] = fade;
          }
          if (photo && fade < 1) {
            const at = spotAt.array, by = shape.array;
            at[4 * b] = s.x; at[4 * b + 1] = s.y; at[4 * b + 2] = s.z; at[4 * b + 3] = s.turn;
            by[3 * b] = 2 * reach * s.scale; by[3 * b + 1] = top * s.scale;
            farFades.array[b++] = Math.max(0.9 * fade, 1 - (last - d) / FADE); // and it dissolves again at the last
          }
        }
      }
      for (const mesh of near) { mesh.count = a; mesh.visible = a > 0; }
      for (const [attr, count] of [[matrices, 16 * a], [fades, a], ...(far ? [[spotAt, 4 * b], [shape, 3 * b], [farFades, b]] : [])]) {
        attr.clearUpdateRanges();
        attr.addUpdateRange(0, count);
        attr.needsUpdate = count > 0;
      }
      if (far) { far.geometry.instanceCount = b; far.visible = b > 0; }
    },
  };
}
