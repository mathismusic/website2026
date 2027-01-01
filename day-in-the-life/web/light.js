// Daylight: one sun, a photographed sky, and light bounced off the forest itself.
//
// The forest doesn't move, so its shadows are drawn once, into a large map over the whole ride (`shade`); the car,
// the people and the robots get a small one that follows the car (`sun`). A fragment is sunlit if both maps say so. three.js
// gives each light its own shadow, so `shade` is a second, black light in front of the sun, and the edit below hands its shadow on.
import * as THREE from 'three';

export const SUN_DIRECTION = new THREE.Vector3(2, 0, -1).normalize().multiplyScalar(Math.cos(0.8353)).setY(Math.sin(0.8353)); // 47.9 deg up, as in the sky photo
const SKY_SUN = 0.5951;    // where the sun is across the photo's width (0-1)
const SKY_GAIN = 2.5;      // the photo stores radiance / 2.5
export const HAZE = '#b9c6cf';
const SHADE_SPAN = 74;     // m covered by the forest's shadow map
const NEAR_SPAN = 22;      // m covered by the moving one

const chunk = THREE.ShaderChunk.lights_fragment_begin;
THREE.ShaderChunk.lights_fragment_begin = 'float lit, inShade = 1.0; vec3 sunlight = vec3( 0.0 ), sunward = vec3( 0.0, 1.0, 0.0 );\n' +
  chunk.replace(/directLight\.color \*= (.*directionalShadowMap.*)/, `lit = $1
		#if UNROLLED_LOOP_INDEX == 0
			inShade = lit;
		#else
			directLight.color *= lit * inShade; sunlight = directLight.color; sunward = directLight.direction;
		#endif`);

// three.js picks its five shadow samples at random per pixel, which shows as dots along soft edges. Four fixed ones, a
// texel out each way, blend smoothly, as the hardware filters each over 2x2 texels. Leaves and far plants (ONE_TAP) make do with one.
const tap = (x, y) => `texture( shadowMap, vec3( shadowCoord.xy + vec2( ${x}.0, ${y}.0 ) * texelSize, shadowCoord.z ) )`;
THREE.ShaderChunk.shadowmap_pars_fragment = THREE.ShaderChunk.shadowmap_pars_fragment.replace(
  /float radius = shadowRadius \* texelSize\.x;[^]*?\* 0\.2;/, `
				#ifdef ONE_TAP
					shadow = ${tap(0, 0)};
				#else
					shadow = ( ${tap(-1, -1)} + ${tap(1, -1)} + ${tap(-1, 1)} + ${tap(1, 1)} ) * 0.25;
				#endif`);

export function createLight(renderer, scene, skyTexture) {
  skyTexture.colorSpace = THREE.SRGBColorSpace;
  skyTexture.wrapS = THREE.RepeatWrapping;
  const dome = new THREE.Mesh(new THREE.SphereGeometry(180, 64, 24, 0, 2 * Math.PI, 0, Math.PI / 2).scale(-1, 1, 1),
    new THREE.MeshBasicMaterial({ map: skyTexture, color: new THREE.Color().setScalar(SKY_GAIN), fog: false, depthWrite: false }));
  dome.renderOrder = -1;
  const inPhoto = 2 * Math.PI * SKY_SUN; // seen from inside, u runs the other way round
  dome.rotation.y = Math.atan2(Math.sin(inPhoto), Math.cos(inPhoto)) - Math.atan2(SUN_DIRECTION.z, SUN_DIRECTION.x);
  scene.add(dome);
  scene.background = new THREE.Color(HAZE);
  scene.fog = new THREE.Fog(HAZE, 12, 130);

  const light = (color, intensity, span, size) => {
    const l = new THREE.DirectionalLight(color, intensity);
    l.castShadow = true;
    l.shadow.mapSize.set(size, size);
    Object.assign(l.shadow.camera, { left: -span / 2, right: span / 2, top: span / 2, bottom: -span / 2, near: 1, far: 140 });
    scene.add(l, l.target);
    return l;
  };
  const shade = light('#000000', 1, SHADE_SPAN, 4096), sun = light('#ffeeda', 6.5, NEAR_SPAN, 2048);
  shade.shadow.bias = -0.0006; shade.shadow.normalBias = 0.04; shade.shadow.autoUpdate = false;
  sun.shadow.bias = -0.0005; sun.shadow.normalBias = 0.02;
  const place = (l, p) => { l.target.position.copy(p); l.position.copy(p).addScaledVector(SUN_DIRECTION, 60); };
  place(shade, new THREE.Vector3(0, 0, 2));
  const pmrem = new THREE.PMREMGenerator(renderer), cube = new THREE.WebGLCubeRenderTarget(256, { type: THREE.HalfFloatType });
  scene.environment = pmrem.fromScene(new THREE.Scene()).texture; // black until the bake: shaders differ with and without one, and this way each is compiled once

  return {
    // Hands the graphics driver every shader at once, as it compiles them side by side: everything's for the screen, and
    // those of what the bake photographs for the bake too. Resolves when the screen's are done.
    compile(camera, photographed) {
      renderer.setRenderTarget(cube);
      for (const o of photographed) renderer.compile(o, camera, scene);
      renderer.setRenderTarget(null);
      return renderer.compileAsync(scene, camera);
    },
    follow(p) { place(sun, p); dome.position.set(p.x, -3, p.z); },
    // Draws the forest's shadows (only what `isStill` picks casts, now and never again) and then photographs the
    // forest from `eye`, without what is `inside` it, as the image-based light for everything.
    bake(isStill, inside, eye) {
      const casts = new Map();
      scene.traverse((o) => { if (o.isMesh) { casts.set(o, o.castShadow); o.castShadow = o.castShadow && isStill(o); } });
      shade.shadow.needsUpdate = true;
      renderer.render(scene, new THREE.PerspectiveCamera(1, 1, 0.1, 0.2));
      for (const [o, was] of casts) o.castShadow = was && !isStill(o);
      const shown = inside.filter((o) => o.visible && o !== dome && !o.isLight);
      for (const o of shown) o.visible = false;
      const probe = new THREE.CubeCamera(0.3, 300, cube);
      probe.position.copy(eye);
      for (let bounce = 0; bounce < 2; bounce++) { // the second photograph is taken by the light of the first
        probe.update(renderer, scene);
        scene.environment = pmrem.fromCubemap(cube.texture).texture;
      }
      for (const o of shown) o.visible = true;
      scene.environmentIntensity = 1.4; // the probe hangs in the clearing's middle; shade under the trees gets more bounce than it sees
      cube.dispose();
    },
  };
}
