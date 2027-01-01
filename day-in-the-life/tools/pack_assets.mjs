// Packs the models Blender exports (models/*.glb) into what the page downloads (web/assets/*.glb): meshes simplified to
// what you can see at the distances the ride keeps, meshopt-compressed, their textures as WebP.
//
// Run:  npm install --no-save @gltf-transform/core @gltf-transform/extensions @gltf-transform/functions meshoptimizer sharp
//       node tools/pack_assets.mjs [name ...]
//
// Nodes keep their names and transforms, because the page poses them: so positions stay in metres (quantizing them would
// rescale the nodes), and only the other attributes are quantized.
import { readdirSync, statSync } from 'node:fs';
import { NodeIO } from '@gltf-transform/core';
import { ALL_EXTENSIONS, EXTMeshoptCompression } from '@gltf-transform/extensions';
import { dedup, prune, quantize, reorder, resample, simplifyPrimitive, textureCompress, weld } from '@gltf-transform/functions';
import { MeshoptDecoder, MeshoptEncoder, MeshoptSimplifier } from 'meshoptimizer';
import sharp from 'sharp';

const ERROR = 0.0006;  // m a surface may move when simplified: a third of a pixel at the 2 m the ride keeps from any scene
const KEEP = { avatar: 1, cart: 1, desk: 1, reading: 1, piano: 1 }; // seen close, or already light

await Promise.all([MeshoptDecoder.ready, MeshoptEncoder.ready, MeshoptSimplifier.ready]);
const io = new NodeIO().registerExtensions(ALL_EXTENSIONS).registerDependencies({ 'meshopt.decoder': MeshoptDecoder, 'meshopt.encoder': MeshoptEncoder });
const root = new URL('..', import.meta.url).pathname;
const triangles = (doc) => doc.getRoot().listMeshes().flatMap((m) => m.listPrimitives()).reduce((n, p) => n + p.getIndices().getCount() / 3, 0);

const names = process.argv.slice(2);
for (const file of readdirSync(`${root}models`).filter((f) => f.endsWith('.glb') && (!names.length || names.includes(f.slice(0, -4))))) {
  const doc = await io.read(`${root}models/${file}`), before = triangles(doc), kb = (dir) => Math.round(statSync(`${root}${dir}/${file}`).size / 1000);
  await doc.transform(dedup(), weld(), resample());
  if (!KEEP[file.slice(0, -4)]) {
    for (const mesh of doc.getRoot().listMeshes()) for (const prim of mesh.listPrimitives()) {
      const at = prim.getAttribute('POSITION'), lo = at.getMin([]), hi = at.getMax([]);
      const size = Math.max(...hi.map((v, i) => v - lo[i]));
      simplifyPrimitive(prim, { simplifier: MeshoptSimplifier, ratio: 0, error: ERROR / size });
    }
  }
  await doc.transform(
    prune({ keepAttributes: true, keepLeaves: true }), // empty nodes mark places the page looks up, and it draws on the desk's bare screen
    textureCompress({ encoder: sharp, targetFormat: 'webp', quality: 82, effort: 6 }),
    reorder({ encoder: MeshoptEncoder, target: 'size' }),
    quantize({ pattern: /^(NORMAL|TANGENT|TEXCOORD_\d|COLOR_\d|JOINTS_\d|WEIGHTS_\d)$/ }),
  );
  doc.createExtension(EXTMeshoptCompression).setRequired(true).setEncoderOptions({ method: EXTMeshoptCompression.EncoderMethod.FILTER });
  await io.write(`${root}web/assets/${file}`, doc);
  console.log(`${file}: ${before} -> ${triangles(doc)} triangles, ${kb('models')} -> ${kb('web/assets')} KB`);
}
