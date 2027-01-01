// Sorts a mesh's triangles into square tiles on the ground, `size` m across, by where their middles lie.
// Returns each tile's list of vertex numbers, three to a triangle.
export function tileCorners(geometry, size) {
  const at = geometry.attributes.position, tiles = new Map();
  const corner = (i) => geometry.index?.getX(i) ?? i;
  for (let i = 0; i < (geometry.index ?? at).count; i += 3) {
    const abc = [corner(i), corner(i + 1), corner(i + 2)];
    const tile = (axis) => Math.floor(abc.reduce((sum, v) => sum + at[axis](v), 0) / 3 / size);
    const key = `${tile('getX')},${tile('getZ')}`;
    if (!tiles.has(key)) tiles.set(key, []);
    tiles.get(key).push(...abc);
  }
  return [...tiles.values()];
}
