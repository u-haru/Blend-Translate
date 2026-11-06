import { cpSync, rmSync } from 'node:fs';

const OUT = 'dist';
rmSync('dist', { recursive: true, force: true });
const build = async (entrypoints: string[], format: 'esm' | 'iife') => {
  const r = await Bun.build({ entrypoints, outdir: OUT, target: 'browser', format, minify: true });
  if (!r.success) throw new AggregateError(r.logs, 'build failed');
};
await build(['src/content.ts', 'src/sw.ts', 'src/popup.ts'], 'iife');
// the offscreen document bundles the engine, its WGSL shaders included as strings
await build(['src/offscreen.ts'], 'esm');

for (const f of ['manifest.json', 'content.css', 'popup.html', 'offscreen.html']) cpSync(`src/${f}`, `${OUT}/${f}`);

console.log('built -> dist/');
