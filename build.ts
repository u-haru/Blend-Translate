import { cpSync, rmSync } from 'node:fs';

// OUTDIR / PLAMO_TEST_LEVEL: test builds that start with translation on (see content.ts)
const OUT = process.env.OUTDIR ?? 'dist';
// dist/ is what gets published: never with a test setting baked in
if (OUT === 'dist' && process.env.PLAMO_TEST_LEVEL) throw new Error('PLAMO_TEST_LEVEL is for test builds: set OUTDIR too');
rmSync(OUT, { recursive: true, force: true });
const build = async (entrypoints: string[], format: 'esm' | 'iife') => {
  const r = await Bun.build({
    entrypoints,
    outdir: OUT,
    target: 'browser',
    format,
    minify: true,
    define: { 'process.env.PLAMO_TEST_LEVEL': JSON.stringify(process.env.PLAMO_TEST_LEVEL ?? '') },
  });
  if (!r.success) throw new AggregateError(r.logs, 'build failed');
};
// sw.js: Chrome's service worker; bg.js: Firefox's background page (hosts the engine itself)
await build(['src/content.ts', 'src/sw.ts', 'src/bg.ts', 'src/popup.ts'], 'iife');
// the offscreen document bundles the engine, its WGSL shaders included as strings
await build(['src/offscreen.ts'], 'esm');

for (const f of ['manifest.json', 'content.css', 'popup.html', 'offscreen.html']) cpSync(`src/${f}`, `${OUT}/${f}`);
cpSync('src/icons', `${OUT}/icons`, { recursive: true });
cpSync('src/_locales', `${OUT}/_locales`, { recursive: true });
// license texts ship with the extension (MIT requires the notice in every copy)
cpSync('licenses', `${OUT}/licenses`, { recursive: true });
cpSync('THIRD_PARTY_NOTICES.md', `${OUT}/THIRD_PARTY_NOTICES.md`);

console.log(`built -> ${OUT}/`);
