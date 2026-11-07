import { cpSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';

// Builds dist/chrome and dist/firefox: the same code, each with only the manifest keys and files
// its browser uses (Firefox warns about Chrome's "offscreen" permission, Chrome about Firefox's keys).
// Also dist/pages: the translator as a web page (GitHub Pages).
// OUTDIR / PLAMO_TEST_LEVEL: test builds that start with translation on (see content.ts)
const OUT = process.env.OUTDIR ?? 'dist';
// dist/ is what gets published: never with a test setting baked in
if (OUT === 'dist' && process.env.PLAMO_TEST_LEVEL) throw new Error('PLAMO_TEST_LEVEL is for test builds: set OUTDIR too');
rmSync(OUT, { recursive: true, force: true });
const STAGE = `${OUT}/.stage`;
const build = async (entrypoints: string[], format: 'esm' | 'iife') => {
  const r = await Bun.build({
    entrypoints,
    outdir: STAGE,
    target: 'browser',
    format,
    minify: true,
    define: { 'process.env.PLAMO_TEST_LEVEL': JSON.stringify(process.env.PLAMO_TEST_LEVEL ?? '') },
  });
  if (!r.success) throw new AggregateError(r.logs, 'build failed');
};
// sw.js: Chrome's service worker; bg.js: Firefox's background page (hosts the engine itself)
await build(['src/content.ts', 'src/sw.ts', 'src/bg.ts', 'src/popup.ts', 'src/translate.ts'], 'iife');
// Chrome's offscreen document and the web page host the engine, its WGSL shaders included as strings
await build(['src/offscreen.ts', 'src/web.ts'], 'esm');

const manifest = JSON.parse(readFileSync('src/manifest.json', 'utf8'));
const targets = {
  chrome: {
    files: ['sw.js', 'offscreen.js'],
    pages: ['offscreen.html'],
    manifest: { ...manifest, background: { service_worker: 'sw.js' }, browser_specific_settings: undefined },
  },
  firefox: {
    files: ['bg.js'],
    pages: [],
    manifest: { ...manifest, background: { scripts: ['bg.js'] }, permissions: manifest.permissions.filter((p: string) => p !== 'offscreen') },
  },
};
for (const [name, t] of Object.entries(targets)) {
  const dir = `${OUT}/${name}`;
  mkdirSync(dir, { recursive: true });
  for (const f of ['content.js', 'popup.js', 'translate.js', ...t.files]) cpSync(`${STAGE}/${f}`, `${dir}/${f}`);
  for (const f of ['content.css', 'popup.html', 'translate.html', ...t.pages]) cpSync(`src/${f}`, `${dir}/${f}`);
  writeFileSync(`${dir}/manifest.json`, JSON.stringify(t.manifest, null, 2) + '\n');
  cpSync('src/icons', `${dir}/icons`, { recursive: true });
  cpSync('src/_locales', `${dir}/_locales`, { recursive: true });
  // license texts ship with the extension (MIT requires the notice in every copy)
  cpSync('licenses', `${dir}/licenses`, { recursive: true });
  cpSync('THIRD_PARTY_NOTICES.md', `${dir}/THIRD_PARTY_NOTICES.md`);
}

// The web page (GitHub Pages): the translator with the engine in the page, no extension.
const PAGES = `${OUT}/pages`;
mkdirSync(PAGES, { recursive: true });
cpSync(`${STAGE}/web.js`, `${PAGES}/web.js`);
const html = readFileSync('src/translate.html', 'utf8');
if (!html.includes('<script src="translate.js"></script>')) throw new Error('translate.html: script tag not found');
writeFileSync(`${PAGES}/index.html`, html.replace('<script src="translate.js"></script>', '<script type="module" src="web.js"></script>'));
cpSync('src/icons', `${PAGES}/icons`, { recursive: true });
cpSync('licenses', `${PAGES}/licenses`, { recursive: true });
cpSync('THIRD_PARTY_NOTICES.md', `${PAGES}/THIRD_PARTY_NOTICES.md`);
rmSync(STAGE, { recursive: true });

console.log(`built -> ${OUT}/chrome, ${OUT}/firefox, ${OUT}/pages`);
