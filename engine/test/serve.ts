// Test server for the engine (see engine/SPEC.md "Tests").
//   DATA=<dir with model.gguf> PORT=8787 bun engine/test/serve.ts
// /<name>.html from engine/test, /<name>.js = engine/test/<name>.ts bundled per request,
// /wgsl/* from engine/wgsl, /meta, /tensor/<name>, /model.gguf, /wllama.wasm.
import { parseGguf } from '../gguf';

const DATA = process.env.DATA ?? `${import.meta.dir}/.cache`;
const PORT = +(process.env.PORT ?? 8787);
const model = Bun.file(`${DATA}/model.gguf`);
if (!(await model.exists())) throw new Error(`${DATA}/model.gguf not found (download the Q4_K_M GGUF there)`);

const gguf = parseGguf(new Uint8Array(await model.slice(0, 16 << 20).arrayBuffer()));
// metadata without the big tokenizer arrays (pages that need the vocab read /model.gguf or /vocab)
const metaSmall = Object.fromEntries(Object.entries(gguf.meta).filter(([, v]) => !Array.isArray(v) || v.length < 64));
const meta = JSON.stringify({ tensors: gguf.tensors, dataStart: gguf.dataStart, meta: metaSmall });
const vocab = JSON.stringify({
  tokens: gguf.meta['tokenizer.ggml.tokens'],
  scores: gguf.meta['tokenizer.ggml.scores'],
  types: gguf.meta['tokenizer.ggml.token_type'],
});

const dir = import.meta.dir;
Bun.serve({
  port: PORT,
  async fetch(req) {
    const { pathname } = new URL(req.url);
    const name = pathname.slice(1);
    if (pathname === '/') return new Response('engine test server');
    if (/^[\w-]+\.html$/.test(name)) return new Response(Bun.file(`${dir}/${name}`));
    if (/^[\w-]+\.js$/.test(name)) {
      const r = await Bun.build({ entrypoints: [`${dir}/${name.replace(/\.js$/, '.ts')}`], target: 'browser', format: 'esm' });
      if (!r.success) return new Response(r.logs.map(String).join('\n'), { status: 500 });
      return new Response(await r.outputs[0].text(), { headers: { 'content-type': 'text/javascript' } });
    }
    if (pathname.startsWith('/wgsl/')) return new Response(Bun.file(`${dir}/../wgsl/${pathname.slice(6)}`));
    if (pathname === '/meta') return new Response(meta, { headers: { 'content-type': 'application/json' } });
    if (pathname === '/vocab') return new Response(vocab, { headers: { 'content-type': 'application/json' } });
    if (pathname.startsWith('/tensor/')) {
      const t = gguf.tensors.find((t) => t.name === decodeURIComponent(pathname.slice(8)));
      if (!t) return new Response('no such tensor', { status: 404 });
      const start = gguf.dataStart + t.offset;
      return new Response(model.slice(start, start + t.bytes));
    }
    if (pathname === '/model.gguf') return new Response(model);
    // reference outputs cached by ref-dump runs (e.g. /native/ref/gen.jsonl)
    if (pathname.startsWith('/native/') && !pathname.includes('..')) return new Response(Bun.file(`${DATA}/${pathname.slice(8)}`));
    if (pathname === '/wllama.wasm')
      return new Response(Bun.file(`${dir}/../../node_modules/@wllama/wllama/esm/wasm/wllama.wasm`), { headers: { 'content-type': 'application/wasm' } });
    return new Response('not found', { status: 404 });
  },
});
console.log(`engine test server: http://localhost:${PORT}/`);
