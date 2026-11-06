// Opens an engine test page in Chrome and prints window.__result as JSON.
//   node engine/test/run.mjs "http://localhost:8787/foo.html?x=1" [--mobile] [--fallback] [--profile DIR] [--shot FILE]
// --mobile: Pixel 5 screen/UA (pages should also take ?mobile=1 to request default WebGPU limits)
// --fallback: software WebGPU (SwiftShader; pages should take ?fallback=1 for forceFallbackAdapter)
// Each concurrent user should pass its own --profile (Chrome locks a profile dir).
import puppeteer, { KnownDevices } from 'puppeteer-core';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

const argv = process.argv.slice(2);
const url = argv.find((a) => !a.startsWith('--'));
const flag = (f) => argv.includes(f);
const opt = (f) => (argv.includes(f) ? argv[argv.indexOf(f) + 1] : undefined);
const args = ['--no-first-run', '--enable-webgpu-developer-features'];
if (flag('--fallback')) args.push('--enable-unsafe-swiftshader', '--enable-unsafe-webgpu');
const browser = await puppeteer.launch({
  executablePath: process.env.CHROME ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe',
  headless: false,
  pipe: true,
  args,
  userDataDir: opt('--profile') ?? join(tmpdir(), 'engine-test-profile'),
});
const page = (await browser.pages())[0];
if (flag('--mobile')) await page.emulate(KnownDevices['Pixel 5']);
page.on('console', (m) => ['error', 'warn'].includes(m.type()) && console.error(`[page ${m.type()}]`, m.text().slice(0, 500)));
page.on('pageerror', (e) => console.error('[page exception]', e.message));
await page.goto(url);
const timeout = +(opt('--timeout') ?? 900000);
const result = await page.waitForFunction(() => window.__result, { timeout, polling: 500 }).then((h) => h.jsonValue());
if (opt('--shot')) await page.screenshot({ path: opt('--shot'), fullPage: true });
console.log(JSON.stringify(result));
await browser.close();
