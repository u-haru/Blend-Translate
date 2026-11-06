// Renders src/icons/icon-{16,32,48,128}.png: "PT" on a plain rounded square.
//   node scripts/icons.mjs
import puppeteer from 'puppeteer-core';

const browser = await puppeteer.launch({ executablePath: process.env.CHROME ?? 'C:/Program Files/Google/Chrome/Application/chrome.exe' });
const page = await browser.newPage();
for (const s of [16, 32, 48, 128]) {
  await page.setViewport({ width: s, height: s });
  await page.setContent(`<body style="margin:0;background:transparent">
    <div style="width:${s}px;height:${s}px;border-radius:${s * 0.2}px;background:#0a84ff;color:#fff;display:flex;align-items:center;justify-content:center;
      font:800 ${Math.round(s * 0.52)}px/1 'Segoe UI',system-ui,sans-serif;letter-spacing:${s >= 32 ? -s * 0.02 : 0}px">PT</div>`);
  await page.screenshot({ path: `src/icons/icon-${s}.png`, omitBackground: true });
}
await browser.close();
