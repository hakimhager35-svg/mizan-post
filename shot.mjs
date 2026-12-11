import puppeteer from 'puppeteer-core';
const b = await puppeteer.launch({
  executablePath: process.env.CHROME_PATH || '/usr/bin/google-chrome',
  headless: 'new',
  args: ['--no-sandbox', '--disable-gpu'],
});
const p = await b.newPage();
await p.setViewport({ width: 1280, height: 940, deviceScaleFactor: 1 });
await p.goto('http://127.0.0.1:8777/', { waitUntil: 'networkidle2', timeout: 60000 });
await p.waitForFunction(() => {
  const s = document.getElementById('status');
  return s && s.classList.contains('hidden');
}, { timeout: 90000 }).catch(() => {});
await p.evaluate(() => document.querySelectorAll('[data-example]')[2].click());
await p.waitForFunction(() => !document.getElementById('result').classList.contains('hidden'), { timeout: 60000 }).catch(() => {});
await new Promise((r) => setTimeout(r, 900));
await p.screenshot({ path: '_site/portfolio-shot.png' });
await b.close();
console.log('screenshot written');
