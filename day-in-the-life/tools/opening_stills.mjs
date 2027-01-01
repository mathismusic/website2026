// Takes the stills index.html shows while the ride loads: its first view, photographed from the page itself. Run it again
// after anything in that view changes.
//
// Run:  npm install --no-save playwright sharp
//       node tools/opening_stills.mjs <address the page is served at>
import { chromium } from 'playwright';
import sharp from 'sharp';

const STILLS = { wide: [1890, 810], tall: [720, 1600] }; // wider and taller than any common screen
const root = new URL('..', import.meta.url).pathname;

const browser = await chromium.launch({ args: ['--use-angle=metal', '--enable-gpu'] });
for (const [name, [width, height]] of Object.entries(STILLS)) {
  const page = await browser.newPage({ viewport: { width, height } });
  await page.goto(`${process.argv[2]}?paused`);
  await page.waitForFunction(() => window.__ready && !document.getElementById('loading'));
  await page.addStyleTag({ content: 'body > :not(canvas) { display: none !important }' });
  await sharp(await page.screenshot()).webp({ quality: 72, effort: 6 }).toFile(`${root}web/assets/opening_${name}.webp`);
  await page.close();
}
await browser.close();
