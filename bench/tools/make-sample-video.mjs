// Writes the small sample clip of the chat page (bench/raw/samples/sample-squares.webm, about 12 s, well under 1 MB): a headless browser opens bench/raw/make-sample-video.html, records the canvas animation with
// MediaRecorder and hands the WebM back (scripts/page-smoke.mjs does the browser work). No ffmpeg, no library. The clip is deterministic in what it shows (a coloured square crossing the picture, a new colour every
// 3 seconds, a counter of the seconds); the encoded bytes can differ a little from run to run.
//
//   node bench/tools/make-sample-video.mjs [seconds=12]
import { spawnSync } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..'), seconds = +(process.argv[2] ?? 12);
const run = spawnSync(process.execPath, ['scripts/page-smoke.mjs', 'bench/raw/make-sample-video.html', '--wait', 'ready', '--timeout', '120', '--eval', `window.makeClip(${seconds})`], { cwd: root, encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 });
const base64 = run.stdout.split('\n').map((line) => line.trim()).find((line) => /^[A-Za-z0-9+/=]{2000,}$/.test(line));
if (!base64) { console.error(run.stdout.slice(0, 500), run.stderr.slice(0, 500)); process.exit(1); }
const bytes = Buffer.from(base64, 'base64'), out = resolve(root, 'bench/raw/samples/sample-squares.webm');
mkdirSync(dirname(out), { recursive: true }); writeFileSync(out, bytes);
console.log(`wrote ${out} (${Math.round(bytes.length / 1024)} KB, ${seconds} s)`);
