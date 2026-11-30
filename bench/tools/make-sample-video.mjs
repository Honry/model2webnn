// Writes a sample clip for the chat page: a headless browser opens bench/raw/make-sample-video.html, records the canvas animation with MediaRecorder and hands the WebM back (scripts/page-smoke.mjs does the browser
// work). No ffmpeg, no library. The clip is deterministic in what it shows (a coloured square crossing the picture, a new colour every `period` seconds, a counter of the seconds; a clip wider than 640 px also gets small
// text labels, so that the Detail level matters); the encoded bytes can differ a little from run to run.
//
//   node bench/tools/make-sample-video.mjs [seconds=12] [width=320] [height=240] [out=bench/raw/samples/sample-squares.webm] [period=3]
//   the committed sample:          node bench/tools/make-sample-video.mjs
//   a larger one, NOT in git:      node bench/tools/make-sample-video.mjs 8 1280 720 bench/raw/samples-local/sample-squares-720p.webm 2     (bench/raw/samples-local/ is git-ignored)
import { spawnSync } from 'node:child_process';
import { mkdirSync, writeFileSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = resolve(dirname(fileURLToPath(import.meta.url)), '..', '..'), [seconds = 12, width = 320, height = 240] = process.argv.slice(2, 5).map(Number);
const out = resolve(root, process.argv[5] ?? 'bench/raw/samples/sample-squares.webm'), period = +(process.argv[6] ?? 3);
const run = spawnSync(process.execPath, ['scripts/page-smoke.mjs', 'bench/raw/make-sample-video.html', '--wait', 'ready', '--timeout', '180', '--eval', `window.makeClip(${seconds}, ${width}, ${height}, ${period})`], { cwd: root, encoding: 'utf8', maxBuffer: 256 * 1024 * 1024 });
const base64 = run.stdout.split('\n').map((line) => line.trim()).find((line) => /^[A-Za-z0-9+/=]{2000,}$/.test(line));
if (!base64) { console.error(run.stdout.slice(0, 500), run.stderr.slice(0, 500)); process.exit(1); }
const bytes = Buffer.from(base64, 'base64');
mkdirSync(dirname(out), { recursive: true }); writeFileSync(out, bytes);
console.log(`wrote ${out} (${Math.round(bytes.length / 1024)} KB, ${seconds} s, ${width}x${height})`);
