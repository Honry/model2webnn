// bench/raw/file-kinds.js: which kind an attached file is, how a text file goes into the message, truncation, PDF page ranges, plain refusals.
import { describe, expect, it } from 'vitest';
import { acceptList, composeUserText, fenceBlock, fileKind, formatSize, looksBinary, MAX_PDF_PAGES, parsePageRange, problemText, rejection, truncateToTokens } from '../../bench/raw/file-kinds.js';

describe('file kind', () => {
  it('knows text by extension or MIME', () => {
    for (const name of ['a.txt', 'notes.MD', 'data.csv', 'x.json', 'page.html', 'run.py', 'main.cpp', 'App.java', 'server.log', 'conf.yaml', 'q.sql', 'main.ts']) expect(fileKind(name)).toBe('text');
    expect(fileKind('noext', 'text/plain')).toBe('text');
    expect(fileKind('feed', 'application/json')).toBe('text');
    expect(fileKind('feed', 'application/ld+json')).toBe('text');
  });
  it('knows pictures, PDFs, video and audio', () => {
    expect(fileKind('a.png')).toBe('image'); expect(fileKind('x', 'image/jpeg')).toBe('image'); expect(fileKind('photo.WEBP')).toBe('image');
    expect(fileKind('doc.pdf')).toBe('pdf'); expect(fileKind('x', 'application/pdf')).toBe('pdf');
    expect(fileKind('clip.mp4')).toBe('video'); expect(fileKind('x', 'video/webm')).toBe('video');
    expect(fileKind('song.mp3')).toBe('audio'); expect(fileKind('x', 'audio/wav')).toBe('audio');
  });
  it('an SVG is text (its markup), an unknown file is unknown', () => {
    expect(fileKind('logo.svg', 'image/svg+xml')).toBe('text');
    expect(fileKind('archive.zip')).toBe('unknown');
    expect(fileKind('program.exe', 'application/octet-stream')).toBe('unknown');
  });
  it('the accept list offers pictures only for a model that reads them', () => {
    expect(acceptList({ vision: true })).toMatch(/^image\/\*,\.pdf,\.txt/);
    expect(acceptList({ vision: false })).toMatch(/^\.pdf,\.txt/);
    expect(acceptList({ vision: false })).not.toContain('image/*');
    expect(acceptList({ vision: true })).not.toContain('video/*');
    expect(acceptList({ vision: true, video: true })).toMatch(/video\/\*,\.mp4,\.webm,\.mov/);
  });
});

describe('binary data', () => {
  it('a NUL byte or many control characters is binary, plain and accented text is not', () => {
    expect(looksBinary(new Uint8Array([72, 105, 0, 33]))).toBe(true);
    expect(looksBinary(new Uint8Array(100).fill(2))).toBe(true);
    expect(looksBinary(new TextEncoder().encode('Grüße, café – 你好\n\tindent'))).toBe(false);
    expect(looksBinary(new Uint8Array(0))).toBe(false);
  });
});

describe('the fenced block of a file', () => {
  it('has the file name and a fence with the language of the extension', () => {
    expect(fenceBlock('run.py', 'print(1)\n')).toBe('File: run.py\n```python\nprint(1)\n```');
    expect(fenceBlock('notes.txt', 'hello')).toBe('File: notes.txt\n```\nhello\n```');
  });
  it('the fence is longer than any run of backticks inside the file', () => {
    const block = fenceBlock('doc.md', 'text\n```js\ncode\n```\nmore');
    expect(block.startsWith('File: doc.md\n````markdown\n')).toBe(true);
    expect(block.endsWith('\n````')).toBe(true);
  });
  it('the message is the typed text, then the blocks; a truncated file says so', () => {
    expect(composeUserText('Summarize.', [{ name: 'a.txt', text: 'x' }, { name: 'b.txt', text: 'y', note: 'first 5 of 9 tokens' }]))
      .toBe('Summarize.\n\nFile: a.txt\n```\nx\n```\n\nFile: b.txt\n```\ny\n```\n(first 5 of 9 tokens)');
    expect(composeUserText('Hi', [])).toBe('Hi');
    expect(composeUserText('', [{ name: 'a.txt', text: 'x' }])).toBe('File: a.txt\n```\nx\n```');
  });
});

describe('truncation to a token budget', () => {
  const words = (text: string) => text.split(/\s+/).filter(Boolean).length;   // a stand-in tokenizer: one token per word
  it('keeps everything that fits', () => {
    expect(truncateToTokens('one two three', 5, words)).toEqual({ text: 'one two three', tokens: 3, truncated: false });
  });
  it('cuts to the largest start that fits, not in the middle of a word', () => {
    const r = truncateToTokens('alpha beta gamma delta epsilon', 3, words);
    expect(r.truncated).toBe(true);
    expect(r.tokens).toBeLessThanOrEqual(3);
    expect(r.text).toBe('alpha beta gamma');
  });
  it('a budget of zero leaves nothing', () => {
    expect(truncateToTokens('alpha beta', 0, words)).toEqual({ text: '', tokens: 0, truncated: true });
  });
  it('works for a long text without counting it character by character', () => {
    let calls = 0;
    const r = truncateToTokens('word '.repeat(5000), 100, (t) => { calls++; return words(t); });
    expect(r.tokens).toBeLessThanOrEqual(100);
    expect(calls).toBeLessThan(40);
  });
});

describe('PDF pages', () => {
  it('parses ranges inside the document, at most ten pages', () => {
    expect(parsePageRange('1-3, 5', 8)).toEqual([1, 2, 3, 5]);
    expect(parsePageRange('2', 8)).toEqual([2]);
    expect(parsePageRange('6-20', 8)).toEqual([6, 7, 8]);
    expect(parsePageRange('1-30', 40)).toHaveLength(MAX_PDF_PAGES);
    expect(parsePageRange('3,3,2', 8)).toEqual([3, 2]);
  });
  it('is null for nothing readable or nothing inside the document', () => {
    expect(parsePageRange('', 8)).toBeNull();
    expect(parsePageRange('abc', 8)).toBeNull();
    expect(parsePageRange('5-2', 8)).toBeNull();
    expect(parsePageRange('0', 8)).toBeNull();
    expect(parsePageRange('9', 8)).toBeNull();
  });
});

describe('plain refusals and problems', () => {
  it('video: accepted for a model that reads videos, else a plain no that names the model that can', () => {
    expect(rejection('video', { vision: true, video: true })).toBeNull();
    expect(rejection('video', { vision: true })).toBe('This model cannot read videos yet — Qwen3.5 can.');
    expect(rejection('video', { vision: false })).toBe('This model cannot read videos yet — Qwen3.5 can.');
    expect(rejection('audio', { vision: true })).toBe('This model cannot read audio.');
    expect(rejection('audio', { vision: false })).toBe('This model cannot read audio.');
  });
  it('a picture needs the image tag; text and PDF are fine', () => {
    expect(rejection('image', { vision: false })).toMatch(/cannot read pictures/);
    expect(rejection('image', { vision: true })).toBeNull();
    expect(rejection('text')).toBeNull();
    expect(rejection('pdf')).toBeNull();
    expect(rejection('unknown')).toMatch(/not supported/);
  });
  it('problems name the file and say what to do', () => {
    expect(problemText('too-large', { name: 'big.txt', size: 5 * 1024 * 1024 })).toBe('big.txt is too large (5.0 MB). A text file can be up to 2.0 MB.');
    expect(problemText('binary', { name: 'x.bin' })).toMatch(/binary file/);
    expect(problemText('unreadable', { name: 'x.txt' })).toBe('x.txt could not be read.');
    expect(problemText('pdf-empty', { name: 'a.pdf' })).toBe('a.pdf has no pages.');
    expect(problemText('empty', { name: 'e.txt' })).toBe('e.txt is empty.');
  });
  it('sizes', () => { expect(formatSize(900)).toBe('900 B'); expect(formatSize(2048)).toBe('2 KB'); expect(formatSize(3 * 1024 * 1024)).toBe('3.0 MB'); });
});
