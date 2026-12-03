// bench/raw/plain-text.js: the plain-language texts of the chat page.
import { describe, expect, it } from 'vitest';
import { approxWords, deviceWords, packageInfoText, plainError, plainStatus, withTechnical } from '../../bench/raw/plain-text.js';

describe('plainStatus', () => {
  it('says what is going on without runtime words', () => {
    expect(plainStatus('decode step 5/200')).toBe('Generating…');
    expect(plainStatus('decode step 12')).toBe('Generating…');
    expect(plainStatus('prefill chunk 1/3')).toBe('Reading the prompt…');
    expect(plainStatus('prefill')).toBe('Reading the prompt…');
    expect(plainStatus('ready')).toBe('Ready');
    expect(plainStatus('stopping…')).toBe('Stopping…');
    expect(plainStatus('Not loaded')).toBe('Not loaded');
    expect(plainStatus('FAILED: Error: out of memory')).toBe('Something went wrong');
  });
  it('shows a percentage while the model downloads or loads', () => {
    expect(plainStatus('downloading weights 120 / 480 MB')).toBe('Downloading the model… 25%');
    expect(plainStatus('loading weights: layer 19/36')).toBe('Uploading weights… 50%');
  });
  it('groups the preparation steps', () => {
    for (const raw of ['opening the package', 'loading the tokenizer', 'loading tokenizer']) expect(plainStatus(raw)).toBe('Getting ready…');
    for (const raw of ['building graph: decode block', 'build: prefill head', 'state']) expect(plainStatus(raw)).toBe('Compiling the model…');
    expect(plainStatus('loading embedding table (389 MB)')).toBe('Loading the model…');
    expect(plainStatus('build vision 24x16 head')).toBe('Preparing the picture…');
  });
  it('keeps an unknown status as it is', () => {
    expect(plainStatus('something new')).toBe('something new');
    expect(plainStatus('')).toBe('');
  });
});

describe('plainError', () => {
  it('a plain sentence first, the raw text for the details', () => {
    const e = plainError(new Error('prompt has 3000 tokens but max length is 1024'));
    expect(e.summary).toMatch(/too long for the context length/);
    expect(e.detail).toBe('prompt has 3000 tokens but max length is 1024');
  });
  it('tells a memory problem apart from the rest', () => {
    expect(plainError('RangeError: Array buffer allocation failed', { phase: 'load' }).summary).toMatch(/needs more memory/);
    expect(plainError('RangeError: Array buffer allocation failed').summary).toMatch(/ran out of memory/);
    // a build failure must not be called a memory problem
    const build = plainError('Failed to execute build: graph compilation failed', { phase: 'load', memory: true }).summary;
    expect(build).not.toMatch(/needs more memory/); expect(build).toMatch(/could not be loaded/); expect(build).toMatch(/may be too little memory/);
    expect(plainError('compile error', { phase: 'answer', memory: true }).summary).not.toMatch(/ran out of memory/);
    expect(plainError('something odd', { phase: 'load' }).summary).toBe('The model could not be loaded. Try again.');
    expect(plainError('something odd').summary).toBe('The answer could not be written. Try again.');
  });
  it('knows a missing image tower, a failed download and a browser without WebNN', () => {
    expect(plainError(new Error('the image tower is not loaded (this package has none)')).summary).toBe('This model cannot read pictures.');
    expect(plainError(new Error('failed to fetch http://x/weights.bin: 404')).summary).toMatch(/could not be downloaded/);
    expect(plainError(new Error("Cannot read properties of undefined (reading 'createContext') navigator.ml")).summary).toMatch(/WebNN is needed/);
  });
  it('explains a max length that is too small for the prefill chunk', () => {
    expect(plainError(new Error('max length 128 is too small for prefill chunk size 256')).summary).toMatch(/too small for the selected prefill chunk/);
  });
  it('strips the Error: prefix from the detail', () => {
    expect(plainError('FAILED: Error: boom').detail).toBe('boom');
  });
});

describe('small helpers', () => {
  it('a tooltip is the plain sentence, then the exact term', () => {
    expect(withTechnical('Time to the first word.', 'TTFT 1.2 s')).toBe('Time to the first word.\nTechnical: TTFT 1.2 s');
    expect(withTechnical('Time to the first word.')).toBe('Time to the first word.');
  });
  it('a token is about three quarters of a word', () => {
    expect(approxWords(100)).toBe(75);
    expect(approxWords(1024)).toBe(770);
    expect(approxWords(4096)).toBe(3070);
  });
});

describe('the Model files block', () => {
  it('names the device in plain words', () => {
    expect(deviceWords('webnn-ov-npu')).toBe('the NPU');
    expect(deviceWords('webnn-gpu')).toBe('the GPU');
    expect(deviceWords('x86-cpu')).toBe('the CPU');
    expect(deviceWords('something-else')).toBe('something-else');
    expect(deviceWords(undefined)).toBe('this device');
  });
  it('first line: built for the NPU with the compiler version; the raw target and compiler only in the tooltip', () => {
    const info = packageInfoText({ compiler: 'm2w 0.0.1', target: 'webnn-ov-npu' });
    expect(info.first).toBe('Built for the NPU with the m2w compiler (version 0.0.1).');
    expect(info.second).toBe('The settings you can change here (max length, prefill chunks, KV update, ...) are the ones this model was built with.');
    expect(info.tip.split('\n')[1]).toBe('Technical: target webnn-ov-npu, compiler m2w 0.0.1');
    expect(info.first).not.toContain('webnn-ov-npu');
  });
  it('no version known: no empty brackets', () => {
    expect(packageInfoText({ compiler: '', target: 'webnn-ov-npu' }).first).toBe('Built for the NPU with the m2w compiler.');
  });
});
