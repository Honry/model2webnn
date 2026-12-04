import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

// The memory hint of the chat page (bench/raw/chat-package.js annotateMaxLengths) with the page option lmHead=input: a package that shares the output table between the decode step and the speculative decoding
// check adds no second copy of it, and the tooltip says so; every other combination keeps its text. Needs the built lib/ (the page imports ../../lib/runtime/index.js): skipped without it.
const root = join(__dirname, '..', '..');
const lib = existsSync(join(root, 'lib', 'runtime', 'index.js'));
const read = (name: string, file: string) => JSON.parse(readFileSync(join(root, 'tests', 'golden', name, file), 'utf8'));
const pkgOf = (name: string) => ({ model: read(name, 'model.json'), plan: read(name, 'plan.json'), manifest: read(name, 'weights/manifest.json') });
const select = () => ({ options: [{ value: '128', dataset: {} as Record<string, string>, title: '' }] });

describe.skipIf(!lib)('annotateMaxLengths: the memory hint with lmHead=input', () => {
  it('speculative decoding adds the second table copy to the tooltip; with lmHead input it says the table is shared; the memory figure follows the runtime numbers', async () => {
    const { annotateMaxLengths } = await import('../../bench/raw/chat-package.js');
    const { expectedMemory } = await import('../../lib/runtime/index.js');
    const pkg = pkgOf('tiny-gemma4-package');
    const tip = (speculative: boolean, lmHead?: 'input' | 'constant') => { const s = select(); annotateMaxLengths(s, pkg, false, speculative, lmHead); return s.options[0]; };
    const off = tip(false), constant = tip(true), constant2 = tip(true, 'constant'), shared = tip(true, 'input'), sharedOff = tip(false, 'input');
    expect(constant.title).toMatch(/second copy of the model's output table/); expect(constant.title).not.toMatch(/shares the one the decode step uses/);
    expect(constant2.title).toBe(constant.title);
    expect(shared.title).toMatch(/no extra copy of the model's output table for speculative decoding: it shares the one the decode step uses \(lmHead=input\)/);
    expect(shared.title).not.toMatch(/second copy/);
    expect(shared.title).toMatch(/speculative decoding: 0 for the output table \(lmHead=input/);   // the technical line
    expect(sharedOff.title).toBe(off.title);   // speculative decoding off: nothing to say about a copy
    const need = (speculative: boolean, lmHead?: 'input') => expectedMemory({ model: pkg.model, plan: pkg.plan, manifest: pkg.manifest, maxLength: 128, speculative, lmHead });
    expect(need(true).speculativeBytes).toBeGreaterThan(0); expect(need(true, 'input').speculativeBytes).toBe(0); expect(need(true, 'input').tableShared).toBe(true);
    expect(need(true).totalBytes - need(true, 'input').totalBytes).toBe(need(true).speculativeBytes);
  });
  it('a Qwen3-like package ignores the option (its runtime has no input graph for the decode lm_head): the tooltip is the old one', async () => {
    const { annotateMaxLengths } = await import('../../bench/raw/chat-package.js');
    const pkg = pkgOf('tiny-package');
    const tip = (lmHead?: 'input') => { const s = select(); annotateMaxLengths(s, pkg, false, true, lmHead); return s.options[0].title; };
    expect(tip('input')).toBe(tip());
    expect(tip()).toMatch(/second copy of the model's output table/);
  });
  it('Qwen3.5 packages share the table too', async () => {
    const { annotateMaxLengths } = await import('../../bench/raw/chat-package.js');
    const s = select();
    annotateMaxLengths(s, pkgOf('tiny-qwen35-package'), false, true, 'input');
    expect(s.options[0].title).toMatch(/shares the one the decode step uses/);
  });
});
