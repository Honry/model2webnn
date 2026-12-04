import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';

// The memory hint of the chat page (bench/raw/chat-package.js annotateMaxLengths) with the page option lmHead (not given = the runtime default input, lmHead=constant opts out): a package that shares the output table between the decode step and the speculative decoding
// check adds no second copy of it, and the tooltip says so; every other combination keeps its text. Needs the built lib/ (the page imports ../../lib/runtime/index.js): skipped without it.
const root = join(__dirname, '..', '..');
const lib = existsSync(join(root, 'lib', 'runtime', 'index.js'));
const read = (name: string, file: string) => JSON.parse(readFileSync(join(root, 'tests', 'golden', name, file), 'utf8'));
const pkgOf = (name: string) => ({ model: read(name, 'model.json'), plan: read(name, 'plan.json'), manifest: read(name, 'weights/manifest.json') });
const select = () => ({ options: [{ value: '128', dataset: {} as Record<string, string>, title: '' }] });

describe.skipIf(!lib)('annotateMaxLengths: the memory hint with the default lmHead (input) and with lmHead=constant', () => {
  it('speculative decoding adds the second table copy to the tooltip only with lmHead=constant; by default (and with lmHead=input) it says the table is shared; the memory figure follows the runtime numbers', async () => {
    const { annotateMaxLengths } = await import('../../bench/raw/chat-package.js');
    const { expectedMemory } = await import('../../lib/runtime/index.js');
    const pkg = pkgOf('tiny-gemma4-package');
    const tip = (speculative: boolean, lmHead?: 'input' | 'constant') => { const s = select(); annotateMaxLengths(s, pkg, false, speculative, lmHead); return s.options[0]; };
    const off = tip(false), byDefault = tip(true), constant = tip(true, 'constant'), shared = tip(true, 'input'), offConstant = tip(false, 'constant');
    expect(constant.title).toMatch(/second copy of the model's output table/); expect(constant.title).not.toMatch(/shares the one the decode step uses/);
    expect(constant.title).toMatch(/the verify pass bakes its own lm_head table/);
    expect(byDefault.title).toMatch(/no extra copy of the model's output table for speculative decoding: it shares the one the decode step uses/);
    expect(byDefault.title).not.toMatch(/second copy of the model's output table/);
    expect(byDefault.title).toBe(shared.title);   // not given = input
    expect(byDefault.dataset.memory).toBe(shared.dataset.memory);
    expect(shared.title).toMatch(/speculative decoding: 0 for the output table \(lmHead input/);   // the technical line
    expect(offConstant.title).toBe(off.title);   // speculative decoding off: nothing to say about a copy
    expect(tip(false, 'input').title).toBe(off.title); expect(tip(false).title).toBe(off.title);
    const need = (speculative: boolean, lmHead?: 'input' | 'constant') => expectedMemory({ model: pkg.model, plan: pkg.plan, manifest: pkg.manifest, maxLength: 128, speculative, lmHead });
    expect(need(true, 'constant').speculativeBytes).toBeGreaterThan(0); expect(need(true).speculativeBytes).toBe(0); expect(need(true).tableShared).toBe(true); expect(need(true, 'input').tableShared).toBe(true);
    expect(need(true, 'constant').tableShared).toBe(false);
    expect(need(true, 'constant').totalBytes - need(true).totalBytes).toBe(need(true, 'constant').speculativeBytes);
  });
  it('a Qwen3-like package keeps its second copy by default and ignores the option (its runtime has no input graph for the decode lm_head): the tooltip is the old one', async () => {
    const { annotateMaxLengths } = await import('../../bench/raw/chat-package.js');
    const pkg = pkgOf('tiny-package');
    const tip = (lmHead?: 'input' | 'constant') => { const s = select(); annotateMaxLengths(s, pkg, false, true, lmHead); return s.options[0].title; };
    expect(tip('input')).toBe(tip()); expect(tip('constant')).toBe(tip());
    expect(tip()).toMatch(/second copy of the model's output table/);
  });
  it('Qwen3.5 packages share the table by default too', async () => {
    const { annotateMaxLengths } = await import('../../bench/raw/chat-package.js');
    const tip = (lmHead?: 'input' | 'constant') => { const s = select(); annotateMaxLengths(s, pkgOf('tiny-qwen35-package'), false, true, lmHead); return s.options[0].title; };
    expect(tip()).toMatch(/shares the one the decode step uses/); expect(tip('input')).toMatch(/shares the one the decode step uses/);
    expect(tip('constant')).toMatch(/second copy of the model's output table/);
  });
});
