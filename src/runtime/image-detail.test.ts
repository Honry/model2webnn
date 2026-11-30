// bench/raw/image-detail.js: the hints of the image Detail control, with the real numbers of the package presets (the same chooseGrid / budgets as the runtime).
import { describe, expect, it } from 'vitest';
import { detailChipText, detailHints, detailLabel } from '../../bench/raw/image-detail.js';
import { chooseGrid, DETAIL_PATCHES, imageTokenCount, type Grid } from './protocol.js';

// the presets of the Qwen3.5 vision package
const PRESETS: Grid[] = [[16, 16], [24, 24], [32, 32], [16, 24], [24, 16], [24, 32], [32, 24], [16, 32], [32, 16], [24, 36], [36, 24], [18, 32], [32, 18], [24, 42], [42, 24]];
const input = { presets: PRESETS, patch: 16, merge: 2, budgets: DETAIL_PATCHES, choose: chooseGrid as never };

describe('detail hints without a picture', () => {
  const h = detailHints({ ...input, picture: null });
  it('state the largest size each level can give (budget low 256 / auto 576 / high 1024 patches)', () => {
    expect(h.options.low).toContain('up to 64 image tokens');
    expect(h.options.auto).toContain('up to 144 image tokens');
    expect(h.options.high).toContain('up to 256 image tokens');   // 32x32 = 1024 patches is the largest preset within the budget
    expect(h.tokens).toBeNull();
  });
  it('say what each level is for, and keep the technical line last', () => {
    expect(h.options.low).toMatch(/fastest/);
    expect(h.options.low).toMatch(/bad for small text/);
    expect(h.options.high).toMatch(/screenshots, documents and small text/);
    expect(h.options.high).toMatch(/uses more of the context/);
    for (const level of ['low', 'auto', 'high'] as const) {
      const lines = h.options[level].split('\n');
      expect(lines[lines.length - 1]).toBe('Technical: grid of 16x16 px patches, merged 2x2 into tokens; a new grid is compiled on first use (a few seconds).');
    }
  });
  it('the group tooltip gives the typical ranges', () => {
    expect(h.group).toMatch(/resolution of what the model sees/);
    expect(h.group).toContain('Typical: Low up to 64 · Auto up to 144 · High up to 256 tokens.');
  });
});

describe('detail hints for an attached picture', () => {
  const picture = { width: 1920, height: 1080 };   // a landscape screenshot
  const h = detailHints({ ...input, picture });
  it('use the grid the runtime really gives that picture at every level', () => {
    for (const level of ['low', 'auto', 'high'] as const) {
      const grid = chooseGrid(PRESETS, picture.width, picture.height, 16, level);
      expect(h.tokens![level]).toBe(imageTokenCount(grid, 2));
      expect(h.options[level]).toContain(`${grid[0]}x${grid[1]} patches = ${h.tokens![level]} image tokens (${grid[1] * 16}x${grid[0] * 16} px)`);
    }
    expect(h.tokens!.low).toBeLessThan(h.tokens!.auto);
    expect(h.tokens!.auto).toBeLessThan(h.tokens!.high);
  });
  it('a small picture never gets more than its own size', () => {
    const small = detailHints({ ...input, picture: { width: 200, height: 200 } });
    expect(small.tokens!.high).toBe(small.tokens!.low);   // 200x200 px = 156 patches: the smallest preset at every level
    expect(small.options.high).toContain('The picture is small: no more tokens than Auto.');
    expect(h.options.high).not.toContain('The picture is small');
  });
  it('the technical line shows the grid, the group tooltip the three numbers', () => {
    const grid = chooseGrid(PRESETS, picture.width, picture.height, 16, 'high');
    expect(h.options.high).toContain(`Technical: grid of 16x16 px patches (${grid[0]}x${grid[1]}), merged 2x2 into tokens`);
    expect(h.group).toContain(`This picture: Low ${h.tokens!.low} · Auto ${h.tokens!.auto} · High ${h.tokens!.high} tokens.`);
  });
});

describe('chip text', () => {
  it('shows the level and the image tokens', () => {
    expect(detailChipText({ detail: 'high', tokens: 252 })).toBe('High · 252 tokens');
    expect(detailLabel('auto')).toBe('Auto');
  });
});
