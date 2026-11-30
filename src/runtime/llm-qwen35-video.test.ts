import { readFileSync } from 'node:fs';
import { beforeAll, describe, expect, it } from 'vitest';
import { buildPrompt } from './chat.js';
import { Qwen35LLM } from './llm-qwen35.js';
import type { PackageSource } from './package.js';
import { mropePositions, orderedGrids, patchify, ropeTables, ropeTablesMrope, videoPromptText, type Grid, type LayoutSpec } from './protocol.js';
import { installMockBuilder, MockContext, type MockTensor } from './mock-ml.js';
import { videoBudget, videoFramesFor, videoFromPixels, type PreparedVideo } from './vision.js';

// Video input on the committed tiny Qwen3.5 package (patch 8, grid presets 4x4 / 4x6 / 6x4, temporal patch 2, 2 vision blocks; tests/golden/tiny-qwen35-package): the tower runs once per temporal group,
// the rows of every run of <|video_pad|> are replaced by that group's tokens, the MRoPE tables follow the groups, the budget errors are readable. Numbers: python/tests/test_qwen35_video.py.
const root = new URL('../../tests/golden/tiny-qwen35-package/', import.meta.url);
const fsSource: PackageSource = {
  id: 'tiny-qwen35-video',
  text: async (path) => readFileSync(new URL(path, root), 'utf8'),
  bytes: async (path) => { const b = readFileSync(new URL(path, root)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); },
};
const START = 288, END = 289, IMAGE = 290, VIDEO = 291, STAMP = [20, 21, 22];
const f16 = (t: { data: ArrayBufferView }) => new (globalThis as any).Float16Array(t.data.buffer, t.data.byteOffset, t.data.byteLength / 2);

async function loaded(source = fsSource) {
  installMockBuilder();
  const context = new MockContext();
  const llm = await Qwen35LLM.load(source, { context, cache: false, blocksPerGraph: 1, chunkSizes: [16], vision: true });
  return { llm, context, vision: llm.pkg.model.vision! };
}
const frame = (grid: Grid, seed: number) => Float32Array.from({ length: 3 * grid[0] * 8 * grid[1] * 8 }, (_, i) => Math.sin(i * 0.01 * seed) * 0.5);
const videoOf = (frames: number, grid: Grid, vision: any, fps = 2) => videoFromPixels(Array.from({ length: frames }, (_, i) => frame(grid, i + 1)), vision, grid, { fps });
const tokensOf = (video: PreparedVideo) => video.groups.flatMap(() => [...STAMP, START, ...Array(video.tokensPerGroup).fill(VIDEO), END]);
async function run(llm: Qwen35LLM, tokens: number[], videos: PreparedVideo[], maxNewTokens: number, onProgress?: (e: any) => void) {
  const out: number[] = [];
  for await (const token of llm.generate(tokens, { maxNewTokens, stopTokens: [], videos, temperature: 0, onProgress })) out.push(token);
  return out;
}

describe('video input of Qwen3.5 on a validating mock of WebNN', () => {
  beforeAll(() => { if (!(globalThis as any).Float16Array) throw new Error('needs Node 24+'); });

  it('videoFromPixels: temporal groups of two frames (an odd count repeats the last frame), the two frames are the temporal axis, time stamps, budget', async () => {
    const { vision } = await loaded();
    const video = videoOf(5, [4, 4], vision, 2);
    expect(video.groups.length).toBe(3);
    expect(video.timestamps).toEqual([0.25, 1.25, 2]);
    expect([video.tokensPerGroup, video.tokens, video.frames]).toEqual([4, 12, 5]);
    expect(video.groups[0].length).toBe(16 * 384);
    // group 3 = frame 4 twice: what a picture gives; group 1 = frames 0 and 1: not the same as frame 0 twice
    const f = (i: number) => frame([4, 4], i + 1);
    expect(Array.from(video.groups[2] as ArrayLike<number>)).toEqual(Array.from(patchify(f(4), [4, 4], 8, 2, 2) as ArrayLike<number>, (x) => Math.fround(x)).map((x) => Number(new (globalThis as any).Float16Array([x])[0])));
    expect(Array.from(video.groups[0] as ArrayLike<number>)).not.toEqual(Array.from(patchify(f(0), [4, 4], 8, 2, 2) as ArrayLike<number>, (x) => Number(new (globalThis as any).Float16Array([x])[0])));
    expect(videoBudget(5, [4, 6], vision)).toEqual({ groups: 3, tokensPerGroup: 6, tokens: 18, promptTokens: 3 * (6 + 12) });
    expect([videoFramesFor(100, [4, 6], vision), videoFramesFor(18, [4, 6], vision), videoFramesFor(17, [4, 6], vision)]).toEqual([10, 2, 0]);   // 18 tokens per group of two frames
    expect(videoBudget(videoFramesFor(100, [4, 6], vision), [4, 6], vision).promptTokens).toBeLessThanOrEqual(100);
    expect(() => videoFromPixels([], vision, [4, 4], { fps: 2 })).toThrow(/at least one frame/);
    expect(() => videoFromPixels([f(0)], vision, [4, 4], { fps: 0 })).toThrow(/fps/);
    expect(() => videoFromPixels([f(0), f(1)], vision, [4, 4], { fps: 2, frameIndices: [0] })).toThrow(/frame indices/);
  });

  it('the prompt of a video is what the processor writes; Turn.videos puts it in front of the question', async () => {
    const { llm, vision } = await loaded();
    const video = videoOf(3, [4, 4], vision, 2);
    const text = llm.videoPrompt(video), pads = '<|video_pad|>'.repeat(4);
    expect(text).toBe(`<0.2 seconds><|vision_start|>${pads}<|vision_end|><1.0 seconds><|vision_start|>${pads}<|vision_end|>`);
    expect(text).toBe(videoPromptText(vision, video.timestamps, video.grid));
    const format = { first_prefix: '<u>', first_prefix_with_system: '<s><<system>><u>', user_suffix_generation_prompt: '<a>', assistant_suffix: '</a>', next_user_prefix: '<u>', user_suffix_assistant_prefix: '<a>', template_kwargs: {} };
    expect(buildPrompt(format, [{ user: 'what happens?', images: 1, videos: [text] }], undefined, new Date(0), '[IMG]')).toBe(`<u>[IMG]${text}what happens?<a>`);
  });

  it('runs the tower once per temporal group, splices the group tokens into their runs, follows the groups with the MRoPE tables, and decodes with the rope delta', async () => {
    const { llm, context, vision } = await loaded();
    const video = videoOf(4, [4, 4], vision, 2), x = llm as any;
    const tokens = [5, 6, ...tokensOf(video), 7, 8];
    let encoded = 0;
    context.onRead = (tensor: MockTensor, d: any) => {
      if (tensor.shape.length === 3 && tensor.shape[1] === 4 && tensor.shape[2] === 128 && tensor.dataType === 'float16') { d.fill(0.25 * ++encoded); return; }   // the tokens of a group: 0.25 for the first, 0.5 for the second
      d.fill(0); d[7] = 5;   // the logits
    };
    const events: any[] = [];
    const before = context.dispatches.length;
    expect(await run(llm, tokens, [video], 3, (e) => events.push(e))).toEqual([7, 7, 7]);
    expect(encoded).toBe(2);
    const vision0 = context.dispatches.slice(before).filter((d) => 'patches' in d.inputs || 'image_embeds' in d.outputs || 'next_hidden_states' in d.outputs);
    expect(vision0.length).toBe(2 * (1 + 2 + 1));   // per group: HEAD, 2 blocks, MERGER
    expect(events.filter((e) => e.stage === 'video')).toEqual([
      { stage: 'video', message: 'video 1 of 1: group 0 of 2', loaded: 0, total: 2 }, { stage: 'video', message: 'video 1 of 1: group 1 of 2', loaded: 1, total: 2 },
      { stage: 'video', message: 'video 1 of 1: group 2 of 2', loaded: 2, total: 2 }]);
    expect([llm.stats.videoTokens, llm.stats.videoGroups, llm.stats.imageTokens]).toEqual([8, 2, 0]);
    // the prompt (2 + 2 x 8 + 2 = 20 tokens) in chunks of 16: the rows of the chunks
    const n = tokens.length, hiddenWrites = context.writes.filter((w) => w.tensor === x.prefillSets.get(16).act.hidden).map((w) => f16(w));
    expect(hiddenWrites.length).toBe(2);
    const rowOf = (position: number) => { const chunk = position < 16 ? 0 : 1, pad = chunk === 0 ? 0 : 32 - n, row = chunk === 0 ? position : position - 16 + pad; return hiddenWrites[chunk].slice(row * 128, row * 128 + 128); };
    const first = 2 + 3 + 1, second = first + 4 + 1 + 3 + 1;   // positions of the first pad of group 1 and of group 2
    for (let r = 0; r < 4; r++) { expect(Array.from(rowOf(first + r) as ArrayLike<number>).every((v) => v === 0.25)).toBe(true); expect(Array.from(rowOf(second + r) as ArrayLike<number>).every((v) => v === 0.5)).toBe(true); }
    expect(Array.from(rowOf(first - 1) as ArrayLike<number>).every((v) => v === 0.25)).toBe(false);   // the start token is an embedding row
    // MRoPE: the tables of the last chunk are those of the positions of the (expanded) prompt
    const layout = { image_token_id: IMAGE, video_token_id: VIDEO, merge_size: 2 }, grids = orderedGrids(layout, tokens, [], video.groups.map(() => video.grid));
    const { positions, ropeDelta } = mropePositions(layout, tokens, grids);
    const ropes = context.writes.filter((w) => w.tensor === x.prefillSets.get(16).act.ropeCos).map((w) => f16(w));
    const want = ropeTablesMrope(llm.pkg.model as unknown as LayoutSpec & { mrope: { section: number[] } }, positions.map((p) => p.subarray(16 - 0, n)), 16, 16 - (n - 16)).full_attention.cos;
    expect(Array.from(ropes[1] as ArrayLike<number>)).toEqual(Array.from(want as ArrayLike<number>));
    // decode: the rope position of the first decode step is its sequence index + the rope delta
    const decodeCos = context.writes.filter((w) => w.tensor === x.dec.ropeCos).map((w) => f16(w))[0];
    expect(Array.from(decodeCos as ArrayLike<number>)).toEqual(Array.from(ropeTables(llm.pkg.model as unknown as LayoutSpec, [n + ropeDelta], 1, 0).full_attention.cos as ArrayLike<number>));
    expect(ropeDelta).not.toBe(0);
  });

  it('two videos and a picture in one prompt: the runs take the tokens in prompt order', async () => {
    const { llm, context, vision } = await loaded();
    const first = videoOf(2, [4, 4], vision), second = videoOf(4, [4, 6], vision);
    const image = { patches: new (globalThis as any).Float16Array(16 * 384), grid: [4, 4] as Grid, tokens: 4, width: 32, height: 32 };
    const tokens = [5, START, IMAGE, END, ...tokensOf(first), 9, ...tokensOf(second), 10];
    const marks: number[] = [];
    context.onRead = (tensor: MockTensor, d: any) => {
      if (tensor.shape.length === 3 && tensor.shape[2] === 128 && tensor.dataType === 'float16' && tensor.shape[1] !== 1) { marks.push(tensor.shape[1]); d.fill(0.5); return; }
      d.fill(0); d[7] = 5;
    };
    const out: number[] = [];
    for await (const token of llm.generate(tokens, { maxNewTokens: 2, stopTokens: [], images: [image], videos: [first, second], temperature: 0 })) out.push(token);
    expect(out).toEqual([7, 7]);
    expect(marks).toEqual([4, 4, 6, 6]);   // the picture, the one group of the first video, the two groups of the second (6 tokens each)
    expect([llm.stats.imageTokens, llm.stats.videoTokens, llm.stats.videoGroups]).toEqual([4, 4 + 12, 3]);
  });

  it('errors say what is wrong: no tower, a prompt that does not match the groups, a video that does not fit the max length, a package without video tokens', async () => {
    const { llm, vision } = await loaded();
    const video = videoOf(4, [4, 4], vision);
    const oneGroup = [...STAMP, START, VIDEO, VIDEO, VIDEO, VIDEO, END];
    await expect(run(llm, [5, ...oneGroup, 6], [video], 1)).rejects.toThrow(/2 video groups were given but the prompt has 0 image runs and 1 video runs/);   // pads for one group, two groups given
    await expect(run(llm, [5, 6, 7], [video], 1)).rejects.toThrow(/2 video groups were given but the prompt has 0 image runs and 0 video runs/);
    await expect(run(llm, [...tokensOf(video), START, VIDEO, VIDEO, VIDEO, VIDEO, END], [video], 1)).rejects.toThrow(/more runs of video pad tokens than the videos have temporal groups/);
    const long = videoOf(24, [4, 6], vision);   // 12 groups x (3 stamp tokens + start + 6 + end) = 132 tokens: more than the 127 rows of the cache
    await expect(run(llm, [5, ...tokensOf(long), 6], [long], 1)).rejects.toThrow(/12 temporal groups x 6 vision tokens = 72.*fewer frames.*larger max length/);
    // a package compiled before video input (model.json without vision.video_token_id)
    const old: PackageSource = { ...fsSource, text: async (path) => {
      const text = await fsSource.text(path);
      if (path !== 'model.json') return text;
      const model = JSON.parse(text);
      delete model.vision.video_token_id; delete model.vision.video_prompt;
      return JSON.stringify(model);
    } };
    const { llm: legacy, vision: legacyVision } = await loaded(old);
    expect(() => legacy.videoPrompt(video)).toThrow(/m2w refresh-vision/);
    await expect(run(legacy, [5, 6], [video], 1)).rejects.toThrow(/m2w refresh-vision/);
    expect(legacyVision.video_token_id).toBeUndefined();
    // a model loaded without the tower
    installMockBuilder();
    const plain = await Qwen35LLM.load(fsSource, { context: new MockContext(), cache: false, blocksPerGraph: 1, chunkSizes: [16] });
    expect(() => plain.prepareVideo([{ width: 8, height: 8 }], { fps: 2 })).toThrow(/without the image tower/);
    await expect(run(plain, [5, 6], [video], 1)).rejects.toThrow(/without the image tower/);
  });
});
