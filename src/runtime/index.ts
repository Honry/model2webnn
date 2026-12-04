// model2webnn/runtime: run model packages written by `m2w compile` (python/) with WebNN.
export { LLM, resolveVariant, type LoadOptions, type SessionOptions, type GenerateOptions, type Stats, type StepTiming } from './llm.js';
export { lmHeadInputSupport, type LmHeadMode } from './llm-common.js';
export { Gemma4LLM } from './llm-gemma4.js';
export { Qwen35LLM } from './llm-qwen35.js';
export { loadModel, type Model } from './model.js';
export { NgramIndex, pickVerifyRows, DEFAULT_SPECULATIVE_ROWS, DEFAULT_SPECULATIVE_NGRAM, type SpeculativeOptions, type SpeculativeRerun, type SpeculativeSupport, type SpeculativePrepared, type SpeculativePrepareOptions, type SpeculativeBuildOptions } from './speculative.js';
export { planPrefill, chooseGrid, describeGrid, expandImageTokens, imageTokenCount, videoTimestamps, videoPromptText, formatSeconds, DETAIL_PATCHES, type Detail, type Grid } from './protocol.js';
export { VisionTower, prepareImage, prepareVideo, videoFromPixels, withoutPixels, imageKey, videoKeys, videoBudget, videoFramesFor, VIDEO_GROUP_TEXT_TOKENS, pixelsFromRGBA, type PreparedImage, type PreparedVideo } from './vision.js';
export { buildPrompt, chat, Conversation, countPromptTokens, fillPlaceholders, strftime, tokenizerFromTransformersJs, type ChatOptions, type ConversationOptions, type Tokenizer, type Turn } from './chat.js';
export { CachedSource, DirectorySource, UrlSource, openPackage, sourceFrom, type ModelPackage, type PackageSource, type Progress, type Plan, type UrlSourceOptions, type Variant } from './package.js';
export { buildGraph, loadGraph, parseGraphDoc, type GraphDoc } from './ir-loader.js';
export { FIXED_OVERHEAD_BYTES, deviceWeightBytes, kvRowsFor, kvBytes, expectedMemory, speculativeExtraBytes, formatBytes, looksLikeMemoryError, nextSmallerLength, type MemoryNeed } from './memory.js';
