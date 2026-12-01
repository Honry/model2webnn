import { readdirSync, readFileSync } from 'node:fs';
import { basename, join } from 'node:path';
import ts from 'typescript';
import { describe, expect, it } from 'vitest';

// The bench pages are plain ES modules without a build step: a syntax error only shows in the browser console, so every page script is parsed here.
describe('bench page scripts', () => {
  const dir = join(__dirname, '..', '..', 'bench', 'raw');
  for (const name of readdirSync(dir).filter((f) => f.endsWith('.js'))) {
    it(`${name} parses`, () => {
      const out = ts.transpileModule(readFileSync(join(dir, name), 'utf8'), { reportDiagnostics: true, fileName: name, compilerOptions: { target: ts.ScriptTarget.ESNext, module: ts.ModuleKind.ESNext } });
      expect((out.diagnostics ?? []).map((d) => ts.flattenDiagnosticMessageText(d.messageText, '\n'))).toEqual([]);
    });
  }
});

// A page script that is syntactically fine can still call a name that does not exist (a ReferenceError that only shows when that code runs: it hit the live view once). The TypeScript checker finds free identifiers
// ("Cannot find name") in plain JS: unresolved imports stay `any`, the browser globals come from lib.dom; only the newest WebNN / float16 names are not in the library and are listed here.
describe('bench page scripts: no undefined names', () => {
  const dir = join(__dirname, '..', '..', 'bench', 'raw');
  const KNOWN_GLOBALS = new Set(['Float16Array', 'MLGraphBuilder', 'MLGraph', 'MLContext', 'MLTensor', 'MLOperand', 'MLTensorDescriptor', 'MLOperandDescriptor']);
  const files = readdirSync(dir).filter((f) => f.endsWith('.js')).map((f) => join(dir, f));
  const program = ts.createProgram(files, { allowJs: true, checkJs: true, noEmit: true, target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext, moduleResolution: ts.ModuleResolutionKind.Bundler,
    lib: ['lib.es2023.d.ts', 'lib.dom.d.ts', 'lib.dom.iterable.d.ts'], skipLibCheck: true, types: [], noResolve: true });
  for (const file of files) {
    it(`${basename(file)} uses only declared names`, () => {
      const source = program.getSourceFile(file) as ts.SourceFile;
      const bad = program.getSemanticDiagnostics(source).filter((d) => [2304, 2552].includes(d.code)).map((d) => {
        const text = ts.flattenDiagnosticMessageText(d.messageText, ' '), name = /name '([^']+)'/.exec(text)?.[1] ?? '';
        return { name, line: source.getLineAndCharacterOfPosition(d.start ?? 0).line + 1, text };
      }).filter((d) => !KNOWN_GLOBALS.has(d.name)).map((d) => `${d.line}: ${d.text}`);
      expect(bad).toEqual([]);
    });
  }
});
