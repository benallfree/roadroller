// Size benchmark for model and output upgrades.
// usage: node tools/bench-upgrades.mjs <benchDir> '<json {name: options}>' [optimizeLevel]
// env: FILES=a,b (default wellfire), ZOPFLI=1 to add a zopfli footnote column, WORKERS=n for -O levels.
// For every file <benchDir>/<name>.js and every option set, packs with action `eval`
// (the shipped form) and reports the raw size of firstLine + secondLine (what the CLI writes).
// It then verifies the decoder: packs again with action `return` and the same
// (possibly optimized) parameters, evaluates it and compares with the baseline
// decoder's output for the same quotes setting (which changes re-escaping).
import { Packer } from '../index.mjs';
import fs from 'fs';
import path from 'path';
import os from 'os';
import { execFileSync } from 'child_process';

const [benchDir, variantsJson = '{"base":{}}', levelArg = '0'] = process.argv.slice(2);
const level = +levelArg;
const files = (process.env.FILES || 'wellfire').split(',');
const variants = JSON.parse(variantsJson);
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'rrbench-'));

const zopfliSize = code => {
    const f = path.join(tmp, 'out.js');
    fs.writeFileSync(f, code);
    return execFileSync('zopfli', ['-c', f], { maxBuffer: 1 << 26 }).length;
};

const PARAMS = ['sparseSelectors', 'modelMaxCount', 'modelRecipBaseCount', 'precision', 'recipLearningRate', 'numAbbreviations', 'dynamicModels', 'mixerContextShift'];
const pick = o => Object.fromEntries(PARAMS.filter(k => o[k] !== undefined).map(k => [k, o[k]]));
const run = (data, action, options) => {
    const p = new Packer([{ data, type: 'js', action }], options).makeDecoder();
    return (0, eval)(p.firstLine + p.secondLine);
};

const expected = {}; // `${file},${quotesBit}` -> output of the baseline decoder
console.log(`level ${level}  files ${files.join(',')}  (raw bytes of firstLine+secondLine, as the CLI writes it)`);
for (const [name, opts] of Object.entries(variants)) {
    const row = [name.padEnd(16)];
    for (const f of files) {
        const t0 = Date.now();
        const data = fs.readFileSync(path.join(benchDir, `${f}.js`), 'utf8');
        const packer = new Packer([{ data, type: 'js', action: 'eval' }], { ...opts });
        // the metric is raw bytes, so every variant optimizes raw bytes (seed 0; batch 1 matches a single thread)
        if (level > 0) await packer.optimize(level, undefined, { objective: 'raw', seed: 0, batch: 1, workers: +(process.env.WORKERS || 1) });
        const packed = packer.makeDecoder();
        const code = packed.firstLine + packed.secondLine;

        const params = pick(packer.options);
        const quotes = params.dynamicModels & 1;
        const key = `${f},${quotes}`;
        if (!(key in expected)) expected[key] = run(data, 'return', { dynamicModels: quotes });
        let ok;
        try {
            ok = run(data, 'return', { ...opts, ...params }) === expected[key] ? 'ok' : 'FAIL';
        } catch (e) {
            ok = `ERR ${e}`;
        }
        const z = process.env.ZOPFLI ? ` z${zopfliSize(code)}` : '';
        row.push(`${f}:${code.length}${z} ${ok} ${((Date.now() - t0) / 1000).toFixed(0)}s`);
        if (level > 0) row.push(JSON.stringify({ ...params, sparseSelectors: undefined }));
    }
    console.log(row.join('  '));
}
fs.rmSync(tmp, { recursive: true });
