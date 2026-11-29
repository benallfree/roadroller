// Net-size benchmark for model upgrades.
// usage: node tools/bench-upgrades.mjs <benchDir> '<json {name: options}>' [optimizeLevel]
// For every file <benchDir>/<name>.js and every option set, packs with action `eval`
// (the shipped form), measures `zopfli -c` bytes, and verifies the decoder by packing
// with action `return`, evaluating it and comparing with the baseline decoder's output.
import { Packer } from '../index.mjs';
import fs from 'fs';
import path from 'path';
import os from 'os';
import { execFileSync } from 'child_process';

const [benchDir, variantsJson = '{"base":{}}', levelArg = '0'] = process.argv.slice(2);
const level = +levelArg;
const files = (process.env.FILES || 'lasso,omen,night,bjj').split(',');
const variants = JSON.parse(variantsJson);
const tmp = fs.mkdtempSync(path.join(os.tmpdir(), 'rrbench-'));

const zopfliSize = code => {
    const f = path.join(tmp, 'out.js');
    fs.writeFileSync(f, code);
    return execFileSync('zopfli', ['-c', f], { maxBuffer: 1 << 26 }).length;
};

const pack = async (data, action, options) => {
    const packer = new Packer([{ data, type: 'js', action }], { ...options });
    let best;
    if (level > 0) best = (await packer.optimize(level)).best;
    const packed = packer.makeDecoder();
    return { code: packed.firstLine + packed.secondLine, best, options: packer.options };
};

const expected = {};
for (const f of files) {
    const data = fs.readFileSync(path.join(benchDir, `${f}.js`), 'utf8');
    // reference output: baseline decoder, action return
    expected[f] = (0, eval)((await pack(data, 'return', {})).code);
}

console.log(`level ${level}  files ${files.join(',')}`);
for (const [name, opts] of Object.entries(variants)) {
    const row = [name.padEnd(16)];
    for (const f of files) {
        const t0 = Date.now();
        const data = fs.readFileSync(path.join(benchDir, `${f}.js`), 'utf8');
        const { code, options } = await pack(data, 'eval', opts);
        const size = zopfliSize(code);
        // verify using the same (possibly optimized) parameters
        const { sparseSelectors, modelMaxCount, modelRecipBaseCount, precision, recipLearningRate, numAbbreviations, dynamicModels } = options;
        const ret = await (async () => {
            const packer = new Packer([{ data, type: 'js', action: 'return' }],
                { ...opts, sparseSelectors, modelMaxCount, modelRecipBaseCount, precision, recipLearningRate, numAbbreviations, dynamicModels });
            const p = packer.makeDecoder();
            try { return (0, eval)(p.firstLine + p.secondLine); } catch (e) { return `ERR ${e}`; }
        })();
        const ok = ret === expected[f] ? 'ok' : 'FAIL';
        row.push(`${f}:${size} ${ok} ${((Date.now() - t0) / 1000).toFixed(0)}s`);
    }
    console.log(row.join('  '));
}
fs.rmSync(tmp, { recursive: true });
