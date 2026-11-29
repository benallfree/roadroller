// Roadroller: Flattens your JS demo
// Copyright (c) 2021 Kang Seonghoon. See LICENSE.txt for details.

import {
    jsTokens,
    TYPE_WhiteSpace,
    TYPE_MultiLineComment,
    TYPE_SingleLineComment,
    TYPE_LineTerminatorSequence,
    TYPE_IdentifierName,
    TYPE_StringLiteral,
    TYPE_NoSubstitutionTemplate,
    TYPE_TemplateHead,
    TYPE_TemplateTail,
    TYPE_RegularExpressionLiteral,
    TYPE_Invalid,
} from './js-tokens.mjs';

import { estimateDeflatedSize } from './deflate.mjs';

import { getContextItemShift, makeDefaultModelRunner } from './wasm.mjs';

//------------------------------------------------------------------------------

// returns clamp(0, floor(log2(x/y)), 31) where x and y are integers.
// not prone to floating point errors.
const floorLog2 = (x, y = 1) => {
    let n = 0;
    if (x >= y * 65536) y *= 65536, n += 16;
    if (x >= y * 256) y *= 256, n += 8;
    if (x >= y * 16) y *= 16, n += 4;
    if (x >= y * 4) y *= 4, n += 2;
    if (x >= y * 2) n += 1;
    return n;
};

// returns clamp(1, ceil(log2(x/y)), 32) where x and y are integers.
// not prone to floating point errors.
const ceilLog2 = (x, y = 1) => {
    let n = 1;
    if (x > y * 65536) y *= 65536, n += 16;
    if (x > y * 256) y *= 256, n += 8;
    if (x > y * 16) y *= 16, n += 4;
    if (x > y * 4) y *= 4, n += 2;
    if (x > y * 2) n += 1;
    return n;
};

// returns [m, e, m * 10^e] where (m-1) * 10^e < v <= m * 10^e, m < 100 and m mod 10 != 0.
// therefore `${m}e${e}` is an upper bound approximation with ~2 significant digits.
const approximateWithTwoSigDigits = v => {
    if (v <= 0) return [0, 0, 0]; // special case
    let exp = 0;
    let tens = 1;
    while (v >= tens * 100) {
        ++exp;
        tens *= 10;
    }
    let mant = Math.ceil(v / tens);
    if (mant % 10 === 0) { // 60e6 -> 6e7
        mant /= 10;
        ++exp;
        tens *= 10;
    }
    return [mant, exp, mant * tens];
};

// a small seeded PRNG (mulberry32) so that the optimizer is reproducible. returns floats in [0, 1).
const makeRandom = seed => {
    let a = seed | 0;
    return () => {
        a = a + 0x6D2B79F5 | 0;
        let t = Math.imul(a ^ a >>> 15, 1 | a);
        t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
        return ((t ^ t >>> 14) >>> 0) / 4294967296;
    };
};

const utf8Length = s => {
    let n = 0;
    for (let i = 0; i < s.length; ++i) {
        const c = s.charCodeAt(i);
        if (c < 0x80) {
            n += 1;
        } else if (c < 0x800) {
            n += 2;
        } else if ((c & 0xfc00) === 0xd800 && i + 1 < s.length && (s.charCodeAt(i + 1) & 0xfc00) === 0xdc00) {
            n += 4; // surrogate pair
            ++i;
        } else {
            n += 3;
        }
    }
    return n;
};

// the optimizer's objective: lower is better.
const scorePacked = (packed, objective) => {
    if (objective === 'raw') return packed.rawLength();
    if (typeof objective === 'function') return objective(packed);
    return packed.estimateLength();
};

// Node.js 14 doesn't have a global performance object.
const getPerformanceObject = async () => {
    return globalThis.performance || (await import('perf_hooks')).performance;
};

//------------------------------------------------------------------------------

export class ResourcePool {
    constructor() {
        // arrayBuffers.get(size) is an array of ArrayBuffer of given size
        this.arrayBuffers = new Map();
        this.wasmRunners = new Map();
    }

    allocate(parent, size) {
        const available = this.arrayBuffers.get(size);
        let buf;
        if (available) buf = available.pop();
        if (!buf) buf = new ArrayBuffer(size);
        return buf;
    }

    // FinalizationRegistry is also possible, but GC couldn't keep up with the memory usage
    release(buf) {
        let available = this.arrayBuffers.get(buf.byteLength);
        if (!available) {
            available = [];
            this.arrayBuffers.set(buf.byteLength, available);
        }
        available.push(buf);
    }

    wasmDefaultModelRunner(contextItemShift) {
        if (!this.wasmRunners.get(contextItemShift)) {
            this.wasmRunners.set(contextItemShift, makeDefaultModelRunner(contextItemShift));
        }
        return this.wasmRunners.get(contextItemShift);
    }
}

export const ArrayBufferPool = ResourcePool;

const newUintArray = (pool, parent, nbits, length) => {
    if (nbits <= 8) return new Uint8Array(pool ? pool.allocate(parent, length) : length);
    if (nbits <= 16) return new Uint16Array(pool ? pool.allocate(parent, length * 2) : length);
    if (nbits <= 32) return new Uint32Array(pool ? pool.allocate(parent, length * 4) : length);
    throw 'newUintArray: nbits is too large';
};

//------------------------------------------------------------------------------

// this is slightly configurable (ryg_rans equivalent would be 31),
// but we already have too many parameters.
const ANS_BITS = 28;

// roughly based on https://github.com/rygorous/ryg_rans/blob/master/rans_byte.h
export class AnsEncoder {
    constructor({ outBits, precision }) {
        // all input frequencies are assumed to be scaled by 2^precision
        this.precision = precision;

        // the number of output bits, or -(the number of output symbols) if negative
        this.outBits = outBits;

        // the bits and corresponding frequencies to be written.
        // rANS decoder and encoder works in the reverse.
        // therefore we buffer bits and encode them in the reverse,
        // so that the decoder will decode bits in the correct order.
        this.input = [];
    }

    writeBit(bit, predictedFreq) {
        if (bit !== 0 && bit !== 1) {
            throw new Error('AnsEncoder.writeBit: bad bit');
        }
        if (predictedFreq !== ~~predictedFreq ||
            predictedFreq < 0 ||
            predictedFreq >= (1 << this.precision)
        ) {
            throw new Error('AnsEncoder.writeBit: bad predictedFreq');
        }
        if (this.finished) {
            throw new Error('AnsEncoder.writeBit: already finished');
        }
        this.input.push({ bit, predictedFreq });
    }

    finish() {
        if (this.finished) {
            throw new Error('AnsEncoder.writeBit: already finished');
        }
        this.finished = true;

        const outSymbols = this.outBits < 0 ? -this.outBits : 1 << this.outBits;

        let state = 1 << (ANS_BITS - ceilLog2(outSymbols));

        const buf = [];
        const probScale = this.precision + 1;
        const stateShift = ANS_BITS - ceilLog2(outSymbols) - probScale;
        for (const { bit, predictedFreq } of this.input.reverse()) {
            // example: if precision=2, freq={0, 1, 2, 3} map to prob={1/8, 3/8, 5/8, 7/8}.
            // this adjustment is used to avoid the probability of exactly 0 or 1.
            const prob = (predictedFreq << 1) | 1;

            let start, size;
            if (bit) {
                start = 0;
                size = prob;
            } else {
                start = prob;
                size = (1 << probScale) - prob;
            }

            // renormalize
            const maxState = size * outSymbols << stateShift;
            while (state >= maxState) {
                buf.push(state % outSymbols);
                state = (state / outSymbols) | 0;
            }

            // add the bit to the state
            state = ((state / size | 0) << probScale) + state % size + start;
            if (state >= 0x80000000) {
                throw new Error('ANSEncoder.finish: state overflow');
            }
        }

        buf.reverse();
        return { state, buf };
    }
}

export class AnsDecoder {
    constructor({ state, buf }, { outBits, precision }) {
        this.state = state;
        this.buf = buf;
        this.offset = 0;
        this.precision = precision;
        this.outSymbols = outBits < 0 ? -outBits : 1 << outBits;
        this.renormLimit = 1 << (ANS_BITS - ceilLog2(this.outSymbols));
    }

    readBit(predictedFreq) {
        const prob = (predictedFreq << 1) | 1;
        const probScale = this.precision + 1;

        const rem = this.state & ((1 << probScale) - 1);
        const bit = rem < prob ? 1 : 0;

        let start, size;
        if (bit) {
            start = 0;
            size = prob;
        } else {
            start = prob;
            size = (1 << probScale) - prob;
        }

        this.state = size * (this.state >> probScale) + rem - start;

        // renormalize
        while (this.state < this.renormLimit) {
            if (this.offset >= this.buf.length) {
                throw new Error('AnsDecoder.readBit: out of buffer bounds');
            }
            this.state *= this.outSymbols;
            this.state += this.buf[this.offset++] % this.outSymbols;
        }

        return bit;
    }
}

//------------------------------------------------------------------------------

export const DYN_MODEL_QUOTES = 1;
export const DYN_MODEL_WORD = 2;
export const DYN_MODEL_MIXCTX = 4;
export const DYN_MODEL_APM = 8;
const DEFAULT_MIXER_CONTEXT_SHIFT = 5;

export class DirectContextModel {
    constructor({ inBits, contextBits, precision, modelMaxCount, modelRecipBaseCount, arrayBufferPool, resourcePool }) {
        this.inBits = inBits;
        this.contextBits = contextBits;
        this.precision = precision;
        this.modelMaxCount = modelMaxCount;
        this.modelBaseCount = 1 / modelRecipBaseCount;

        this.resourcePool = resourcePool || arrayBufferPool;
        this.predictions = newUintArray(this.resourcePool, this, precision, 1 << contextBits);
        this.counts = newUintArray(this.resourcePool, this, ceilLog2(modelMaxCount + 1), 1 << contextBits);

        if (this.resourcePool) {
            // we need to initialize the array since it may have been already used,
            // but UintXXArray.fill is comparatively slow, less than 5 GB/s even in fastest browsers.
            // we instead use more memory to confirm that each bit of context has been initialized.
            //
            // the final excess element is the maximum mark in use.
            // (this kind of size is not used elsewhere, so we can safely reuse that.)
            // we choose a new mark to mark initialized elements *in this instance*.
            // if the mark reaches 255 we reset the entire array and start over.
            // this scheme effectively reduces the number of fill calls by a factor of 510.
            this.confirmations = newUintArray(this.resourcePool, this, 8, (1 << contextBits) + 1);
            this.mark = this.confirmations[1 << contextBits] + 1;
            if (this.mark === 256) {
                this.mark = 1;
                this.confirmations.fill(0);
            }
            this.confirmations[1 << contextBits] = this.mark;
        } else {
            this.predictions.fill(1 << (precision - 1));
            //this.counts.fill(0); // we don't really need this
        }

        this.bitContext = 1;
    }

    predict(context = 0) {
        context = (context + this.bitContext) & ((1 << this.contextBits) - 1);
        if (this.confirmations && this.confirmations[context] !== this.mark) {
            this.confirmations[context] = this.mark;
            this.predictions[context] = 1 << (this.precision - 1);
            this.counts[context] = 0;
        }
        return this.predictions[context];
    }

    update(actualBit, context = 0) {
        if (actualBit !== 0 && actualBit !== 1) {
            throw new Error('DirectContextModel.update: bad actualBit');
        }

        context = (context + this.bitContext) & ((1 << this.contextBits) - 1);

        if (this.counts[context] < this.modelMaxCount) {
            ++this.counts[context];
        }

        // adjust P = predictions[context] by (actual - P) / (counts[context] + 1 / modelRecipBaseCount).
        // modelRecipBaseCount should be <= M such that 1 / modelRecipBaseCount isn't cancelled out.
        //
        // claim:
        // 1. the entire calculation always stays in the 32-bit signed integer.
        // 2. P always stays in the [0, 2^precision) range.
        //
        // proof:
        // assume that 0 <= P < 2^precision and P is an integer.
        // counts[context] is already updated so counts[context] >= 1.
        //
        // if delta > 0, delta = (2^precision - P) * 2^(29-precision) < 2^29.
        // then P' = P + trunc(delta / (counts[context] + 1 / modelRecipBaseCount)) / 2^(29-precision)
        //        <= P + delta / (1 + 1/M) / 2^(29-precision)
        //         = P + (2^precision - P) * 2^(29-precision) / 2^(29-precision) / (1 + 1/M)
        //         = P (1 + 1/M) / (1 + 1/M) + 2^precision / (1 + 1/M) - P / (1 + 1/M)
        //         = (2^precision - P/M) / (1 + 1/M)
        //         < 2^precision - P/M
        //        <= 2^precision.
        // therefore P' < 2^precision.
        //
        // if delta < 0, delta = -P * 2^(29-precision) > -2^29.
        // then P' = P + trunc(delta / (counts[context] + 1 / modelRecipBaseCount)) / 2^(29-precision)
        //        >= P + delta / (1 + 1/1) / 2^(29-precision)
        //         = P + (-P) / 2
        //         = P/2
        //        >= 0.
        // therefore P' >= 0.
        const delta = ((actualBit << this.precision) - this.predictions[context]) << (29 - this.precision);
        this.predictions[context] += (delta / (this.counts[context] + this.modelBaseCount) | 0) >> (29 - this.precision);

        this.bitContext = (this.bitContext << 1) | actualBit;
    }

    flushByte() {
        this.bitContext = 1;
    }

    release() {
        if (this.resourcePool) {
            if (this.predictions) this.resourcePool.release(this.predictions.buffer);
            if (this.counts) this.resourcePool.release(this.counts.buffer);
            if (this.confirmations) this.resourcePool.release(this.confirmations.buffer);
            this.predictions = null;
            this.counts = null;
            this.confirmations = null;
        }
    }
}

export class SparseContextModel extends DirectContextModel {
    constructor(options) {
        super(options);

        this.selector = options.sparseSelector;
        this.recentBytes = [];
        for (let i = 0; (this.selector >> i) > 0; ++i) {
            this.recentBytes.push(0);
        }
        this.sparseContext = 0;
    }

    predict(context = 0) {
        return super.predict(this.sparseContext + context);
    }

    update(actualBit, context = 0) {
        super.update(actualBit, this.sparseContext + context);
    }

    flushByte(currentByte, inBits) {
        super.flushByte(currentByte, inBits);

        this.recentBytes.unshift(currentByte);
        this.recentBytes.pop();

        let context = 0;
        for (let i = this.recentBytes.length - 1; i >= 0; --i) {
            if (this.selector >> i & 1) {
                // this can result in negative numbers, which should be "fixed" by later bit masking
                context = (context + this.recentBytes[i]) * 997 | 0;
            }
        }
        this.sparseContext = context;
    }
}

export class LogisticMixModel {
    constructor(models, { recipLearningRate, precision }) {
        this.models = models;
        this.precision = precision;
        this.recipLearningRate = recipLearningRate;

        this.mixedProb = 0;
        this.stretchedProbs = [];
        // weights for the current weight set start at this offset (see UpgradedModel)
        this.weightOffset = 0;
        this.weights = [];
        for (let i = 0; i < models.length; ++i) {
            this.stretchedProbs.push(0);
            this.weights.push(0);
        }
    }

    predict(context = 0) {
        let total = 0;
        for (let i = 0; i < this.models.length; ++i) {
            const weight = this.weights[this.weightOffset + i] || 0;
            const prob = this.models[i].predict(context) * 2 + 1;
            const stretchedProb = Math.log(prob / ((2 << this.precision) - prob));
            this.stretchedProbs[i] = stretchedProb;
            total += weight * stretchedProb;
        }

        // since CM is the last model and predictions are not stored,
        // we can just compute the external probability directly.
        this.total = total;
        const mixedProb = ((2 << this.precision) - 1) / (1 + Math.exp(-total));
        this.mixedProb = mixedProb | 1;

        // this adjustment can be combined and elided in the optimized decompressor
        return this.mixedProb >> 1;
    }

    update(actualBit, context = 0) {
        const mixedProb = this.mixedProb / (2 << this.precision);
        for (let i = 0; i < this.models.length; ++i) {
            this.models[i].update(actualBit, context);

            let prob = this.stretchedProbs[i];
            prob = prob / this.recipLearningRate;
            const k = this.weightOffset + i;
            this.weights[k] = (this.weights[k] || 0) + prob * (actualBit - mixedProb);
        }
    }

    flushByte(currentByte, inBits) {
        for (const model of this.models) {
            model.flushByte(currentByte, inBits);
        }
    }

    release() {
        for (const model of this.models) {
            if (model.release) model.release();
        }
    }
}

//------------------------------------------------------------------------------

export class DefaultModel extends LogisticMixModel {
    constructor(options) {
        const { inBits, sparseSelectors, modelQuotes } = options;
        const models = sparseSelectors.map(sparseSelector => {
            return new SparseContextModel({ ...options, sparseSelector });
        });
        super(models, options);

        this.modelQuotes = modelQuotes;
        this.quote = 0;
        this.quotesSeen = new Set();
    }

    predict(context = 0) {
        if (this.quote > 0) context += 129;
        return super.predict(context);
    }

    update(actualBit, context = 0) {
        if (this.quote > 0) context += 129;
        super.update(actualBit, context);
    }

    flushByte(currentByte, inBits) {
        super.flushByte(currentByte, inBits);

        if (this.modelQuotes) {
            if (this.quote && this.quote === currentByte) {
                this.quote = 0;
            } else if (!this.quote && [34, 39, 96].includes(currentByte)) {
                this.quote = currentByte;
                this.quotesSeen.add(currentByte);
            }
        }
    }
}

//------------------------------------------------------------------------------

// DefaultModel plus optional upgrades, selected by dynamicModels bits.
// every operation here mirrors the decoder emitted by Packer.doPack bit for bit.
//
// DYN_MODEL_WORD: an extra context model (placed first) whose context is a hash
//   of the current run of letters (plus @ and `), or nothing outside such a run.
// DYN_MODEL_MIXCTX: the mixer keeps one weight set per (previous byte >> mixerContextShift, default 5).
// DYN_MODEL_APM: an adaptive probability map (17 interpolated buckets over the
//   mixer's stretched output, one row per partial-byte context) averaged with
//   the mixer output. the mixer learns from the final probability.
const APM_RECIP_RATE = 25;
export class UpgradedModel extends DefaultModel {
    constructor(options) {
        const { dynamicModels } = options;
        const wordModel = !!(dynamicModels & DYN_MODEL_WORD);
        super({ ...options, sparseSelectors: wordModel ? [0, ...options.sparseSelectors] : options.sparseSelectors });
        this.wordModel = wordModel;
        this.mixerContext = !!(dynamicModels & DYN_MODEL_MIXCTX);
        this.mixerContextShift = options.mixerContextShift || DEFAULT_MIXER_CONTEXT_SHIFT;
        this.weightShift = ceilLog2(this.models.length);
        this.word = 0;

        this.apm = !!(dynamicModels & DYN_MODEL_APM);
        if (this.apm) {
            // decoder: [...Array(N)].map((δ,μ)=>1/(1+Math.exp(8-μ%17)))
            this.apmTable = [];
            for (let i = 0; i < (17 << options.inBits); ++i) this.apmTable.push(1 / (1 + Math.exp(8 - i % 17)));
            this.apmBitContext = 1;
        }
    }

    predict(context = 0) {
        const prob = super.predict(context);
        if (!this.apm) return prob;

        // decoder (Σ is -total before this):
        //   ξ=Math.min(Math.max(8-Σ,0),15.99),ζ=ν*17+ξ|0,
        //   Σ=~-θ*(1/(1+Math.exp(Σ))+ψ[ζ]+(ψ[ζ+1]-ψ[ζ])*(ξ%=1))/2|1
        const sum = -this.total;
        let x = Math.min(Math.max(8 - sum, 0), 15.99);
        const k = this.apmBitContext * 17 + x | 0;
        x %= 1;
        const t = this.apmTable;
        this.apmIndex = k;
        this.apmFrac = x;
        this.mixedProb = ((2 << this.precision) - 1) * (1 / (1 + Math.exp(sum)) + t[k] + (t[k + 1] - t[k]) * x) / 2 | 1;
        return this.mixedProb >> 1;
    }

    update(actualBit, context = 0) {
        super.update(actualBit, context);
        if (!this.apm) return;

        // decoder: ψ[ζ]+=(β-ψ[ζ])*(1-ξ)/25,ψ[++ζ]+=(β-ψ[ζ])*ξ/25
        const t = this.apmTable, k = this.apmIndex, x = this.apmFrac;
        t[k] += (actualBit - t[k]) * (1 - x) / APM_RECIP_RATE;
        t[k + 1] += (actualBit - t[k + 1]) * x / APM_RECIP_RATE;
        this.apmBitContext = this.apmBitContext * 2 + actualBit;
    }

    flushByte(currentByte, inBits) {
        super.flushByte(currentByte, inBits);

        if (this.wordModel) {
            // decoder: η=ν%32<27&ν>64&&η*997+ν|0
            this.word = currentByte % 32 < 27 && currentByte > 64 ? (this.word * 997 + currentByte) | 0 : 0;
            this.models[0].sparseContext = this.word * 997 | 0;
        }
        if (this.mixerContext) {
            this.weightOffset = currentByte >> this.mixerContextShift << this.weightShift;
        }
        this.apmBitContext = 1;
    }
}

export const hasModelUpgrades = options => !!(options.dynamicModels & ~DYN_MODEL_QUOTES);

//------------------------------------------------------------------------------

export const compressWithModel = (input, model, options) => {
    const { inBits, outBits, precision, preset = [], inputEndsWithByte, calculateByteEntropy } = options;
    const encoder = new AnsEncoder(options);

    if (inputEndsWithByte !== undefined) {
        if (input.length === 0) {
            throw new Error('compressWithModel: inputEndsWithByte given but input is empty');
        }
        if (input[input.length - 1] !== inputEndsWithByte) {
            throw new Error('compressWithModel: input does not agree with inputEndsWithByte');
        }
        for (let offset = 0; offset < input.length - 1; ++offset) {
            if (input[offset] === inputEndsWithByte) {
                throw new Error('compressWithModel: input contains multiple inputEndsWithByte');
            }
        }
    }

    for (let offset = 0; offset < preset.length; ++offset) {
        const code = preset[offset];
        for (let i = inBits - 1; i >= 0; --i) {
            model.predict();
            model.update((code >> i) & 1);
        }
        model.flushByte(code, inBits);
    }

    const byteProbs = [];
    for (let offset = 0; offset < input.length; ++offset) {
        const code = input[offset];
        let byteProb = calculateByteEntropy ? 1 : 0;
        for (let i = inBits - 1; i >= 0; --i) {
            const bit = (code >> i) & 1;
            const prob = model.predict();
            if (byteProb) {
                byteProb *= (bit ? prob : (1 << precision) - prob) * 2 + 1;
            }
            encoder.writeBit(bit, prob);
            model.update(bit);
        }
        model.flushByte(code, inBits);
        if (calculateByteEntropy) {
            byteProbs.push(byteProb);
        }
    }

    if (model.release) model.release();
    const { state, buf } = encoder.finish();

    let byteEntropy;
    if (calculateByteEntropy) {
        byteEntropy = byteProbs.map(prob => (precision + 1) * inBits - Math.log2(prob));
    }

    const bufLengthInBytes = Math.ceil(buf.length * (outBits < 0 ? Math.log2(-outBits) : outBits) / 8);
    const inputLength = inputEndsWithByte === undefined ? input.length : -1; // so that the caller can't rely on this
    return { state, buf, inputLength, bufLengthInBytes, byteEntropy };
};

export const compressWithDefaultModel = (input, options) => {
    // if the model is _exactly_ a DefaultModel and no fancy options are in use,
    // we have a faster implementation using JIT-compiled WebAssembly instances.
    // we only use it when we have a guarantee that the wasm instance can be cached.
    let runDefaultModel;
    const resourcePool = options.resourcePool || options.arrayBufferPool;
    if (
        resourcePool &&
        (options.preset || []).length === 0 &&
        !options.disableWasm &&
        !hasModelUpgrades(options) &&
        !options.calculateByteEntropy &&
        options.sparseSelectors.length <= 64 &&
        options.sparseSelectors.every(sel => sel < 0x8000)
    ) {
        const contextItemShift = getContextItemShift(options);
        const resourcePool = options.resourcePool || options.arrayBufferPool;
        try {
            runDefaultModel = resourcePool.wasmDefaultModelRunner(contextItemShift);
        } catch (e) {
            // WebAssembly is probably not supported, fall back to the pure JS impl
        }
    }

    if (runDefaultModel) {
        const { predictions, quotesSeen } = runDefaultModel(input, options);

        const { inBits, outBits } = options;
        const encoder = new AnsEncoder(options);
        for (let offset = 0, bitOffset = 0; offset < input.length; ++offset) {
            const code = input[offset];
            for (let i = inBits - 1; i >= 0; --i) {
                const bit = (code >> i) & 1;
                const prob = predictions[bitOffset++];
                encoder.writeBit(bit, prob);
            }
        }
        const { state, buf } = encoder.finish();

        const bufLengthInBytes = Math.ceil(buf.length * (outBits < 0 ? Math.log2(-outBits) : outBits) / 8);
        const inputLength = input.length;
        return { state, buf, inputLength, bufLengthInBytes, quotesSeen };
    } else {
        const model = hasModelUpgrades(options) ? new UpgradedModel(options) : new DefaultModel(options);
        const ret = compressWithModel(input, model, options);
        ret.quotesSeen = model.quotesSeen;
        return ret;
    }
};

export const decompressWithModel = ({ state, buf, inputLength }, model, options) => {
    const { inBits, preset = [], inputEndsWithByte } = options;
    const decoder = new AnsDecoder({ state, buf }, options);

    for (let offset = 0; offset < preset.length; ++offset) {
        const code = preset[offset];
        for (let i = inBits - 1; i >= 0; --i) {
            model.predict();
            model.update((code >> i) & 1);
        }
        model.flushByte(code, inBits);
    }

    const reconstructed = [];
    if (inputEndsWithByte !== undefined) {
        let current;
        do {
            current = 0;
            for (let i = inBits - 1; i >= 0; --i) {
                const prob = model.predict();
                const actualBit = decoder.readBit(prob);
                current = (current << 1) | actualBit;
                model.update(actualBit);
            }
            model.flushByte(current, inBits);
            reconstructed.push(current);
        } while (current !== inputEndsWithByte);
    } else {
        for (let offset = 0; offset < inputLength; ++offset) {
            let current = 0;
            for (let i = inBits - 1; i >= 0; --i) {
                const prob = model.predict();
                const actualBit = decoder.readBit(prob);
                current = (current << 1) | actualBit;
                model.update(actualBit);
            }
            model.flushByte(current, inBits);
            reconstructed.push(current);
        }
    }

    if (model.release) model.release();
    return reconstructed;
};

//------------------------------------------------------------------------------

// we do not automatically search beyond 9th order for the simpler decoder code
const AUTO_SELECTOR_LIMIT = 512;

export const defaultSparseSelectors = (numContexts = 12) => {
    numContexts = Math.max(0, Math.min(64, numContexts));

    // this was determined from running a simple search against samples,
    // where selectors are limited to 0..63 for more thorough search.
    // these were most frequent sparse orders and should be a good baseline.
    const selectors = [0, 1, 2, 3, 6, 7, 13, 21, 25, 42, 50, 57].slice(0, numContexts);

    // if more contexts are desired we just add random selectors.
    while (selectors.length < numContexts) {
        const added = Math.random() * AUTO_SELECTOR_LIMIT | 0;
        if (!selectors.includes(added)) selectors.push(added);
    }

    return selectors.sort((a, b) => a - b);
};

//------------------------------------------------------------------------------

const predictionBytesPerContext = options => (options.precision <= 8 ? 1 : options.precision <= 16 ? 2 : 4);
const countBytesPerContext = options => (options.modelMaxCount < 128 ? 1 : options.modelMaxCount < 32768 ? 2 : 4);

// the word model (DYN_MODEL_WORD) adds one more context model
const numModelsFromOptions = options => options.sparseSelectors.length + (options.dynamicModels & DYN_MODEL_WORD ? 1 : 0);

const contextBitsFromMaxMemory = options => {
    const bytesPerContext = predictionBytesPerContext(options) + countBytesPerContext(options);
    let contextBits = floorLog2(options.maxMemoryMB * 1048576, numModelsFromOptions(options) * bytesPerContext);

    // the decoder slightly overallocates the memory (~1%) so a naive calculation can exceed the memory limit;
    // recalculate the actual memory usage and decrease contextBits in that case.
    const [, , actualNumContexts] = approximateWithTwoSigDigits(numModelsFromOptions(options) << contextBits);
    if (actualNumContexts * bytesPerContext > options.maxMemoryMB * 1048576) --contextBits;

    return contextBits;
};

// denseOutput alphabets. a digit d maps to the char code first+d, skipping the codes in `skip`;
// the decoder reverses this with `c-first-(c>skip[0])-(c>skip[1])...`.
// - 93 (denseOutput: true or 93): printable ASCII except ' and \, in a '...' string.
// - 124: every one-byte char except NUL, CR, \ and `, in a `...` template literal.
//   control characters are valid in <script> (NUL and CR are not kept as is).
const DENSE_ALPHABETS = {
    93: { base: 93, first: 32, skip: [39, 92], quote: `'` }, // 32..126
    124: { base: 124, first: 1, skip: [13, 92, 96], quote: '`' }, // 1..127
};
const denseAlphabet = denseOutput =>
    !denseOutput ? null : DENSE_ALPHABETS[denseOutput === true ? 93 : denseOutput] || (() => {
        throw new Error('Packer: denseOutput should be true, 93 or 124');
    })();
// the rANS state has to keep ceil(log2(symbols)) + precision + 1 bits within ANS_BITS
const maxPrecision = options => ANS_BITS - 1 - (denseAlphabet(options.denseOutput) ? 7 : 6);

const denseSymbol = ({ first, skip }) => d => {
    let c = first + d;
    for (const k of skip) if (c >= k) ++c;
    return c;
};

// String.fromCharCode(...array) is short but doesn't work when array.length is "long enough".
// the threshold is implementation-defined, but 2^16 - epsilon seems common.
const TEXT_DECODER_THRESHOLD = 65000;


export class Packer {
    constructor(inputs, options = {}) {
        this.options = {
            sparseSelectors: options.sparseSelectors ? options.sparseSelectors.slice() : defaultSparseSelectors(),
            maxMemoryMB: options.maxMemoryMB || 150,
            precision: options.precision || 16,
            modelMaxCount: options.modelMaxCount || 5,
            modelRecipBaseCount: options.modelRecipBaseCount || 20,
            recipLearningRate: options.recipLearningRate || Math.max(1, 500),
            contextBits: options.contextBits,
            resourcePool: options.resourcePool || options.arrayBufferPool || new ResourcePool(),
            numAbbreviations: typeof options.numAbbreviations === 'number' ? options.numAbbreviations : 64,
            dynamicModels: options.dynamicModels,
            allowFreeVars: options.allowFreeVars,
            disableWasm: options.disableWasm,
            denseOutput: options.denseOutput,
            mixerContextShift: options.mixerContextShift,
        };

        this.inputs = inputs.map(({ data, type, action }) => ({ data, type, action })); // for worker threads
        this.inputsByType = {};
        this.evalInput = null;
        for (let i = 0; i < inputs.length; ++i) {
            const { data, type, action } = inputs[i];
            const input = { data, type, action };
            if (!['js', 'glsl', 'html', 'text', 'binary'].includes(type)) {
                throw new Error('Packer: unknown input type');
            }
            if (!['eval', 'json', 'string', 'write', 'console', 'return', 'array', 'u8array', 'base64'].includes(action)) {
                throw new Error('Packer: unknown input action');
            }
            if (typeof data === 'string' && type === 'binary') {
                throw new Error('Packer: binary input should have an array-like data');
            }
            if (typeof data !== 'string' && type !== 'binary') {
                throw new Error('Packer: non-binary input should have a string data');
            }
            if (!['js', 'text'].includes(type) && ['eval', 'json'].includes(action)) {
                throw new Error('Packer: eval or json actions can be used only with js inputs');
            }
            if (type === 'binary' && ['string', 'write', 'console'].includes(action)) {
                throw new Error('Packer: binary inputs cannot use string or write action');
            }
            this.inputsByType[type] = this.inputsByType[type] || [];
            this.inputsByType[type].push(input);
            if (action === 'eval') {
                if (this.evalInput) {
                    throw new Error('Packer: there can be at most one input with eval action');
                }
                this.evalInput = input;
            }
        }

        // TODO
        if (inputs.length !== 1 || !['js', 'text'].includes(inputs[0].type) || !['eval', 'write', 'console', 'return'].includes(inputs[0].action)) {
            throw new Error('Packer: this version of Roadroller supports exactly one JS or text input, please stay tuned for more!');
        }

        if (this.options.dynamicModels === undefined) {
            this.options.dynamicModels = inputs[0].type === 'js' ? DYN_MODEL_QUOTES : 0;
        }
    }

    get memoryUsageMB() {
        const contextBits = this.options.contextBits || contextBitsFromMaxMemory(this.options);
        const [, , numContexts] = approximateWithTwoSigDigits(numModelsFromOptions(this.options) << contextBits);
        const bytesPerContext = predictionBytesPerContext(this.options) + countBytesPerContext(this.options);
        return numContexts * bytesPerContext / 1048576;
    }

    static prepareText(inputs) {
        let text = inputs.map(input => input.data).join('');
        if (text.length >= TEXT_DECODER_THRESHOLD || text.match(/[\u0100-\uffff]/)) {
            return { utf8: true, text: unescape(encodeURIComponent(text)) };
        } else {
            return { utf8: false, text };
        }
    }

    static prepareJs(inputs, { dynamicModels, numAbbreviations }) {
        const modelQuotes = dynamicModels & DYN_MODEL_QUOTES;

        // we strongly avoid a token like 'this\'one' because the context model doesn't
        // know about escapes and anything after that would be suboptimally compressed.
        // we can't still avoid something like `foo${`bar`}quux`, where `bar` would be
        // suboptimally compressed, but at least we will return to the normal state at the end.
        const reescape = (s, pattern) => {
            if (modelQuotes) {
                return s.replace(
                    new RegExp(`\\\\?(${pattern})|\\\\.`, 'g'),
                    (m, q) => q ? '\\x' + q.charCodeAt(0).toString(16).padStart(2, '0') : m);
            } else {
                return s;
            }
        };

        const identFreqs = new Map();
        const inputTokens = [];
        for (const input of inputs) {
            const tokens = [];

            for (const token of jsTokens(input.data)) {
                if (token.closed === false) {
                    throw new Error('Packer: invalid JS code in the input');
                }

                switch (token.type) {
                    case TYPE_WhiteSpace:
                    case TYPE_MultiLineComment:
                    case TYPE_SingleLineComment:
                        continue;

                    case TYPE_LineTerminatorSequence:
                        if ((tokens[tokens.length - 1] || {}).type === TYPE_LineTerminatorSequence) continue;
                        token.value = '\n'; // normalize to the same terminator
                        break;

                    case TYPE_IdentifierName:
                        if (token.value.length > 1) {
                            identFreqs.set(token.value, (identFreqs.get(token.value) || 0) + 1);
                        }
                        break;

                    case TYPE_StringLiteral:
                    case TYPE_NoSubstitutionTemplate:
                        token.value = token.value[0] + reescape(token.value.slice(1, -1), token.value[0]) + token.value[0];
                        break;

                    case TYPE_TemplateHead:
                        token.value = '`' + reescape(token.value.slice(1), '`');
                        break;

                    case TYPE_TemplateTail:
                        token.value = reescape(token.value.slice(0, -1), '`') + '`';
                        break;

                    case TYPE_RegularExpressionLiteral:
                        token.value = reescape(token.value, '[\'"`]');
                        break;

                    case TYPE_Invalid:
                        throw new Error('Packer: invalid JS code in the input');
                }

                token.value = token.value
                    // \n, \r, \r\n all reads as \n in JS, so there is no reason not to normalize them
                    .replace(/\r\n?/g, '\n')
                    // identifiers in addition to string literals can be escaped in JS code.
                    // those characters can't appear anywhere else, so this doesn't alter the validity.
                    .replace(/[^\n\x20-\x7f]/g, m => '\\u' + m.charCodeAt(0).toString(16).padStart(4, '0'));

                tokens.push(token);
            }

            if ((tokens[tokens.length - 1] || {}).type === TYPE_LineTerminatorSequence) tokens.pop();
            inputTokens.push(tokens);
        }

        const unseenChars = new Set();
        for (let i = 0; i < 128; ++i) {
            // even though there might be no whitespace in the tokens,
            // we may have to need some space between two namelike tokens later.
            if (i !== 32 && !(modelQuotes && [34, 39, 96].includes(i))) unseenChars.add(String.fromCharCode(i));
        }
        for (const tokens of inputTokens) {
            for (const token of tokens) {
                for (const ch of token.value) unseenChars.delete(ch);
            }
        }
        const usableChars = [...unseenChars].sort();

        // replace "common" enough identifiers & reserved words with unused characters.
        //
        // "commonness" is determined by a heuristic score and not by an output length,
        // since the compressor does perform a sort of deduplication via its context modelling
        // and it's hard to calculate the actual compressed size beforehand.
        // therefore this should be rather thought as reducing the burden of context models.
        // (this is also why the full deduplication actually performs worse than no deduplication.)
        let commonIdents = [...identFreqs.entries()]
            .map(([ident, freq]) => [ident, ident.length * (freq - 1)])
            .filter(([, score]) => score > 0)
            .sort(([, a], [, b]) => b - a)
            .slice(0, usableChars.length)
            .map(([ident], i) => [ident, usableChars[i]]);
        const maxAbbreviations = commonIdents.length;
        commonIdents = commonIdents.slice(0, numAbbreviations);
        const identAbbrs = new Map(commonIdents);

        // construct the combined code with abbreviations replaced, inserting a whitespace as needed
        let output = '';
        let prevToken;
        const NEED_SPACE_BEFORE = 1, NEED_SPACE_AFTER = 2;
        const needSpace = {};
        let consecutiveAbbrs = new Set(); // a set of two abbreviated chars appearing in a row
        for (const tokens of inputTokens) {
            for (const token of tokens) {
                /*
                if (token.value.match(/\$ROADROLLER.*\$/)) {
                    // $ROADROLLERnn$ gets replaced with the input nn
                }
                */

                if (token.type === TYPE_IdentifierName) {
                    token.abbr = identAbbrs.get(token.value);
                }

                // insert a space if needed
                if (prevToken && (
                    // - `ident1 ident2` vs. `ident1ident2`
                    // - `ident1 234` vs. `ident1234` (but e.g. `case.123` is okay)
                    (prevToken.type === TYPE_IdentifierName && token.value.match(/^[\w$\\]/)) ||
                    // - `a / /.../` vs. `a //.../`
                    // - `/.../ in b` vs. `/.../in b`; also applies to other names or number literals
                    //   starting with digits, but only `in` and `instanceof` are possible in the valid JS.
                    // - `a + + b` vs. `a ++ b`
                    // - `a - - b` vs. `a -- b`
                    // - short HTML comments only recognized in web browsers:
                    //   - `a < ! --b` vs. `a <!--b`
                    //   - `a-- > b` vs. `a-->b`
                    (prevToken.value + ' ' + token.value).match(/^\/ \/|\/ in(?:stanceof)?$|^(?:\+ \+|- -|! --|-- >)$/)
                )) {
                    if (prevToken.abbr) {
                        if (token.abbr) {
                            // either one of prevToken or token should have a space in the abbreviation;
                            // we resolve which one to put a space later
                            consecutiveAbbrs.add(prevToken.abbr + token.abbr);
                        } else {
                            needSpace[prevToken.abbr] |= NEED_SPACE_AFTER;
                        }
                    } else if (token.abbr) {
                        needSpace[token.abbr] |= NEED_SPACE_BEFORE;
                    } else {
                        output += ' ';
                    }
                }

                output += token.abbr || token.value;
                prevToken = token;
            }
        }

        // resolve consecutive abbrs, by putting the minimal number of additional spaces to them.
        // this is actually a hard problem, corresponding to finding 2-coloring of given bipartite graph
        // with the biggest difference in partition sizes, which is a set cover problem in disguise.
        // we use a greedy approximation algorithm that chooses the abbr with the most covering every time.
        while (true) {
            consecutiveAbbrs = new Set([...consecutiveAbbrs].filter(abbrs => {
                return !(needSpace[abbrs[0]] & NEED_SPACE_AFTER) && !(needSpace[abbrs[1]] & NEED_SPACE_BEFORE);
            }));
            if (consecutiveAbbrs.size === 0) break;

            const covers = new Map();
            for (const abbrs of consecutiveAbbrs) {
                const left = (abbrs.charCodeAt(0) << 1);
                const right = (abbrs.charCodeAt(1) << 1) | 1;
                covers.set(left, (covers.get(left) || 0) + 1);
                covers.set(right, (covers.get(right) || 0) + 1);
            }
            const [[best]] = [...covers.entries()].sort(([a,na], [b,nb]) => (nb - na) || (a - b));
            needSpace[String.fromCharCode(best >> 1)] |= best & 1 ? NEED_SPACE_BEFORE : NEED_SPACE_AFTER;
        }

        let replacements = '';
        for (const [ident, abbr] of commonIdents) {
            if (needSpace[abbr] & NEED_SPACE_BEFORE) replacements += ' ';
            replacements += ident;
            if (needSpace[abbr] & NEED_SPACE_AFTER) replacements += ' ';
            replacements += abbr;
        }
        return { abbrs: commonIdents, code: replacements + output, maxAbbreviations };
    }

    static doPack(preparedText, preparedJs, mainInputAction, options) {
        // TODO if we are to have multiple inputs they have to be splitted
        const combinedInput = [...preparedText.text, ...preparedJs.code].map(c => c.charCodeAt(0));

        const inBits = combinedInput.every(c => c <= 0x7f) ? 7 : 8;
        // denseOutput: base-93 symbols, i.e. printable ASCII except ' and \ (see DENSE_* below),
        // for when the raw size matters more than the size after DEFLATE.
        const alphabet = denseAlphabet(options.denseOutput);
        const dense = !!alphabet;
        const denseBase = dense ? alphabet.base : 0;
        const outBits = dense ? -denseBase : 6;
        if (options.precision > maxPrecision(options)) {
            throw new Error(`Packer: precision can be at most ${maxPrecision(options)} with this output`);
        }
        // TODO again, this should be controlled dynamically
        const modelQuotes = !!(options.dynamicModels & DYN_MODEL_QUOTES);

        const {
            sparseSelectors, precision, modelMaxCount, modelRecipBaseCount,
            recipLearningRate, allowFreeVars,
        } = options;
        const contextBits = options.contextBits || contextBitsFromMaxMemory(options);

        const compressOptions = { ...options, inBits, outBits, modelQuotes, contextBits };
        const { buf, state, inputLength, bufLengthInBytes, quotesSeen } = compressWithDefaultModel(combinedInput, compressOptions);

        const wordModel = !!(options.dynamicModels & DYN_MODEL_WORD);
        const mixerContext = !!(options.dynamicModels & DYN_MODEL_MIXCTX);
        const apm = !!(options.dynamicModels & DYN_MODEL_APM);
        const numModels = numModelsFromOptions(options);
        // mixer weight index, see UpgradedModel
        const weightShift = ceilLog2(numModels);
        const mixerContextShift = options.mixerContextShift || DEFAULT_MIXER_CONTEXT_SHIFT;
        const weightIndex = mixerContext ?
            (mixerContextShift ? `ο[λ-1]>>${mixerContextShift}<<${weightShift}|μ` : `ο[λ-1]<<${weightShift}|μ`) :
            `μ`;
        const predictionBits = 8 * predictionBytesPerContext(compressOptions);
        const countBits = 8 * countBytesPerContext(compressOptions);

        const selectors = wordModel ? [[]] : [];
        for (const selector of sparseSelectors) {
            const bits = [];
            for (let j = 0; (1 << j) <= selector; ++j) {
                if (selector >> j & 1) bits.push(j + 1);
            }
            selectors.push(bits.reverse());
        }
        const singleDigitSelectors = sparseSelectors.every(sel => sel < 512);
        const quotes = [...quotesSeen].sort((a, b) => a - b);

        // the shortest of the exact decimal (e.g. `.05`) and `1/n`; both parse to the same double as 1/n
        const modelBaseCountDecimal = String(1 / modelRecipBaseCount).replace(/^0\./, '.');
        const modelBaseCount = modelRecipBaseCount === 1 ? '1' :
            modelBaseCountDecimal.length <= `1/${modelRecipBaseCount}`.length ? modelBaseCountDecimal : `1/${modelRecipBaseCount}`;

        // JS allows \0 but <script> replace it with U+FFFE,
        // so we are fine to use it with eval but not outside.
        const charEscapesInTemplate = {
            // <script> replaces \0 with U+FFFE, so it has to be escaped.
            // but JS itself allows \0 so we don't need additional escapes for eval.
            '\0': '\\0',
            // any \r in template literals is replaced with \n.
            '\r': '\\r',
            '\\': '\\\\',
            '`': '\\`',
        };
        const charEscapesInCharClass = {
            '\0': '\\0',
            '\r': '\\r',
            '\n': '\\n',
            '\\': '\\\\',
            ']': '\\]',
        };
        const escapeCharInTemplate = c => charEscapesInTemplate[c] || c;
        const escapeCharInCharClass = c => charEscapesInCharClass[c] || c;

        const makeCharClass = (set, toggle) => {
            const ranges = [];
            let runStart = -1;
            for (let i = 0; i <= (1 << inBits); ++i) {
                if (i < (1 << inBits) && set.has(i) === toggle) {
                    if (runStart < 0) runStart = i;
                } else if (runStart >= 0) {
                    const runEnd = i - 1;
                    let range = escapeCharInCharClass(String.fromCharCode(runStart));
                    if (runStart + 1 < runEnd) range += '-';
                    if (runStart < runEnd) range += escapeCharInCharClass(String.fromCharCode(runEnd));
                    ranges.push(range);
                    runStart = -1;
                }
            }

            // make sure that the first range doesn't start with ^
            if (ranges.length > 0 && ranges[0][0] === '^') {
                if (ranges.length > 1) {
                    ranges.push(ranges.unshift());
                } else {
                    ranges[0] = '\\' + ranges[0];
                }
            }
            return (toggle ? '' : '^') + ranges.join('');
        };

        // the decoder consists of three loops and its code order doesn't match
        // with the execution order, which is denoted with the preceding number.
        // for the easier manipulation of variables, every variable is named
        // in green alphabet and only replaced with the actual names at the end.

        // a large JS input (always in ASCII) is appended to the string σ while decoding,
        // because the spread in `String.fromCharCode(...ο)` can overflow the stack.
        // the freeVars mode keeps the old way, so that no big array is left in the global scope.
        const buildString = !options.allowFreeVars && !!preparedJs.code && inputLength >= TEXT_DECODER_THRESHOLD;
        const stringifiedInput = utf8 =>
            // if the input length crosses the threshold, the input is either forced to be encoded in UTF-8
            // or (in the case of JS inputs) always in ASCII, so each byte can be converted separately.
            utf8 ? `new TextDecoder().decode(new Uint8Array(ο))` :
            buildString ? `σ` :
            inputLength >= TEXT_DECODER_THRESHOLD ? `ο.map(δ=>String.fromCharCode(δ)).join\`\`` :
                `String.fromCharCode(...ο)`;

        const pow2 = n => {
            if (n < 10 || n > precision + 10) return '' + (1 << n);
            // make use of θ = 2^(precision+1) as much as possible
            n -= precision + 1;
            if (n < 0) return `θ/${1 << -n}`;
            if (n > 0) return `θ*${1 << n}`;
            return 'θ';
        };

        // only keep two significant digits, rounding up
        const [contextMant, contextExp] = approximateWithTwoSigDigits(numModels << contextBits);
        const contextSize = `${contextMant}e${contextExp}`;

        // 0. first line
        // ι: compressed data, where lowest 6 bits are used and higher bits are chosen to avoid escape sequences.
        // this should be isolated from other code for the best DEFLATE result.
        const sixBit = c => c === 0x1c || c === 0x3f ? c : c | 0x40;
        const outSymbols = dense ? denseBase : 1 << outBits;
        const encodeSymbol = dense ? denseSymbol(alphabet) : sixBit;
        // the first few bits are the initial state, loaded immediately at the beginning.
        const stateBytes = [];
        let st = state;
        while (st > 0) {
            stateBytes.unshift(st % outSymbols);
            st = Math.floor(st / outSymbols);
        }
        let data = String.fromCharCode(...stateBytes.map(encodeSymbol));
        const CHUNK_SIZE = 8192;
        for (let i = 0; i < buf.length; i += CHUNK_SIZE) {
            data += String.fromCharCode(...buf.slice(i, i + CHUNK_SIZE).map(encodeSymbol));
        }
        if (dense) {
            // no substitutions in template literals
            if (alphabet.quote === '`') data = data.replace(/\$(?=\{)/g, '\\$');
            // keep `</script` and `<!--` out of the page (the literal undoes this)
            data = data.replace(/<(?=[\/!])/g, '\\x3c');
        }
        // the data literal is a default parameter of the decoder (see the end), so it only has to
        // be a valid literal; nothing is nested in another string.
        const quote = dense ? alphabet.quote : `'`;
        let firstLine = `ι=${quote}${data}${quote}`;

        // 1. initialize some variables
        // the exact position of initialization depends on the options.
        //
        // θ: common scaling factor
        // π: predictions
        // κ: counts
        // φ: per-model records (see step 8)
        const secondLineInit = [
            [`θ`, `1<<${precision + 1}`],
            // predictions are stored minus 2^(precision-1) in a signed array, so that no fill is needed
            [`π`, `new Int${predictionBits}Array(${contextSize})`],
            // counts never exceed modelMaxCount, so the signed array (one byte shorter) is used when it fits
            [`κ`, `new ${modelMaxCount < 2 ** (countBits - 1) ? 'I' : 'Ui'}nt${countBits}Array(${contextSize})`],
            [`φ`, `π`],
        ];
        if (mixerContext) {
            // ω: mixer weights, one set per previous byte >> mixerContextShift (see UpgradedModel).
            // without the mixer context the weights are kept in φ instead.
            secondLineInit.push([`ω`, `Array(${(1 << Math.max(0, inBits - mixerContextShift)) << weightShift}).fill(0)`]);
        }
        if (apm) {
            // ψ: APM table, see UpgradedModel
            secondLineInit.push([`ψ`, `[...Array(${17 << inBits})].map((δ,μ)=>1/(1+Math.exp(8-μ%17)))`]);
        }
        // whether the context 0 is never used, see step 8.
        // (the word model hashes η instead of the last bytes, so its contexts can be anything)
        const firstPassIsNumeric = !wordModel && selectors[0].length === 0 && (1 << contextBits) > (1 << inBits) + 129;
        if (!options.allowFreeVars) {
            // see step 2 for the description.
            // χ is not initialized: an undefined χ is falsy just like 0.
            // τ is not initialized either, see step 5 (except for dense outputs).
            secondLineInit.unshift([`ο`, `[]`]);
            secondLineInit.push([`ρ`, `0`], [`λ`, `0`]);
            if (dense) secondLineInit.push([`τ`, `0`]);
            if (buildString) {
                // σ: decoded data as a string
                secondLineInit.push([`σ`, `''`]);
            }
            if (wordModel) {
                // η has to be 0 at first: an undefined η would make the very first context hash NaN
                secondLineInit.push([`η`, `0`]);
            }
        }

        // 10a. expansion of abbreviations after everything is decoded (the statements following the main loop)
        //
        // the input is `<replacement><abbr>...<replacement><abbr><code>`:
        // split at the first abbreviation, take the replacement out and join the rest with it.
        // this destructuring works in strict mode (the decoder is an arrow function), unlike `with`.
        // it also clobbers π, so the GC can free it.
        // the working string is σ if already there, otherwise κ.
        const hasAbbrs = !!preparedJs.code && preparedJs.abbrs.length > 0;
        const abbrWorkVar = buildString ? `σ` : `κ`;
        let abbrLoop = '';
        if (hasAbbrs) {
            const w = abbrWorkVar;
            const init = buildString ? `` : `κ=${stringifiedInput()}`;
            const expand = sep => `[π,...ν]=${w}.split${sep},${w}=ν.join(π)`;

            // one statement per abbreviation, splitting at a constant
            let unrolled = init ? `${init};` : ``;
            for (const [, abbr] of preparedJs.abbrs) {
                unrolled += expand(`\`${escapeCharInTemplate(abbr)}\``) + ';';
            }

            // a loop finding the next abbreviation with a character class;
            // the shorter character class is preferred
            const abbrCharSet = new Set(preparedJs.abbrs.map(([, abbr]) => abbr.charCodeAt(0)));
            const abbrCharClass1 = makeCharClass(abbrCharSet, true);
            const abbrCharClass2 = makeCharClass(abbrCharSet, false);
            const abbrCharClass = (abbrCharClass2.length < abbrCharClass1.length ? abbrCharClass2 : abbrCharClass1);
            const looped = `for(${init};π=/[${abbrCharClass}]/.exec(${w});)${expand('(π)')};`;

            abbrLoop = unrolled.length < looped.length ? unrolled : looped;
        }

        // 9. code to be executed after reading one byte
        //
        // ν is now the decoded byte plus additional topmost 1 bit.
        // the byte is always written to ο; ν is updated only if the byte is used later.
        const storeByte = keep => `ο[λ++]=ν-${keep ? '=' : ''}${1 << inBits}`;
        // χ is updated according to ν:
        // if we are in a string we either keep χ or reset to 0 if χ appeared again.
        // otherwise we set χ to ν if ν is one of opening quotes.
        // (we only process quotes that actually have appeared in the input)
        const quoteByCode = `,χ=χ?ν-χ&&χ:${quotes.map(q => `ν==${q}`).join('|')}&&ν`;
        // η: hash of the current run of letters (or false), see UpgradedModel
        const wordUpdate = wordModel ? `,η=ν%32<27&ν>64&&η*997+ν|0` : ``;
        let afterByte;
        let abbrsExpandedOnline = false;
        if (!buildString) {
            afterByte = storeByte(quotes.length > 0 || wordModel) + (quotes.length > 0 ? quoteByCode : ``);
        } else {
            // the decoded character is also appended to the string σ.
            // there are several ways to do so, and the shortest combination is used.

            // the same update of χ with the decoded character γ:
            // χ is then the array from `exec` (as good as the quote itself in `γ!=χ`), null or false.
            const quoteChars = quotes.map(q => String.fromCharCode(q)).join('');
            const quoteByChar = `,χ=χ?γ!=χ&&χ:/${quotes.length > 1 ? `[${quoteChars}]` : quoteChars}/.exec(γ)`;

            // abbreviations can be expanded while decoding instead of at the end.
            // an abbreviation seen for the first time is the end of its replacement, which is
            // everything decoded so far (σ) and gets remembered in ο[γ], then σ starts over;
            // an abbreviation seen again is replaced. so σ ends up being the expanded code.
            // this needs a test for abbreviations (ο[digit] is a decoded byte and can't be used
            // to tell them from other characters, and no abbreviation can be a digit for that reason).
            let abbrTest;
            if (hasAbbrs && preparedJs.abbrs.every(([, abbr]) => !/\d/.test(abbr))) {
                const abbrCodes = preparedJs.abbrs.map(([, abbr]) => abbr.charCodeAt(0));
                const otherCodes = [...new Set(combinedInput)].filter(c => !abbrCodes.includes(c));
                // `expr<n` or `expr>n` if n separates the abbreviations from all other characters
                const tests = [];
                const trySeparation = (expr, f) => {
                    const yes = abbrCodes.map(f), no = otherCodes.map(f);
                    if (Math.max(...yes) < Math.min(...no)) tests.push(`${expr}<${Math.max(...yes) + 1}`);
                    if (Math.max(...no) < Math.min(...yes)) tests.push(`${expr}>${Math.max(...no)}`);
                };
                if (otherCodes.length > 0) {
                    trySeparation(`ν`, c => c);
                    for (let m = 2; m < (1 << inBits); ++m) trySeparation(`ν%${m}`, c => c % m);
                }
                const abbrCharSet = new Set(abbrCodes);
                tests.push(`/[${makeCharClass(abbrCharSet, true)}]/.test(γ)`);
                tests.push(`/[${makeCharClass(abbrCharSet, false)}]/.test(γ)`);
                abbrTest = tests.sort((a, b) => a.length - b.length)[0];
            }

            let best;
            for (const online of abbrTest ? [false, true] : [false]) {
                for (const byChar of quotes.length > 0 ? [false, true] : [false]) {
                    const keepCode = (quotes.length > 0 && !byChar) || (online && abbrTest.includes('ν')) || wordModel;
                    const char = `String.fromCharCode(${storeByte(keepCode)})`;
                    const code =
                        (online ? `γ=${char},σ=${abbrTest}?ο[γ]?σ+ο[γ]:(ο[γ]=σ,''):σ+γ` :
                         byChar ? `σ+=γ=${char}` : `σ+=${char}`) +
                        (quotes.length > 0 ? byChar ? quoteByChar : quoteByCode : ``);
                    const length = code.length + (online ? 0 : abbrLoop.length);
                    if (!best || length < best.length) best = { code, length, online };
                }
            }
            afterByte = best.code;
            abbrsExpandedOnline = best.online;
        }
        afterByte += wordUpdate;

        let secondLine =
            // 2. initialize more variables
            // these can be efficiently initialized in a single statement,
            // but plain arguments are more efficient if the decoder is wrapped with Function.
            //
            // τ: rANS state
            // ο: decoded data
            // ρ: read position in ι
            // λ: write position in ο
            // χ: if in string the quote character code, otherwise 0 (same to state.quote)
            // we know the exact input length, so we don't have the end of data symbol
            // (β and Σ are read before they are assigned, which only works with declared variables)
            `for(${options.allowFreeVars ? `ο=[β=Σ=τ=ρ=λ=${quotes.length > 0 ? 'χ=' : ''}${wordModel ? 'η=' : ''}0]` : ''};` +

                // 2. read until the known length
                `λ<${inputLength};` +

            // 9. code to be executed after reading one byte (see above)
            afterByte +

            `)` +

            // 3. bitwise read loop
            //
            // ν: bit context, equal to `0b1xx..xx` where xx..xx is currently read bits
            // if ν got more than inBits bits we are done reading one input character
            `for(ν=1;ν<${1 << inBits};` +

                // 7. read a single bit from the normalized state
                // depends both on step 5 (renormalization) and on step 6 (mixed prediction).
                //
                // γ: sum of weighted probabilities
                // Σ: squash(γ) followed by adjustment
                (apm ?
                    // ξ: APM bucket position (later its fraction), ζ: APM index
                    `ξ=Math.min(Math.max(8-γ,0),15.99),ζ=ν*17+ξ|0,` +
                    `Σ=~-θ*(1/(1+Math.exp(γ))+ψ[ζ]+(ψ[ζ+1]-ψ[ζ])*(ξ%=1))/2|1,`
                :
                    `Σ=~-θ/(1+Math.exp(γ))|1,`
                ) +
                // β: decoded bit
                `β=τ%θ<Σ,` +
                // τ = freq*(τ>>bits)+τ%θ-cumfreq, rewritten as τ -= (τ>>bits)*(θ-freq)+cumfreq
                `τ-=(τ>>${precision + 1})*(β?θ-Σ:Σ)+!β*Σ,` +
                // the APM is updated right away (the models and weights are updated later, see step 8)
                (apm ? `ψ[ζ]+=(β-ψ[ζ])*(1-ξ)/${APM_RECIP_RATE},ψ[++ζ]+=(β-ψ[ζ])*ξ/${APM_RECIP_RATE},` : '') +
                // ν is now the bit context
                `ν+=ν+β` +

            `)` +

            `for(` +

                // 8. update contexts and weights for the previous bit with β and Σ, then
                // 4. calculate context hashes and 6. the mixed prediction, in a single pass over the models.
                // (4 and 6 can be done after 5, but placed here to fill the space)
                //
                // the update is delayed to this point so that only one loop over the models is needed.
                // each model only touches its own contexts and weight, so updating a model right before
                // it is used again equals to updating every model right after the bit was read.
                // the update after the very last bit is never done, which is fine.
                //
                // φ: an array of [context hash, stretched probability, weight] for each model,
                //    which is replaced with a new array after everything in the old array is used.
                //    the initial φ is the prediction array π (see below).
                (singleDigitSelectors ?
                    `φ='${selectors.map(i => i.join('')).join('0')}'.split(γ=0)`
                :
                    `γ=0,φ=${JSON.stringify(selectors)}`
                ) +
                    // δ: an array of context offsets (1: last byte, 2: second-to-last byte, ...),
                    //    replaced by the context hash later
                    // μ: model index
                    // ρ: unused (the array itself), shadows the read position which is not used here
                    // ι, ε, ω: context hash, stretched probability and weight for the previous bit.
                    //    ι also shadows the compressed data which is not used here.
                    //    for the very first bit φ[μ] is 0 (an element of π) and replaced by π itself,
                    //    which makes all of them 0. the context 0 is then "updated", which changes
                    //    its count (and with initialized β its prediction, so ι may be negative
                    //    for the next model, which does nothing). but the context 0 is never used
                    //    if the first model has no context bytes: its hash is then ν or ν+129.
                    //    otherwise an empty array is used instead of π, so π[undefined] and κ[undefined]
                    //    are updated; this is much slower in V8 for the entire decoding, though.
                    // α: context hash accumulator, then a scratch variable
                    // with the mixer context, the weights are in ω and φ keeps the weight index ς instead of
                    // the weight, because the index for the next bit can differ after a byte boundary.
                    // the word model starts its hash with η instead of 0.
                    `.map((δ,μ,ρ,[ι,ε,${mixerContext ? 'ς' : 'ω'}]=φ[μ]||${firstPassIsNumeric ? 'π' : '[]'},α=${wordModel ? 'μ?0:η' : '0'})=>(` +
                    // update the bitwise context.
                    `π[ι]+=` +
                        `(β*${pow2(precision)}-${pow2(precision - 1)}-π[ι]<<${29 - precision})/` +
                            `((κ[ι]+=κ[ι]<${modelMaxCount})+${modelBaseCount})` +
                        // this corresponds to delta in the DirectContextModel.update method;
                        // we've already verified delta is within +/-2^31, so `>>>` is not required
                        `>>${29 - precision},` +
                    `${singleDigitSelectors ? `[...δ]` : `δ`}.map(δ=>` +
                        // δ: context offset
                        // ο[negative] is undefined and makes the whole sum NaN, so α gets 0 (NaN|0).
                        // this is what a zero byte would give as well, because the offsets are in
                        // the decreasing order: every offset before it was also out of range and α was 0.
                        `α=α*997+ο[λ-δ]|0` +
                    `),` +
                    // α = 2*prediction+1 (π is offset by -2^(precision-1))
                    `α=π[δ=(${pow2(contextBits)}-1&α*997+ν${quotes.length > 0 ? '+!!χ*129' : ''})*${numModels}+μ]*2+` +
                        `${/^\d+$/.test(pow2(precision)) ? 2 ** precision + 1 : pow2(precision) + '+1'},` +
                    // stretch(prob), needed for updates
                    `α=Math.log(α/(θ-α)),` +
                    // update the weight and add to the sum.
                    // the adjustment is NaN for the very first bit and replaced by 0, the initial weight.
                    // (`||0` also turns -0 into 0, which makes no difference in the sum.)
                    (mixerContext ?
                        // ω[undefined] (with the [] fallback) is a harmless named property
                        `ω[ς]+=ε*(β-Σ/θ)||0,γ-=ω[ς=${weightIndex}]*α,` +
                        // premultiply with learning rate
                        `[δ,α/${recipLearningRate},ς]`
                    :
                        `γ-=(${firstPassIsNumeric ? `ω+=ε*(β-Σ/θ)||0` : `ω=ω+ε*(β-Σ/θ)||0`})*α,` +
                        `[δ,α/${recipLearningRate},ω]`
                    ) +
                `))` +
            `;` +

                // 5. renormalize (and advance the input offset) if needed
                // this is also used to read the initial state from the input,
                // so has to be placed before step 7 (read a single bit).
                // an undefined τ (the very first time) acts like 0 in both `τ>>n` and `τ*n|x`,
                // which is one byte shorter than initializing it. (τ is always less than 2^31.)
                // this is not possible when τ is an undeclared global variable.
                // (dense outputs initialize τ, since `undefined*base+x` is NaN.)
                (options.allowFreeVars || dense ?
                    `τ<${pow2(28 - ceilLog2(outSymbols))}` :
                    `τ>>${28 - outBits}<1`) +
            `;` +
                (dense ?
                    // α is free here (the one in step 8 is local), see denseSymbol for the mapping
                    `τ=τ*${denseBase}+(α=ι.charCodeAt(ρ++))-${alphabet.first}` +
                    alphabet.skip.map(k => `-(α>${k})`).join('')
                :
                    `τ=τ*${1<<outBits}|ι.charCodeAt(ρ++)&${(1 << outBits) - 1}`
                ) +
            `);`;

        // 10. postprocessing and action
        // also should clobber π and κ unless they are function arguments,
        // so that the GC can free the memory as soon as possible.
        let outputVar = 'κ'; // can be replaced with assignment statements if possible

        if (!preparedJs.code) {
            outputVar = stringifiedInput(preparedText.utf8);
        } else {
            if (preparedJs.abbrs.length === 0) {
                outputVar = (options.allowFreeVars ? 'κ=π=' : '') + stringifiedInput();
            } else {
                // see 10a. nothing is left to do if abbreviations were expanded while decoding.
                outputVar = abbrWorkVar;
                if (!abbrsExpandedOnline) secondLine += abbrLoop;
            }
        }

        const [, prefix, suffix] = {
            // TODO is it significantly slower than the indirect eval `(0,eval)`?
            'eval': [true, `eval(`, `)`],

            'write': [false, `document.write(`, `)`],

            // undocumented, mainly used for debugging
            'console': [false, `console.log(`, `)`],
            'return': [true, ``, ``],
        }[mainInputAction];

        // assigned but not initialized; δ and μ are always local to .map() and excluded
        // (α is the scratch variable of the dense renormalization, ξ and ζ belong to the APM)
        const uninitVars = [
            ...(quotes.length > 0 ? 'χ' : ''), ...'Σβγντ', ...(dense ? 'α' : ''), ...(apm ? 'ξζ' : ''),
        ].filter(v => secondLineInit.every(([w]) => v !== w));

        const placeholderNames =
            'ι' +
            // initialized from function arguments, so should be the first
            secondLineInit.map(([v]) => v).join('') +
            // remaining variables can be in any order
            [...'Σαβγδεθκλμνοπρτφχω' + (wordModel ? 'η' : '') + (apm ? 'ξζ' : '') + (mixerContext ? 'ς' : '')]
                .filter(v => secondLineInit.every(([w]) => v !== w)).join('');
        const actualNames =
            // should use letters from existing names that we can't remove,
            // so that we can keep the Huffman tree small
            'M' + // from `Math`
            'charCodeAt' +
            'Uiny' + // from `Uint##Array`, the best possible without any further duplicate
            'xp' + // from `exp`
            (quotes.length > 0 ? 'f' : '') + // from `for`
            'SgjklmqsvwzBD'; // spares

        if (options.allowFreeVars) {
            firstLine += ';';
            secondLine = secondLineInit.map(([v, e]) => `${v}=${e};`).join('') + secondLine + prefix + outputVar + suffix;
        } else {
            // the decoder is an immediately invoked arrow function whose parameters are
            // all variables, initialized with default values:
            //   eval(((M='...',c=[],h=1<<17,...,t,U,...)=>{...;return C})())
            // every variable is local, so this also works inside modules (strict mode)
            // and the final direct eval still sees the enclosing scope.
            const params = secondLineInit.map(([v, e]) => `,${v}=${e}`).join('') + uninitVars.map(v => `,${v}`).join('');
            firstLine = `${prefix}((${firstLine}`;
            const needSpace = outputVar.match(/^[A-Za-z0-9_$\u0380-\u03ff]/);
            secondLine = `${params})=>{${secondLine}return${needSpace ? ' ' : ''}${outputVar}})()${suffix}`;
        }

        // remap greek letters to the actual mapping
        const idMap = new Map([...placeholderNames].map((v, i) => [v, actualNames[i]]));
        firstLine = firstLine.replace(/[^\0-\x7f]/g, v => idMap.get(v));
        secondLine = secondLine.replace(/[^\0-\x7f]/g, v => idMap.get(v));

        const boundVars = ['δ', 'μ']; // always local to .map()
        const freeVars = options.allowFreeVars ?
            Object.keys(idMap).filter(v => !boundVars.includes(v)).map(v => idMap[v]).sort() :
            [];

        return {
            firstLine,
            firstLineLengthInBytes: bufLengthInBytes,
            // the dense data literal (in firstLine), excluded from the DEFLATE estimate
            denseData: dense ? `${quote}${data}${quote}` : undefined,
            secondLine,
            freeVars,
            maxAbbreviations: preparedJs.maxAbbreviations,
        };
    }

    makeDecoder() {
        const preparedText = Packer.prepareText(this.inputsByType['text'] || [], this.options);
        const preparedJs = Packer.prepareJs(this.inputsByType['js'] || [], this.options);
        const [input] = this.inputsByType['text'] || this.inputsByType['js'];

        const result = Packer.doPack(preparedText, preparedJs, input.action, this.options);

        // so that optimizer doesn't need to try numAbbreviations larger than maxAbbreviations
        if (this.options.numAbbreviations > result.maxAbbreviations) {
            this.options.numAbbreviations = result.maxAbbreviations;
        }

        return new Packed(result);
    }

    // scores one candidate (option overrides on top of this.options) under the given objective.
    // preprocessed inputs are cached by the options that affect preprocessing.
    // used by optimize, both in-process and in worker threads (see parallel.mjs).
    evaluateCandidate(current, objective = 'deflate') {
        const options = { ...this.options, ...current };

        if (!this.preparedCache) this.preparedCache = new Map();
        const key = `${options.dynamicModels},${options.numAbbreviations}`;
        let prepared = this.preparedCache.get(key);
        if (!prepared) {
            prepared = {
                preparedText: Packer.prepareText(this.inputsByType['text'] || [], options),
                preparedJs: Packer.prepareJs(this.inputsByType['js'] || [], options),
            };
            this.preparedCache.set(key, prepared);
        }

        const [input] = this.inputsByType['text'] || this.inputsByType['js'];
        const result = Packer.doPack(prepared.preparedText, prepared.preparedJs, input.action, options);
        return { size: scorePacked(new Packed(result), objective), maxAbbreviations: result.maxAbbreviations };
    }

    // searchOptions:
    //   seed       integer seed for the search's random choices (default 0), so that runs repeat
    //   objective  'deflate' (estimated Deflate size, default), 'raw' (exact output bytes, default with denseOutput)
    //              or a function (packed) => number; lower is better
    //   workers    number of worker threads evaluating candidates (Node.js only, default 1)
    //   batch      candidates evaluated per annealing step (default: workers);
    //              results depend on seed and batch but not on workers
    async optimize(level, progress, searchOptions = {}) {
        if (typeof level === 'function') {
            searchOptions = progress || {};
            progress = level;
            level = 0;
        }
        level = level || 1;

        // denseOutput targets the raw size, so that is the default objective there
        const objective = searchOptions.objective || (this.options.denseOutput ? 'raw' : 'deflate');
        if (!(typeof objective === 'function' || objective === 'deflate' || objective === 'raw')) {
            throw new Error('Packer.optimize: unknown objective');
        }
        const workers = Math.max(1, searchOptions.workers | 0);
        const batch = Math.max(1, (searchOptions.batch === undefined ? workers : searchOptions.batch) | 0);
        const random = makeRandom(searchOptions.seed === undefined ? 0 : searchOptions.seed);

        const performance = await getPerformanceObject();
        const copy = v => JSON.parse(JSON.stringify(v));

        let pool = null;
        if (workers > 1) {
            if (typeof objective === 'function') {
                throw new Error('Packer.optimize: a custom objective function cannot be used with workers');
            }
            const { createWorkerPool } = await import('./parallel.mjs');
            const { resourcePool, ...plainOptions } = this.options;
            pool = createWorkerPool(this.inputs, plainOptions, workers, objective);
        }

        try {
            return await this.runOptimize(level, progress, { objective, batch, random, pool, performance, copy });
        } finally {
            if (pool) await pool.close();
            this.preparedCache = null;
        }
    }

    async runOptimize(level, progress, { objective, batch, random, pool, performance, copy }) {
        let maxAbbreviations = -1;
        const evaluateLocally = current => {
            const { size, maxAbbreviations: max } = this.evaluateCandidate(current, objective);
            if (maxAbbreviations < 0) maxAbbreviations = max;
            return size;
        };
        // evaluates candidates (in parallel if possible) and returns their sizes in the same order
        const evaluateBatch = async candidates => {
            if (pool && candidates.length > 1) return await pool.evaluate(candidates);
            return candidates.map(evaluateLocally);
        };

        const reportProgress = async (pass, passRatio, current, currentSize, currentRejected, bestUpdated) => {
            if (!progress) return;

            const info = {
                pass, passRatio,
                current, currentSize, currentRejected,
                best, bestSize, bestUpdated,
            };
            if (await progress(info) === false) throw new Error('search aborted');
        };

        const searchStart = performance.now();

        let best = {};
        let bestSize = evaluateLocally(best); // always in-process, this also sets maxAbbreviations
        await reportProgress('initial', undefined, best, bestSize, false, true);

        const updateBest = (current, size) => {
            if (size < bestSize) {
                best = copy(current);
                bestSize = size;
                return true;
            }
            return false;
        };

        // evaluates candidates as a batch, then updates the best and reports each in order,
        // so the outcome is the same as evaluating them one by one.
        const scoreBatch = async (candidates, pass, ratios) => {
            const sizes = await evaluateBatch(candidates);
            for (let i = 0; i < candidates.length; ++i) {
                const bestUpdated = updateBest(candidates[i], sizes[i]);
                await reportProgress(pass, ratios[i], candidates[i], sizes[i], !bestUpdated, bestUpdated);
            }
            return sizes;
        };

        // minimize f(x) assuming x is an integer and there's the global minimum where 0 < lo <= x <= hi.
        // we don't know anything about f'(x), so we use a modified version of binary search
        // where we pick three points in the range and assume that the smallest is closest to the minimum.
        // the way to pick three points depends on the distribution and affects the search performance.
        // `make(x)` builds the candidate for x; all candidates of one search only differ in one option.
        const EXP = 1;
        const LINEAR = 0;
        const search = async (lo, hi, dist, manualValues, pass, make) => {
            if (level <= 1) {
                await scoreBatch(manualValues.map(make), pass, manualValues.map((_, i) => i / manualValues.length));
                return;
            }

            // this midpoint function should satisfy x < mid(x, y) < y when x + 2 <= y.
            // the linear case is obvious: trunc((x + y) / 2) = x + trunc((y - x) / 2) > x and < y.
            // for the exponential case, it's equivalent to
            //   (x + 1/2)^2 = x^2 + x + 1/4 < x * y < (y - 1/2)^2 = y^2 - y + 1/4.
            // the lower bound is true because x * y = x^2 + x (y - x) >= x^2 + 2x > x^2 + x + 1/4;
            // the upper bound is true because x * y = y^2 - y (y - x) <= y^2 - 2y < y^2 - y + 1/4.
            let mid;
            if (dist === EXP) {
                mid = (x, y) => Math.round(Math.sqrt(x * y));
            } else { // dist === 'linear'
                mid = (x, y) => (x + y) >> 1;
            }

            const cache = new Map();
            // don't ask me about the ratio computation, this is just an approximation
            const origRange = dist === EXP ? Math.log2(hi) - Math.log2(lo) + 1 : hi - lo;
            const evaluate = async xs => {
                const range = dist === EXP ? Math.log2(hi) - Math.log2(lo) + 1 : hi - lo;
                const ratio = 1 - Math.log(range) / Math.log(origRange);
                const missing = [...new Set(xs.filter(x => !cache.has(x)))];
                if (missing.length > 0) {
                    const sizes = await scoreBatch(missing.map(make), pass, missing.map(() => ratio));
                    missing.forEach((x, i) => cache.set(x, sizes[i]));
                }
                return xs.map(x => cache.get(x));
            };

            let q2 = mid(lo, hi);
            while (hi - lo >= 4) {
                const xx = [lo, mid(lo, q2), q2, mid(q2, hi), hi];
                const yy = await evaluate(xx);

                let min = 0;
                for (let i = 1; i < 5; ++i) {
                    if (yy[min] > yy[i]) min = i;
                }
                if (min === 0) {
                    hi = xx[1];
                    q2 = mid(lo, hi);
                } else if (min === 4) {
                    lo = xx[3];
                    q2 = mid(lo, hi);
                } else {
                    lo = xx[min - 1];
                    q2 = xx[min];
                    hi = xx[min + 1];
                }
            }
            // make sure that everything in the final range has been evaluated
            const rest = [];
            for (let x = lo + 1; x < hi; ++x) rest.push(x);
            await evaluate(rest);
        };

        // optimize modelRecipBaseCount
        await search(1, 1000, EXP, [10, 20, 50, 100], 'modelRecipBaseCount',
            i => ({ ...best, modelRecipBaseCount: i }));

        // optimize modelMaxCount
        await search(1, 32767, EXP, [4, 5, 6], 'modelMaxCount',
            i => ({ ...best, modelMaxCount: i }));
        if (best.modelMaxCount === this.options.modelMaxCount) delete best.modelMaxCount;

        // optimize dynamicModels
        // only toggles the quotes model, upgrades in other bits are kept as given
        const otherDynamicModels = this.options.dynamicModels & ~DYN_MODEL_QUOTES;
        await scoreBatch([0, 1].map(i => ({ ...best, dynamicModels: otherDynamicModels | i })), 'dynamicModels', [0, 1 / 2]);
        if (best.dynamicModels === this.options.dynamicModels) delete best.dynamicModels;

        // optimize mixerContextShift if the mixer context is in use (smaller is better for larger inputs)
        if (this.options.dynamicModels & DYN_MODEL_MIXCTX) {
            const shifts = [3, 4, 5, 6];
            await scoreBatch(shifts.map(i => ({ ...best, mixerContextShift: i })), 'mixerContextShift',
                shifts.map((_, i) => i / shifts.length));
            if (best.mixerContextShift === (this.options.mixerContextShift || DEFAULT_MIXER_CONTEXT_SHIFT)) delete best.mixerContextShift;
        }

        // optimize numAbbreviations
        await search(0, maxAbbreviations, LINEAR, [0, 16, 32, 64], 'numAbbreviations',
            i => ({ ...best, numAbbreviations: i }));
        if (best.numAbbreviations === this.options.numAbbreviations) delete best.numAbbreviations;

        // optimize sparseSelectors by simulated annealing.
        // each step tries `batch` random neighbors of the current state and moves to the best of them
        // with the usual acceptance probability; with batch = 1 this is the plain annealing.
        let current = this.options.sparseSelectors.slice();
        let currentSize = bestSize;
        let temperature = 1;
        const targetTemperature = level >= 2 ? 0.1 : 0.9;
        while (temperature > targetTemperature) {
            const nexts = [];
            for (let b = 0; b < batch; ++b) {
                const next = current.slice();
                let added;
                do {
                    added = random() * AUTO_SELECTOR_LIMIT | 0;
                } while (next.includes(added));
                next[random() * next.length | 0] = added;
                next.sort((a, b) => a - b);
                nexts.push(next);
            }

            const candidates = nexts.map(next => ({ ...best, sparseSelectors: next }));
            const sizes = await evaluateBatch(candidates);
            let chosen = 0;
            for (let i = 1; i < sizes.length; ++i) {
                if (sizes[i] < sizes[chosen]) chosen = i;
            }

            // if nextSize > currentSize then accept by some probability exp(delta / kT) < 1
            const rejected = Math.exp((currentSize - sizes[chosen]) / (6 * temperature)) < random();
            const passRatio = Math.log(temperature) / Math.log(targetTemperature);
            for (let i = 0; i < candidates.length; ++i) {
                const bestUpdated = updateBest(candidates[i], sizes[i]);
                await reportProgress('sparseSelectors', passRatio, candidates[i], sizes[i],
                    i === chosen ? rejected : true, bestUpdated);
            }
            if (!rejected) {
                current = nexts[chosen];
                currentSize = sizes[chosen];
            }

            temperature *= 0.99;
        }

        // optimize precision (dense outputs need one more bit of rANS state, see maxPrecision)
        await search(1, maxPrecision(this.options), LINEAR, [12, 14, 16], 'precision',
            i => ({ ...best, precision: i }));
        if (best.precision === this.options.precision) delete best.precision;

        // optimize recipLearningRate
        await search(1, 99999, EXP, [500, 750, 1000, 1250, 1500], 'recipLearningRate',
            i => ({ ...best, recipLearningRate: i }));
        if (best.recipLearningRate === this.options.recipLearningRate) delete best.recipLearningRate;

        // apply the final result to this
        this.options = { ...this.options, ...best };
        return { elapsedMsecs: performance.now() - searchStart, best, bestSize };
    }
}

class Packed {
    constructor({ firstLine, firstLineLengthInBytes, secondLine, freeVars, denseData }) {
        this.firstLine = firstLine;
        this.denseData = denseData;
        this.firstLineLengthInBytes = firstLineLengthInBytes;
        this.secondLine = secondLine;
        this.freeVars = freeVars;
    }

    estimateLength() {
        if (this.denseData) {
            // dense data is close to incompressible: count it at its coded size,
            // and estimate the rest (the decoder) as usual.
            const code = (this.firstLine + this.secondLine).replace(this.denseData, '');
            return 35 + Math.ceil(this.firstLineLengthInBytes) + estimateDeflatedSize(code);
        }

        // the first line is mostly 6-bit code, but there are additional characters
        // so one of the 6-bit code literal has to be encoded in 7 bits.
        // if the original data is N bytes the first line will contain about 4/3 N codes,
        // 1/64 of which will have to use one additional bit.
        // therefore the estimated overhead is 4/3 N * 1/64 [bits] = N/384 [bytes].
        // we then add the number of "incompressible" (>= 7 bits) bytes from the first line;
        // the final additional 35 bytes are experimentally derived from the Huffman tree coding.
        const incompressibleFirstLineLength = this.firstLine.replace(/[\x1c\x3f-\x7e]/g, '').length;
        return (35 +
            incompressibleFirstLineLength +
            Math.ceil(this.firstLineLengthInBytes * (1 + 1/384)) +
            estimateDeflatedSize(this.secondLine));
    }

    // the exact UTF-8 byte length of the output (firstLine + secondLine).
    rawLength() {
        return utf8Length(this.firstLine) + utf8Length(this.secondLine);
    }
}

