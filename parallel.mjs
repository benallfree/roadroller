// Worker-thread candidate evaluation for Packer.optimize (Node.js only).
// Packer.optimize imports this lazily when `workers > 1`, so browser builds never load it.
// The same file is the worker script: each worker builds its own Packer from the inputs and
// base options, then scores candidates (option overrides) sent to it one at a time.

import { Worker, isMainThread, parentPort, workerData } from 'worker_threads';

if (!isMainThread && workerData && workerData.roadrollerOptimizeWorker) {
    const { Packer } = await import('./index.mjs');
    const packer = new Packer(workerData.inputs, workerData.options);
    parentPort.on('message', ({ id, candidate }) => {
        try {
            const { size } = packer.evaluateCandidate(candidate, workerData.objective);
            parentPort.postMessage({ id, size });
        } catch (e) {
            parentPort.postMessage({ id, error: String(e && e.stack || e) });
        }
    });
}

export const createWorkerPool = (inputs, options, numWorkers, objective) => {
    const idle = [];
    const pending = new Map(); // id -> { resolve, reject }
    const queue = []; // { id, candidate }
    let nextId = 0;
    let failure = null;
    let closing = false;

    const dispatch = () => {
        while (idle.length > 0 && queue.length > 0) {
            const worker = idle.pop();
            const job = queue.shift();
            worker.postMessage(job);
        }
    };

    const fail = e => {
        failure = failure || e;
        for (const { reject } of pending.values()) reject(failure);
        pending.clear();
        queue.length = 0;
    };

    const workers = [];
    for (let i = 0; i < numWorkers; ++i) {
        const worker = new Worker(new URL(import.meta.url), {
            workerData: { roadrollerOptimizeWorker: true, inputs, options, objective },
        });
        worker.on('message', ({ id, size, error }) => {
            const job = pending.get(id);
            pending.delete(id);
            idle.push(worker);
            if (job) {
                if (error) job.reject(new Error(`optimize worker failed: ${error}`));
                else job.resolve(size);
            }
            dispatch();
        });
        worker.on('error', fail);
        worker.on('exit', code => {
            if (code !== 0 && !closing) fail(new Error(`optimize worker exited with code ${code}`));
        });
        idle.push(worker);
        workers.push(worker);
    }
    // scores candidates in parallel; the returned sizes are in the same order as the candidates.
    const evaluate = candidates => {
        if (failure) return Promise.reject(failure);
        const promises = candidates.map(candidate => new Promise((resolve, reject) => {
            const id = nextId++;
            pending.set(id, { resolve, reject });
            queue.push({ id, candidate });
        }));
        dispatch();
        return Promise.all(promises);
    };

    const close = async () => {
        closing = true;
        await Promise.all(workers.map(w => w.terminate()));
    };

    return { evaluate, close };
};
