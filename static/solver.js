/*
 * In-browser Rubik's cube agent: the JavaScript twin of cube.py + solver.py.
 *
 * The learned cost-to-go network J(s) (exported by export_web.py, BatchNorm folded
 * into the linear layers) runs with TensorFlow.js, on the GPU through WebGL when
 * available. Search = greedy policy first, then batch weighted A*:
 *     f(n) = weight * g(n) + J(n)
 *
 * Usage (browser):  const agent = await loadRubiksAgent("model/");
 * Usage (Node):     const create = require("./solver.js"); const agent = create(tf, manifest, arrayBuffer);
 */
(function (root, factory) {
    if (typeof module === "object" && module.exports) module.exports = factory;
    else root.createRubiksAgent = factory;
})(typeof self !== "undefined" ? self : this, function createRubiksAgent(tf, manifest, weightsBuffer) {
    "use strict";

    const N_STICKERS = 54;
    const MOVES = manifest.moves;
    const N_MOVES = MOVES.length;
    const MOVE_INDEX = Object.fromEntries(MOVES.map((m, i) => [m, i]));
    const PERMS = new Uint8Array(manifest.perms.flat());
    const MOVE_FACE = new Int8Array(MOVES.map(m => "UDFBLR".indexOf(m[0])));
    const SOLVED = new Uint8Array(N_STICKERS);
    for (let i = 0; i < N_STICKERS; i++) SOLVED[i] = Math.floor(i / 9);

    // ------------------------------------------------------------------ cube
    function applyMoveInto(src, srcOff, move, dst, dstOff) {
        const p = move * N_STICKERS;
        for (let i = 0; i < N_STICKERS; i++) dst[dstOff + i] = src[srcOff + PERMS[p + i]];
    }

    function applyMove(state, move) {
        const out = new Uint8Array(N_STICKERS);
        applyMoveInto(state, 0, typeof move === "string" ? MOVE_INDEX[move] : move, out, 0);
        return out;
    }

    function applyMoves(state, moves) {
        for (const m of moves) state = applyMove(state, m);
        return state;
    }

    function isSolvedAt(buf, off) {
        for (let i = 0; i < N_STICKERS; i++) if (buf[off + i] !== SOLVED[i]) return false;
        return true;
    }

    const isSolved = s => isSolvedAt(s, 0);
    const keyAt = (buf, off) => String.fromCharCode.apply(null, buf.subarray(off, off + N_STICKERS));

    // --------------------------------------------------------------- network
    const floats = new Float32Array(weightsBuffer);
    const T = {};
    for (const t of manifest.tensors) {
        const size = t.shape.reduce((a, b) => a * b, 1);
        T[t.name] = tf.tensor(floats.subarray(t.offset, t.offset + size), t.shape);
    }
    const linear = (x, name) => tf.add(tf.matMul(x, T[name + ".W"]), T[name + ".b"]);

    function forward(idx, n) {
        return tf.tidy(() => {
            let x = tf.oneHot(idx, 6).reshape([n, N_STICKERS * 6]);
            x = tf.relu(linear(x, "fc1"));
            x = tf.relu(linear(x, "fc2"));
            for (let i = 0; i < manifest.num_blocks; i++) {
                const h = linear(tf.relu(linear(x, `block${i}.fc1`)), `block${i}.fc2`);
                x = tf.relu(tf.add(x, h));
            }
            return linear(x, "out").reshape([n]);
        });
    }

    const CHUNK = 4096;
    /** J(s) for n states packed in a Uint8Array (n * 54). Solved states -> 0. */
    async function evaluate(buf, n) {
        const out = new Float32Array(n);
        for (let start = 0; start < n; start += CHUNK) {
            const m = Math.min(CHUNK, n - start);
            const idx = tf.tensor1d(Int32Array.from(buf.subarray(start * N_STICKERS, (start + m) * N_STICKERS)), "int32");
            const y = forward(idx, m);
            out.set(await y.data(), start);
            idx.dispose();
            y.dispose();
        }
        for (let i = 0; i < n; i++) {
            if (out[i] < 0 || isSolvedAt(buf, i * N_STICKERS)) out[i] = 0;
        }
        return out;
    }

    async function pathEstimates(state, moves) {
        const buf = new Uint8Array((moves.length + 1) * N_STICKERS);
        buf.set(state, 0);
        moves.forEach((m, i) => applyMoveInto(buf, i * N_STICKERS, MOVE_INDEX[m], buf, (i + 1) * N_STICKERS));
        return Array.from(await evaluate(buf, moves.length + 1), v => Math.round(v * 100) / 100);
    }

    // ---------------------------------------------------------------- greedy
    async function greedySolve(state, maxSteps = 60) {
        const t0 = performance.now();
        let s = state.slice();
        const seen = new Set([keyAt(s, 0)]);
        const moves = [];
        const children = new Uint8Array(N_MOVES * N_STICKERS);
        for (let step = 0; step < maxSteps && !isSolved(s); step++) {
            for (let a = 0; a < N_MOVES; a++) applyMoveInto(s, 0, a, children, a * N_STICKERS);
            const v = await evaluate(children, N_MOVES);
            const order = [...v.keys()].sort((a, b) => v[a] - v[b]);
            let pick = order.find(a => !seen.has(keyAt(children, a * N_STICKERS)));
            if (pick === undefined) pick = order[0];
            s = children.slice(pick * N_STICKERS, (pick + 1) * N_STICKERS);
            seen.add(keyAt(s, 0));
            moves.push(MOVES[pick]);
        }
        const solved = isSolved(s);
        return { solved, moves: solved ? moves : [], method: "greedy", nodesGenerated: moves.length * N_MOVES,
                 nodesExpanded: moves.length, seconds: (performance.now() - t0) / 1000 };
    }

    // ------------------------------------------------------ batch weighted A*
    class MinHeap {
        constructor() { this.f = []; this.id = []; this.g = []; }
        get size() { return this.f.length; }
        push(f, id, g) {
            const F = this.f, I = this.id, G = this.g;
            let i = F.length;
            F.push(f); I.push(id); G.push(g);
            while (i > 0) {
                const p = (i - 1) >> 1;
                if (F[p] <= f) break;
                F[i] = F[p]; I[i] = I[p]; G[i] = G[p];
                i = p;
            }
            F[i] = f; I[i] = id; G[i] = g;
        }
        pop() {  // returns [id, g]
            const F = this.f, I = this.id, G = this.g;
            const topId = I[0], topG = G[0];
            const lastF = F.pop(), lastI = I.pop(), lastG = G.pop();
            const n = F.length;
            if (n > 0) {
                let i = 0;
                for (;;) {
                    const l = 2 * i + 1, r = l + 1;
                    let c = l;
                    if (l >= n) break;
                    if (r < n && F[r] < F[l]) c = r;
                    if (F[c] >= lastF) break;
                    F[i] = F[c]; I[i] = I[c]; G[i] = G[c];
                    i = c;
                }
                F[i] = lastF; I[i] = lastI; G[i] = lastG;
            }
            return [topId, topG];
        }
    }

    async function bwasSolve(state, opts = {}) {
        const weight = opts.weight ?? 0.2;
        const batchSize = opts.batchSize ?? 1000;
        const timeLimit = (opts.timeLimit ?? 120) * 1000;
        const maxNodes = opts.maxNodes ?? 3000000;
        const onProgress = opts.onProgress || (() => {});
        const t0 = performance.now();
        if (isSolved(state)) return { solved: true, moves: [], method: "bwas", nodesGenerated: 1, nodesExpanded: 0, seconds: 0 };

        let cap = 1 << 16;
        let nodeState = new Uint8Array(cap * N_STICKERS);
        let nodeParent = new Int32Array(cap), nodeMove = new Int8Array(cap), nodeG = new Int16Array(cap);
        const grow = need => {
            if (need <= cap) return;
            while (cap < need) cap *= 2;
            const s = new Uint8Array(cap * N_STICKERS); s.set(nodeState); nodeState = s;
            const p = new Int32Array(cap); p.set(nodeParent); nodeParent = p;
            const m = new Int8Array(cap); m.set(nodeMove); nodeMove = m;
            const g = new Int16Array(cap); g.set(nodeG); nodeG = g;
        };
        nodeState.set(state, 0);
        nodeParent[0] = -1; nodeMove[0] = -1; nodeG[0] = 0;
        let nNodes = 1;
        const index = new Map([[keyAt(state, 0), 0]]);

        const heap = new MinHeap();
        heap.push((await evaluate(state, 1))[0], 0, 0);
        const child = new Uint8Array(N_STICKERS);
        let evalBuf = new Uint8Array(batchSize * N_MOVES * N_STICKERS);
        let expanded = 0, goal = -1;

        while (heap.size > 0 && goal < 0) {
            if (performance.now() - t0 > timeLimit || nNodes > maxNodes) break;
            const batch = [];
            while (heap.size > 0 && batch.length < batchSize) {
                const [id, g] = heap.pop();
                if (g === nodeG[id]) batch.push(id);  // skip entries made stale by a shorter path
            }
            if (batch.length === 0) break;
            expanded += batch.length;
            grow(nNodes + batch.length * N_MOVES);

            const openIds = [];
            outer:
            for (const p of batch) {
                const prevFace = nodeMove[p] >= 0 ? MOVE_FACE[nodeMove[p]] : -1;
                const g = nodeG[p] + 1;
                for (let a = 0; a < N_MOVES; a++) {
                    if (MOVE_FACE[a] === prevFace) continue;  // same face twice in a row is redundant
                    applyMoveInto(nodeState, p * N_STICKERS, a, child, 0);
                    const key = keyAt(child, 0);
                    let id = index.get(key);
                    if (id === undefined) {
                        id = nNodes++;
                        index.set(key, id);
                        nodeState.set(child, id * N_STICKERS);
                    } else if (nodeG[id] <= g) {
                        continue;
                    }
                    nodeParent[id] = p; nodeMove[id] = a; nodeG[id] = g;
                    if (isSolved(child)) { goal = id; break outer; }
                    evalBuf.set(child, openIds.length * N_STICKERS);
                    openIds.push(id);
                }
            }
            if (goal >= 0 || openIds.length === 0) continue;

            const h = await evaluate(evalBuf, openIds.length);
            for (let k = 0; k < openIds.length; k++) {
                const id = openIds[k];
                heap.push(weight * nodeG[id] + h[k], id, nodeG[id]);
            }
            onProgress({ nodesGenerated: nNodes, nodesExpanded: expanded, seconds: (performance.now() - t0) / 1000 });
        }

        const seconds = (performance.now() - t0) / 1000;
        if (goal < 0) return { solved: false, moves: [], method: "bwas", nodesGenerated: nNodes, nodesExpanded: expanded, seconds };
        const moves = [];
        for (let n = goal; nodeParent[n] >= 0; n = nodeParent[n]) moves.push(MOVES[nodeMove[n]]);
        moves.reverse();
        return { solved: true, moves, method: "bwas", nodesGenerated: nNodes, nodesExpanded: expanded, seconds };
    }

    /** Solve the cube reached by applying `scramble` (array of move names) to a solved cube. */
    async function solve(scramble, opts = {}) {
        const state = applyMoves(SOLVED, scramble);
        const initialEstimate = (await evaluate(state, 1))[0];
        let result = await greedySolve(state);
        if (!result.solved) {
            const greedySeconds = result.seconds;
            result = await bwasSolve(state, opts);
            result.seconds += greedySeconds;
        }
        if (result.solved) {
            if (!isSolved(applyMoves(state, result.moves))) throw new Error("internal error: invalid solution");
            const est = await pathEstimates(state, result.moves);
            result.steps = result.moves.map((m, i) => ({ step: i + 1, move: m, estimateBefore: est[i], estimateAfter: est[i + 1] }));
        }
        result.initialEstimate = Math.round(initialEstimate * 100) / 100;
        return result;
    }

    return { MOVES, SOLVED, applyMove, applyMoves, isSolved, evaluate, greedySolve, bwasSolve, solve,
             backend: () => tf.getBackend(), meta: manifest.meta };
});

/** Browser helper: fetch the exported model and build the agent. */
async function loadRubiksAgent(base = "model/") {
    await tf.ready();
    const [manifest, weights] = await Promise.all([
        fetch(base + "manifest.json").then(r => { if (!r.ok) throw new Error("model manifest missing"); return r.json(); }),
        fetch(base + "weights.bin").then(r => { if (!r.ok) throw new Error("model weights missing"); return r.arrayBuffer(); }),
    ]);
    return createRubiksAgent(tf, manifest, weights);
}
