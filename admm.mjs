// ADMM consensus solver for nonograms (divide-and-concur with dual decay).
// Two constraint sets: A = "every row satisfies its clue", B = "every
// column satisfies its clue". Iterate:
//   z1 = P_A(x - u1)   (row projections: nearest valid placement per row)
//   z2 = P_B(x - u2)   (column projections)
//   x  = (z1 + u1 + z2 + u2) / 2
//   u1 = (u1 + z1 - x) * rho ; u2 = (u2 + z2 - x) * rho   (dual decay)
// z1 == z2 implies a full solution (row-valid and column-valid at once).
// All budgets are counted in iterations, never wall-clock time, so two
// executions write the same bytes. Seeded RNG only (mulberry32).
import { lineMarginals } from './bp.mjs';

export const FILLED = 1;
export const EMPTY = 2;
export const UNKNOWN = 0;

export function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function verifyGrid(puzzle, g) {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  const clueOf = (cells) => { const out = []; let r = 0; for (const c of cells) { if (c) r++; else if (r) { out.push(r); r = 0; } } if (r) out.push(r); return out; };
  for (let y = 0; y < H; y++) { const row = []; for (let x = 0; x < W; x++) row.push(g[y * W + x]); if (!same(clueOf(row), rows[y])) return false; }
  for (let x = 0; x < W; x++) { const col = []; for (let y = 0; y < H; y++) col.push(g[y * W + x]); if (!same(clueOf(col), cols[x])) return false; }
  return true;
}

// Closest valid placement for a line under per-cell fill/empty costs.
// Writes into reused `out` (0/1, length L). Scratch S: {pF, pE, dp, ch}.
export function wClosest(fillC, emptyC, L, clue, S, out) {
  const k = clue.length, W = L + 1;
  const { pF, pE, dp, ch } = S;
  pF[0] = 0; pE[0] = 0;
  for (let i = 0; i < L; i++) { pF[i + 1] = pF[i] + fillC[i]; pE[i + 1] = pE[i] + emptyC[i]; }
  for (let i = 0; i <= L; i++) dp[i] = pE[i];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W, prev = (j - 1) * W;
    dp[base] = Infinity;
    for (let i = 1; i <= L; i++) {
      let best = dp[base + i - 1] + emptyC[i - 1];
      let c = 0;
      const e = i - len;
      if (e > 0) {
        const pv = dp[prev + e - 1];
        if (pv < Infinity) { const v = pv + emptyC[e - 1] + (pF[i] - pF[e]); if (v < best) { best = v; c = 1; } }
      } else if (e === 0 && j === 1) {
        const v = pF[i];
        if (v < best) { best = v; c = 1; }
      }
      dp[base + i] = best; ch[base + i] = c;
    }
  }
  out.fill(0);
  let j = k, i = L;
  while (j > 0 && i >= 0) {
    if (ch[j * W + i] === 1) {
      const len = clue[j - 1];
      for (let t = i - len; t < i; t++) out[t] = 1;
      i = i - len - 1; j--;
    } else { i--; }
  }
  return out;
}

export function makeWS(maxL, maxK) {
  return {
    pF: new Float64Array(maxL + 1), pE: new Float64Array(maxL + 1),
    dp: new Float64Array((maxK + 1) * (maxL + 1)), ch: new Int8Array((maxK + 1) * (maxL + 1)),
  };
}

// Belief-propagation marginals (25 rounds, damped) used to initialise x.
// Returns Float64Array P(filled) per cell; fixed cells are 0/1.
export function bpBeliefs(puzzle, fixed) {
  const { width: W, height: H, rows, cols } = puzzle;
  const N = W * H;
  const maxK = Math.max(...rows.map(r => r.length), ...cols.map(c => c.length), 1);
  const maxL = Math.max(W, H);
  const S = {
    f: new Float64Array((maxK + 1) * (maxL + 1)), b: new Float64Array((maxK + 1) * (maxL + 2)),
    logP: new Float64Array(maxL + 1), zeros: new Int32Array(maxL + 1),
    filled: new Float64Array(maxL), qc: new Float64Array(maxL),
  };
  const rowMsg = new Float64Array(N), colMsg = new Float64Array(N), belief = new Float64Array(N);
  const qRow = new Float64Array(W), qCol = new Float64Array(H);
  for (let i = 0; i < N; i++) { rowMsg[i] = fixed[i] === FILLED ? 1 : fixed[i] === EMPTY ? 0 : 0.5; colMsg[i] = rowMsg[i]; }
  for (let round = 0; round < 25; round++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) qRow[x] = colMsg[y * W + x];
      const m = lineMarginals(rows[y], qRow, S);
      if (!m) continue;
      for (let x = 0; x < W; x++) if (fixed[y * W + x] === UNKNOWN) rowMsg[y * W + x] = 0.5 * rowMsg[y * W + x] + 0.5 * m[x];
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) qCol[y] = rowMsg[y * W + x];
      const m = lineMarginals(cols[x], qCol, S);
      if (!m) continue;
      for (let y = 0; y < H; y++) if (fixed[y * W + x] === UNKNOWN) colMsg[y * W + x] = 0.5 * colMsg[y * W + x] + 0.5 * m[y];
    }
  }
  for (let i = 0; i < N; i++) {
    if (fixed[i] !== UNKNOWN) { belief[i] = fixed[i] === FILLED ? 1 : 0; continue; }
    const r = rowMsg[i], c = colMsg[i], num = r * c, den = num + (1 - r) * (1 - c);
    belief[i] = den > 0 ? num / den : 0.5;
  }
  return belief;
}

// One ADMM run. `budget` is { remaining } shared across the set (iterations).
// Returns { grid (Uint8Array 0/1) | null, solved, iters }.
// init: 'rand' | 'bp'. rho: dual decay. cap: max iterations this run.
export function admmSolve(puzzle, fixed, seed, cap, rho, budget, init = 'rand') {
  const { width: W, height: H, rows, cols } = puzzle;
  const N = W * H;
  const rng = mulberry32(seed);
  const maxK = Math.max(...rows.map(r => r.length), ...cols.map(c => c.length), 1);
  const S = makeWS(Math.max(W, H), maxK);
  const fillC = new Float64Array(Math.max(W, H));
  const emptyC = new Float64Array(Math.max(W, H));
  const pl = new Uint8Array(Math.max(W, H));
  const x = new Float64Array(N), z1 = new Float64Array(N), z2 = new Float64Array(N);
  const u1 = new Float64Array(N), u2 = new Float64Array(N);
  let belief = null;
  if (init === 'bp') belief = bpBeliefs(puzzle, fixed);
  for (let i = 0; i < N; i++) {
    if (fixed[i] === FILLED) x[i] = 1;
    else if (fixed[i] === EMPTY) x[i] = 0;
    else if (init === 'bp') x[i] = Math.min(0.95, Math.max(0.05, belief[i] + (rng() - 0.5) * 0.1));
    else x[i] = rng();
  }
  const projectRow = (shift, r) => {
    for (let c = 0; c < W; c++) { const v = x[r * W + c] - shift[r * W + c]; fillC[c] = (1 - v) * (1 - v); emptyC[c] = v * v; }
    for (let c = 0; c < W; c++) { const f = fixed[r * W + c]; if (f === FILLED) emptyC[c] = 1e9; else if (f === EMPTY) fillC[c] = 1e9; }
    wClosest(fillC, emptyC, W, rows[r], S, pl);
    for (let c = 0; c < W; c++) z1[r * W + c] = pl[c];
  };
  const projectCol = (shift, c) => {
    for (let r = 0; r < H; r++) { const v = x[r * W + c] - shift[r * W + c]; fillC[r] = (1 - v) * (1 - v); emptyC[r] = v * v; }
    for (let r = 0; r < H; r++) { const f = fixed[r * W + c]; if (f === FILLED) emptyC[r] = 1e9; else if (f === EMPTY) fillC[r] = 1e9; }
    wClosest(fillC, emptyC, H, cols[c], S, pl);
    for (let r = 0; r < H; r++) z2[r * W + c] = pl[r];
  };
  let iter = 0;
  for (; iter < cap && budget.remaining > 0; iter++, budget.remaining--) {
    for (let r = 0; r < H; r++) projectRow(u1, r);
    for (let c = 0; c < W; c++) projectCol(u2, c);
    let diff = 0;
    for (let i = 0; i < N; i++) if (z1[i] !== z2[i]) diff++;
    if (diff === 0) {
      const g = new Uint8Array(N);
      for (let i = 0; i < N; i++) g[i] = z1[i];
      return { grid: g, solved: true, iters: iter + 1 };
    }
    // Near-miss rescue: when the two projections nearly agree, either one
    // may already satisfy both clue sets even though they differ from each
    // other. Check both (cheap: only when diff is small).
    if (diff <= 64) {
      if (verifyGrid(puzzle, z1)) {
        const g = new Uint8Array(N);
        for (let i = 0; i < N; i++) g[i] = z1[i];
        return { grid: g, solved: true, iters: iter + 1 };
      }
      if (verifyGrid(puzzle, z2)) {
        const g = new Uint8Array(N);
        for (let i = 0; i < N; i++) g[i] = z2[i];
        return { grid: g, solved: true, iters: iter + 1 };
      }
    }
    // Backstop: z1 alone may already satisfy the columns even when z1 != z2.
    if ((iter & 255) === 255 && verifyGrid(puzzle, z1)) {
      const g = new Uint8Array(N);
      for (let i = 0; i < N; i++) g[i] = z1[i];
      return { grid: g, solved: true, iters: iter + 1 };
    }
    for (let i = 0; i < N; i++) {
      const nx = (z1[i] + u1[i] + z2[i] + u2[i]) / 2;
      x[i] = nx;
      u1[i] = (u1[i] + z1[i] - nx) * rho;
      u2[i] = (u2[i] + z2[i] - nx) * rho;
    }
  }
  return { grid: null, solved: false, iters: iter };
}

// Restart policy for one puzzle. Rho cycles for diversity; caps escalate.
// `budget` shared across the set. Returns admmSolve-style result.
export function admmPuzzle(puzzle, fixed, budget, opts = {}) {
  const RHOS = opts.rhos ?? [0.99, 0.98, 0.995, 0.999, 0.98, 0.99, 0.995, 0.98];
  const CAPS = opts.caps ?? [1500, 1500, 3000, 3000, 5000, 5000, 8000, 8000];
  const inits = opts.inits ?? ['rand', 'rand', 'rand', 'rand', 'bp', 'rand', 'rand', 'bp'];
  const maxRestarts = opts.maxRestarts ?? RHOS.length;
  let total = 0;
  for (let r = 0; r < maxRestarts && budget.remaining > 0; r++) {
    const res = admmSolve(puzzle, fixed, 1000 + r * 7919, CAPS[r % CAPS.length], RHOS[r % RHOS.length], budget, inits[r % inits.length]);
    total += res.iters;
    if (res.solved) return { grid: res.grid, solved: true, iters: total, restarts: r + 1 };
  }
  return { grid: null, solved: false, iters: total, restarts: maxRestarts };
}
