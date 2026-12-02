// Nonogram solver core: exact line DP, propagation, probing, belief
// propagation and branching search. Work budget is counted in line solves,
// never in wall-clock time, so two runs agree byte for byte.
import { lineMarginals } from './bp.mjs';
export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

export const BP_ROUNDS = 25;
export const BP_MIN_UNKNOWN = 300;
export const PROBE_MIN_UNKNOWN = 100;
export const PROBE_CELLS_PER_NODE = 3000;
export const BP_MAX_DEPTH = 10;

export function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return {
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

// ---------------------------------------------------------------------------
// Exact line solver. `line` holds UNKNOWN/FILLED/EMPTY per cell, `clue` the
// block lengths, `out` receives the forced cells (UNKNOWN where the
// placements disagree). Answers false when no placement fits the line.
// Forward table f[j][i]: the first j blocks fit inside cells [0, i).
// Backward table b[j][i]: blocks j..k-1 fit inside cells [i, L).
// ---------------------------------------------------------------------------
export function solveLine(line, clue, out, scratch) {
  const L = line.length;
  const k = clue.length;
  const W = L + 1;
  const f = scratch.fwd;
  const b = scratch.bwd;
  const emptyBefore = scratch.emptyBefore;
  const filledBefore = scratch.filledBefore;
  emptyBefore[0] = 0;
  filledBefore[0] = 0;
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, c) => emptyBefore[c] - emptyBefore[a] === 0;
  const noFilled = (a, c) => filledBefore[c] - filledBefore[a] === 0;

  // The scratch tables are reused across calls: zero the region this line
  // uses first. (The DP never writes f[j][0] for j >= 1 or b[j][L] for
  // j < k, and both must read as "no placement fits" — a stale 1 there
  // makes the solver think impossible placements exist and it stops
  // forcing cells.)
  f.fill(0, 0, (k + 1) * W);
  b.fill(0, 0, (k + 1) * (L + 2));
  for (let i = 0; i <= L; i++) f[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = f[base + i - 1] === 1 && line[i - 1] !== FILLED;
      if (!ok) {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = f[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && f[prev + s - 1] === 1;
        }
      }
      f[base + i] = ok ? 1 : 0;
    }
  }
  if (f[k * W + L] !== 1) return false;

  const W2 = L + 2;
  for (let i = 0; i <= L; i++) b[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && b[base + i + 1] === 1;
      if (!ok) {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = b[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && b[next + e + 1] === 1;
        }
      }
      b[base + i] = ok ? 1 : 0;
    }
  }

  // A cell can be empty when some split of the blocks leaves it out, and
  // must be filled when some valid placement covers it with a block.
  const fillMark = scratch.fillMark;
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? f[s] === 1 : s >= 1 && line[s - 1] !== FILLED && f[j * W + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? b[k * W2 + e] === 1 : e < L && line[e] !== FILLED && b[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++;
      fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const mustFill = run > 0;
    let canEmpty = false;
    if (line[c] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (f[j * W + c] === 1 && b[j * W2 + c + 1] === 1) {
          canEmpty = true;
          break;
        }
      }
    }
    if (!mustFill && !canEmpty) return false;
    out[c] = mustFill && canEmpty ? UNKNOWN : mustFill ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Solver state for one puzzle. Scratch buffers are reused across every line
// solve so the search allocates almost nothing in its hot loop.
// ---------------------------------------------------------------------------
export function makeSolver(puzzle) {
  const { width: W, height: H } = puzzle;
  const maxL = Math.max(W, H);
  const maxK = Math.max(
    ...puzzle.rows.map((r) => r.length),
    ...puzzle.cols.map((c) => c.length),
    1,
  );
  return {
    puzzle,
    W,
    H,
    grid: new Int8Array(W * H),
    work: 0,
    nodes: 0,
    bpBelief: null,
    bpNodesAtCompute: 0,
    bpRefreshes: 0,
    budget: WORK_PER_PUZZLE,
    overBudget: false,
    scratch: {
      fwd: new Uint8Array((maxK + 1) * (maxL + 1)),
      bwd: new Uint8Array((maxK + 1) * (maxL + 2)),
      emptyBefore: new Int32Array(maxL + 1),
      filledBefore: new Int32Array(maxL + 1),
      fillMark: new Int32Array(maxL + 1),
      rowBuf: new Int8Array(W),
      rowOut: new Int8Array(W),
      colBuf: new Int8Array(H),
      colOut: new Int8Array(H),
    },
    bp: {
      f: new Float64Array((maxK + 1) * (maxL + 1)),
      b: new Float64Array((maxK + 1) * (maxL + 2)),
      logP: new Float64Array(maxL + 1),
      zeros: new Int32Array(maxL + 1),
      filled: new Float64Array(maxL),
      qc: new Float64Array(maxL),
      qRow: new Float64Array(W),
      qCol: new Float64Array(H),
      rowMsg: new Float64Array(W * H),
      colMsg: new Float64Array(W * H),
      belief: new Float64Array(W * H),
      lineBuf: new Int8Array(maxL),
    },
  };
}

// Line solving to a fixed point on `grid` (changed in place), starting from
// the dirty lines given (all of them by default). Returns 'solved',
// 'stuck' or 'contradiction'. Stops early with 'stuck' at the work budget.
export function propagate(s, grid, dirtyRows, dirtyCols) {
  const { puzzle, W, H, scratch } = s;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        scratch.rowBuf[x] = grid[y * W + x];
        if (scratch.rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++s.work > s.budget) {
        s.overBudget = true;
        return 'stuck';
      }
      if (!solveLine(scratch.rowBuf, puzzle.rows[y], scratch.rowOut, scratch)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (scratch.rowOut[x] !== scratch.rowBuf[x]) {
          grid[y * W + x] = scratch.rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        scratch.colBuf[y] = grid[y * W + x];
        if (scratch.colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++s.work > s.budget) {
        s.overBudget = true;
        return 'stuck';
      }
      if (!solveLine(scratch.colBuf, puzzle.cols[x], scratch.colOut, scratch)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (scratch.colOut[y] !== scratch.colBuf[y]) {
          grid[y * W + x] = scratch.colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

function lineClue(cells) {
  const out = [];
  let runLen = 0;
  for (const c of cells) {
    if (c === FILLED) runLen++;
    else if (runLen > 0) {
      out.push(runLen);
      runLen = 0;
    }
  }
  if (runLen > 0) out.push(runLen);
  return out;
}

function verify(puzzle, grid) {
  const { W, H, rows, cols } = puzzle;
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(lineClue(col), cols[x])) return false;
  }
  return true;
}

// The line with the fewest unknown cells (rows first on a tie), as
// { isRow, index, unknown, cells }. -1 when the grid is full.
function pickBranchLine(s, grid) {
  const { puzzle, W, H } = s;
  let best = null;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) {
      n++;
      if (first < 0) first = x;
    }
    if (n > 0 && (!best || n < best.unknown)) best = { isRow: true, index: y, unknown: n, first };
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) {
      n++;
      if (first < 0) first = y;
    }
    if (n > 0 && (!best || n < best.unknown)) best = { isRow: false, index: x, unknown: n, first };
  }
  return best;
}

function readLine(s, grid, branch) {
  const { W, H } = s;
  const n = branch.isRow ? W : H;
  const line = new Int8Array(n);
  for (let i = 0; i < n; i++) line[i] = branch.isRow ? grid[branch.index * W + i] : grid[i * W + branch.index];
  return line;
}

// One trial propagation with a single cell set, on a copy. Returns the
// resulting grid and status without touching the caller's grid.
function trialPropagate(s, grid, cell, value) {
  const g = grid.slice();
  g[cell] = value;
  const { W, H } = s;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  return { grid: g, status: propagate(s, g, dr, dc) };
}

// Probing: for each unknown cell in `order`, try both values with
// propagation. A value that contradicts is ruled out for good (the other
// value is PROVEN, not just believed); the cells both trials agree on are
// kept. Probing is backtracking-safe decimation: it only ever sets cells
// that every solution must have. Returns 'solved', 'stuck' or
// 'contradiction'; `grid` is changed in place.
function probe(s, grid, order) {
  let trials = 0;
  for (let changed = true; changed && !s.overBudget; ) {
    changed = false;
    for (const cell of order) {
      if (grid[cell] !== UNKNOWN || s.overBudget) continue;
      if (++trials > PROBE_CELLS_PER_NODE) return 'stuck';
      const a = trialPropagate(s, grid, cell, FILLED);
      if (a.status === 'solved') {
        grid.set(a.grid);
        return 'solved';
      }
      const b = trialPropagate(s, grid, cell, EMPTY);
      if (b.status === 'solved') {
        grid.set(b.grid);
        return 'solved';
      }
      if (s.overBudget) return 'stuck';
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
        continue;
      }
      if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
        continue;
      }
      // Both trials stalled: keep the cells they agree on.
      let any = false;
      for (let t = 0; t < grid.length; t++) {
        if (grid[t] === UNKNOWN && a.grid[t] !== UNKNOWN && a.grid[t] === b.grid[t]) {
          grid[t] = a.grid[t];
          any = true;
        }
      }
      if (any) {
        changed = true;
        const st = propagate(s, grid);
        if (st === 'solved') return 'solved';
        if (st !== 'stuck' || s.overBudget) return st === 'contradiction' ? 'contradiction' : 'stuck';
      }
    }
  }
  return 'stuck';
}

// Belief propagation over the puzzle's factor graph: each row and column is
// a factor over its cells, and the messages are the factor's marginal for a
// cell given the other factor's opinion of it (cavity messages). One
// forward/backward weighted DP per line per round gives every cell's
// marginal at once. Returns the belief array (P(filled) per cell), or null
// when the work budget runs out. Beliefs are a guide only: exact
// propagation and backtracking stay in charge of correctness.
function bpBeliefs(s, grid) {
  const { puzzle, W, H, bp } = s;
  const N = W * H;
  const { rowMsg, colMsg, belief, qRow, qCol, lineBuf } = bp;
  const scratch = { f: bp.f, b: bp.b, logP: bp.logP, zeros: bp.zeros, filled: bp.filled, qc: bp.qc };
  for (let i = 0; i < N; i++) {
    rowMsg[i] = grid[i] === FILLED ? 1 : grid[i] === EMPTY ? 0 : 0.5;
    colMsg[i] = rowMsg[i];
  }
  let maxDelta = 1;
  for (let round = 0; round < BP_ROUNDS && maxDelta > 0.005; round++) {
    maxDelta = 0;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) qRow[x] = colMsg[y * W + x];
      const m = lineMarginals(puzzle.rows[y], qRow, scratch);
      s.work += 3;
      if (s.work > s.budget) { s.overBudget = true; return null; }
      if (!m) continue;
      for (let x = 0; x < W; x++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        const nv = 0.5 * rowMsg[y * W + x] + 0.5 * m[x];
        const d = nv - rowMsg[y * W + x];
        if (d < 0) maxDelta = Math.max(maxDelta, -d); else maxDelta = Math.max(maxDelta, d);
        rowMsg[y * W + x] = nv;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) qCol[y] = rowMsg[y * W + x];
      const m = lineMarginals(puzzle.cols[x], qCol, scratch);
      s.work += 3;
      if (s.work > s.budget) { s.overBudget = true; return null; }
      if (!m) continue;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + x] !== UNKNOWN) continue;
        const nv = 0.5 * colMsg[y * W + x] + 0.5 * m[y];
        const d = nv - colMsg[y * W + x];
        if (d < 0) maxDelta = Math.max(maxDelta, -d); else maxDelta = Math.max(maxDelta, d);
        colMsg[y * W + x] = nv;
      }
    }
  }
  for (let i = 0; i < N; i++) {
    if (grid[i] !== UNKNOWN) { belief[i] = grid[i] === FILLED ? 1 : 0; continue; }
    const r = rowMsg[i];
    const c = colMsg[i];
    const num = r * c;
    const den = num + (1 - r) * (1 - c);
    belief[i] = den > 0 ? num / den : 0.5;
  }
  return belief;
}

// Depth-first search for one solution. Returns the solved grid, or null
// when the tree is exhausted or the work budget runs out. `dirtyRows` /
// `dirtyCols` name the lines the caller's last assignment touched, so
// propagation re-solves only those lines first (null = all lines).
function search(s, grid, depth = 0, dirtyRows = null, dirtyCols = null) {
  s.nodes++;
  const status = propagate(s, grid, dirtyRows, dirtyCols);
  if (status === 'solved') return grid;
  if (status !== 'stuck' || s.overBudget) return null;
  let branch = pickBranchLine(s, grid);
  if (!branch) return null;

  // Probe this node's unknown cells, most-certain first when beliefs
  // exist: each probe either proves a cell's value or keeps what both
  // trials agree on. Probing is what cracks the puzzles that plain line
  // solving leaves stuck.
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  if (unknown >= PROBE_MIN_UNKNOWN) {
    if (!s.bpBelief && unknown >= BP_MIN_UNKNOWN && depth <= BP_MAX_DEPTH) {
      s.bpBelief = bpBeliefs(s, grid);
      s.bpNodesAtCompute = s.nodes;
    }
    const order = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) order.push(i);
    if (s.bpBelief) {
      const belief = s.bpBelief;
      order.sort((a, b) => {
        const ca = belief[a] > 0.5 ? belief[a] : 1 - belief[a];
        const cb = belief[b] > 0.5 ? belief[b] : 1 - belief[b];
        return cb - ca;
      });
    }
    const pr = probe(s, grid, order);
    if (pr === 'solved') return grid;
    if (pr !== 'stuck' || s.overBudget) return null;
    branch = pickBranchLine(s, grid);
    if (!branch) return null;
  }

  // Branch. On a big stuck grid, branch on the surest cell (belief
  // propagation's ordering), likeliest value first; on a small grid, the
  // first unknown cell of the most constrained line, filled first.
  if (s.bpBelief && !s.overBudget) {
    const belief = s.bpBelief;
    let cell = -1;
    let bestCert = -1;
    let likely = FILLED;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const cert = belief[i] > 0.5 ? belief[i] : 1 - belief[i];
      if (cert > bestCert) {
        bestCert = cert;
        cell = i;
        likely = belief[i] > 0.5 ? FILLED : EMPTY;
      }
    }
    if (cell >= 0) {
      for (const v of [likely, likely === FILLED ? EMPTY : FILLED]) {
        const g = grid.slice();
        g[cell] = v;
        const dr = new Uint8Array(s.H);
        const dc = new Uint8Array(s.W);
        dr[(cell / s.W) | 0] = 1;
        dc[cell % s.W] = 1;
        const r = search(s, g, depth + 1, dr, dc);
        if (r) return r;
        if (s.overBudget) return null;
      }
      return null;
    }
  }

  // Plain cell branching: the first unknown cell of the most constrained
  // line (fewest unknown cells). Two branches only, filled first — a single
  // guess often cascades through propagation to a full solution.
  const cell = branch.isRow ? branch.index * s.W + branch.first : branch.first * s.W + branch.index;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice();
    g[cell] = v;
    const dr = new Uint8Array(s.H);
    const dc = new Uint8Array(s.W);
    dr[(cell / s.W) | 0] = 1;
    dc[cell % s.W] = 1;
    const r = search(s, g, depth + 1, dr, dc);
    if (r) return r;
    if (s.overBudget) return null;
  }
  return null;
}

export const GLOBAL_WORK = 400000;
export const WORK_PER_PUZZLE = 150000;

export function solvePuzzle(puzzle, cap) {
  const s = makeSolver(puzzle);
  // The caller budgets one work pool across the whole set and passes this
  // puzzle's cap. Work-counted, never clock-counted, so runs stay
  // deterministic.
  if (cap !== undefined) {
    s.budget = Math.max(0, cap);
    if (s.budget <= 0) return { grid: s.grid, solved: false, work: 0, nodes: 0, overBudget: true };
  }
  const solved = search(s, s.grid);
  const grid = solved ?? s.grid;
  return { grid, solved: solved !== null, work: s.work, nodes: s.nodes, overBudget: s.overBudget };
}

export function gridText(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  const rows = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    rows.push(row);
  }
  return rows.join('\n') + '\n';
}
