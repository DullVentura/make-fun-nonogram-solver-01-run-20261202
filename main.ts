// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
// One program answers all 10 instances of a set. Strategy:
//  - exact line DP propagated to a fixed point, probing + branching DFS
//    (solver.mjs) for the small instances, which it cracks fast;
//  - ADMM consensus (divide-and-concur with dual decay, admm.mjs) for the
//    large instances line solving cannot finish: row projections and column
//    projections of the nearest valid placement, averaged with duals that
//    accumulate the disagreement and decay by rho each round.
// Every budget is counted in work (line solves / ADMM iterations), never
// in wall-clock time, so two executions write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { FILLED, gridText, makeSolver, parsePuzzle, propagate, solvePuzzle } from './solver.mjs';
import { admmSolve } from './admm.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ADMM iterations shared across the whole set (deterministic work budget).
// Worst case: ~10,000 iters x ~2 ms + exact phase ~2.5 s, well inside 60 s.
const ADMM_BUDGET = 10000;
const shared = { remaining: ADMM_BUDGET };

// One ADMM restart per pass: every unsolved big puzzle gets its turn
// before any puzzle gets a second restart, so a stubborn puzzle can never
// starve the rest of the set. (seed, cap, rho) per pass.
const PASSES = [
  { seed: 1000, cap: 2000, rho: 0.99 },
  { seed: 8919, cap: 2000, rho: 0.98 },
  { seed: 50000, cap: 3000, rho: 0.995 },
  { seed: 57819, cap: 3000, rho: 0.98 },
];

const ids = readdirSync(I).sort();
const puzzles = [];
for (const id of ids) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const s = makeSolver(puzzle);
  s.budget = 150000;
  const st = propagate(s, s.grid);
  let grid = s.grid;
  let solved = st === 'solved';
  // Small instances: exact search cracks them (v1 behaviour).
  if (!solved && Math.max(puzzle.width, puzzle.height) <= 50) {
    const r = solvePuzzle(puzzle, 150000);
    solved = r.solved;
    grid = r.grid;
  }
  puzzles.push({ id, puzzle, fixed: s.grid, grid, solved });
}
// Large instances (or anything exact search left unsolved): ADMM passes.
for (const pass of PASSES) {
  if (shared.remaining <= 0) break;
  for (const p of puzzles) {
    if (p.solved || shared.remaining <= 0) continue;
    const a = admmSolve(p.puzzle, p.fixed, pass.seed, pass.cap, pass.rho, shared, 'rand');
    if (a.solved) {
      p.solved = true;
      const g = new Int8Array(p.grid.length);
      for (let i = 0; i < p.grid.length; i++) g[i] = a.grid[i] ? FILLED : 0;
      p.grid = g;
    }
  }
}
for (const p of puzzles) {
  mkdirSync(join(O, p.id), { recursive: true });
  writeFileSync(join(O, p.id, 'solution.txt'), gridText(p.puzzle, p.grid));
}
