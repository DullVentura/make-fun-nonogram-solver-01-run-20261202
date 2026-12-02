// Nonogram solver for make.fun's "Build the best nonogram solver, 2 December 2026".
// One program answers all 10 instances of a set. See solver.mjs for the
// strategy: exact line DP, propagation to a fixed point, probing, and
// placement-branching depth-first search under a work budget (never the
// clock), so two executions write the same bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { GLOBAL_WORK, gridText, parsePuzzle, solvePuzzle } from './solver.mjs';

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const shared = { remaining: GLOBAL_WORK };
const ids = readdirSync(I).sort();
// Keep a small reserve (500 work each) for the puzzles still to come, so a
// hard puzzle can never starve the rest even of a propagation-only attempt.
for (let n = 0; n < ids.length; n++) {
  const id = ids[n];
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const reserve = 500 * (ids.length - n - 1);
  const cap = Math.min(150000, Math.max(0, shared.remaining - reserve));
  const { grid, work } = solvePuzzle(puzzle, cap);
  shared.remaining = Math.max(0, shared.remaining - work);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
