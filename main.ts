// Nonogram solver — exact DP line solver + queue propagation + full-pass
// failed-literal probing + step-budgeted DFS.
//
// Determinism: every budget is counted in line-solve steps. No clock, no
// randomness, no environment reads except the standard input/output dirs
// (same interface as the kit starter). Two runs on the same set are
// byte-identical by construction.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// ---------------------------------------------------------------------------
// Line solver.
//
// cells: Int8Array length n, -1 unknown / 0 empty / 1 filled.
// clue: block lengths for the line.
// forced: scratch Int8Array length n, filled with the forced value of every
//   cell (-1 where the line does not determine the cell).
// fwd/bwd: scratch Uint8Array of (n+1)*(m+1).
// pf: scratch Int32Array of n+1, prefix counts of "can be filled".
// Returns 0 when the line is consistent, -1 on contradiction.
//
// fwd[i][k] = the first k blocks fit inside cells [0, i).
// bwd[i][k] = blocks k..m-1 fit inside cells [i, n).
// A cell can be empty iff some split k has fwd[j][k] && bwd[j+1][k]; it can
// be filled iff some block covers it with valid separators on both sides.
function solveLine(
  clue: number[],
  cells: Int8Array,
  n: number,
  forced: Int8Array,
  fwd: Uint8Array,
  bwd: Uint8Array,
  pf: Int32Array,
): number {
  const m = clue.length;
  const W = m + 1;
  pf[0] = 0;
  for (let i = 0; i < n; i++) pf[i + 1] = pf[i] + (cells[i] !== 0 ? 1 : 0);

  for (let k = 0; k <= m; k++) fwd[k] = k === 0 ? 1 : 0;
  for (let i = 1; i <= n; i++) {
    const base = i * W;
    const prev = (i - 1) * W;
    fwd[base] = cells[i - 1] !== 1 && fwd[prev] ? 1 : 0;
    for (let k = 1; k <= m; k++) {
      let v = 0;
      if (cells[i - 1] !== 1 && fwd[prev + k]) {
        v = 1;
      } else {
        const b = clue[k - 1];
        if (i >= b && pf[i] - pf[i - b] === b) {
          if (i - b === 0) {
            if (k === 1) v = 1;
          } else if (cells[i - b - 1] !== 1 && fwd[(i - b - 1) * W + (k - 1)]) {
            v = 1;
          }
        }
      }
      fwd[base + k] = v;
    }
  }

  for (let k = 0; k <= m; k++) bwd[n * W + k] = k === m ? 1 : 0;
  for (let i = n - 1; i >= 0; i--) {
    const base = i * W;
    const next = (i + 1) * W;
    bwd[base + m] = cells[i] !== 1 && bwd[next + m] ? 1 : 0;
    for (let k = m - 1; k >= 0; k--) {
      let v = 0;
      if (cells[i] !== 1 && bwd[next + k]) {
        v = 1;
      } else {
        const b = clue[k];
        if (i + b <= n && pf[i + b] - pf[i] === b) {
          if (i + b === n) {
            if (k === m - 1) v = 1;
          } else if (cells[i + b] !== 1 && bwd[(i + b + 1) * W + (k + 1)]) {
            v = 1;
          }
        }
      }
      bwd[base + k] = v;
    }
  }

  if (!fwd[n * W + m]) return -1;

  for (let j = 0; j < n; j++) {
    if (cells[j] !== -1) {
      forced[j] = cells[j];
      continue;
    }
    let canEmpty = 0;
    for (let k = 0; k <= m; k++) {
      if (fwd[j * W + k] && bwd[(j + 1) * W + k]) {
        canEmpty = 1;
        break;
      }
    }
    let canFill = 0;
    outer: for (let b = 0; b < m; b++) {
      const len = clue[b];
      const sMin = j - len + 1 < 0 ? 0 : j - len + 1;
      for (let s = sMin; s <= j; s++) {
        if (s + len > n) continue;
        if (pf[s + len] - pf[s] !== len) continue;
        if (s === 0) {
          if (b !== 0) continue;
        } else if (cells[s - 1] === 1 || !fwd[(s - 1) * W + b]) {
          continue;
        }
        const e = s + len;
        if (e === n) {
          if (b + 1 !== m) continue;
        } else if (cells[e] === 1 || !bwd[(e + 1) * W + (b + 1)]) {
          continue;
        }
        canFill = 1;
        break outer;
      }
    }
    if (!canEmpty && !canFill) return -1;
    forced[j] = !canEmpty ? 1 : !canFill ? 0 : -1;
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Puzzle solver: propagation queue, probing, DFS. All search is charged
// against one per-puzzle step budget (counted in solveLine calls).

const ST_OK = 0;
const ST_SOLVED = 1;
const ST_CONTRA = -1;
const ST_BUDGET = -2;

class Solver {
  W: number;
  H: number;
  rowClues: number[][];
  colClues: number[][];
  budget: number;
  steps = 0;
  aborted = false;

  // Scratch buffers, sized for the longest line / most blocks.
  lineCells: Int8Array;
  forced: Int8Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  pf: Int32Array;
  inQ: Uint8Array;
  queue: number[];

  constructor(W: number, H: number, rowClues: number[][], colClues: number[][]) {
    this.W = W;
    this.H = H;
    this.rowClues = rowClues;
    this.colClues = colClues;
    const maxN = W > H ? W : H;
    let maxM = 0;
    for (const c of rowClues) if (c.length > maxM) maxM = c.length;
    for (const c of colClues) if (c.length > maxM) maxM = c.length;
    this.budget = 150000 + 100 * W * H;
    this.lineCells = new Int8Array(maxN);
    this.forced = new Int8Array(maxN);
    this.fwd = new Uint8Array((maxN + 1) * (maxM + 1));
    this.bwd = new Uint8Array((maxN + 1) * (maxM + 1));
    this.pf = new Int32Array(maxN + 1);
    this.inQ = new Uint8Array(W + H);
    this.queue = [];
  }

  // Propagate on grid g (mutated in place). seed: 'all' for a fresh grid, or
  // a list of line ids (rows 0..H-1, cols H..H+W-1) that may have changed.
  // Returns [status, unknownCount].
  propagate(g: Int8Array, unk: number, seed: 'all' | number[]): [number, number] {
    const { W, H } = this;
    this.inQ.fill(0);
    this.queue.length = 0;
    let qh = 0;
    if (seed === 'all') {
      for (let i = 0; i < W + H; i++) {
        this.queue.push(i);
        this.inQ[i] = 1;
      }
    } else {
      for (const id of seed) {
        if (!this.inQ[id]) {
          this.queue.push(id);
          this.inQ[id] = 1;
        }
      }
    }
    while (qh < this.queue.length) {
      const id = this.queue[qh++];
      this.inQ[id] = 0;
      if (id < H) {
        // Row id.
        const r = id;
        for (let j = 0; j < W; j++) this.lineCells[j] = g[r * W + j];
        if (++this.steps > this.budget) return [ST_BUDGET, unk];
        if (solveLine(this.rowClues[r], this.lineCells, W, this.forced, this.fwd, this.bwd, this.pf) < 0) {
          return [ST_CONTRA, unk];
        }
        for (let j = 0; j < W; j++) {
          const v = this.forced[j];
          if (v !== -1 && g[r * W + j] === -1) {
            g[r * W + j] = v;
            unk--;
            const cid = H + j;
            if (!this.inQ[cid]) {
              this.queue.push(cid);
              this.inQ[cid] = 1;
            }
          }
        }
      } else {
        // Column id - H.
        const c = id - H;
        for (let i = 0; i < H; i++) this.lineCells[i] = g[i * W + c];
        if (++this.steps > this.budget) return [ST_BUDGET, unk];
        if (solveLine(this.colClues[c], this.lineCells, H, this.forced, this.fwd, this.bwd, this.pf) < 0) {
          return [ST_CONTRA, unk];
        }
        for (let i = 0; i < H; i++) {
          const v = this.forced[i];
          if (v !== -1 && g[i * W + c] === -1) {
            g[i * W + c] = v;
            unk--;
            if (!this.inQ[i]) {
              this.queue.push(i);
              this.inQ[i] = 1;
            }
          }
        }
      }
      if (unk === 0) return [ST_SOLVED, 0];
    }
    return [ST_OK, unk];
  }

  // One full probing pass over every unknown cell, most-constrained lines
  // first. Returns [status, unknownCount]; status ST_SOLVED / ST_OK /
  // ST_CONTRA (should not happen on a consistent grid) / ST_BUDGET.
  probePass(g: Int8Array, unk: number): [number, number] {
    const { W, H } = this;
    const rowUnk = new Int32Array(H);
    const colUnk = new Int32Array(W);
    for (let i = 0; i < H; i++) {
      for (let j = 0; j < W; j++) {
        if (g[i * W + j] === -1) {
          rowUnk[i]++;
          colUnk[j]++;
        }
      }
    }
    const cells: number[] = [];
    for (let idx = 0; idx < W * H; idx++) {
      if (g[idx] === -1) cells.push(idx);
    }
    cells.sort((a, b) => {
      const sa = rowUnk[(a / W) | 0] + colUnk[a % W];
      const sb = rowUnk[(b / W) | 0] + colUnk[b % W];
      return sa !== sb ? sa - sb : a - b;
    });
    for (const idx of cells) {      if (g[idx] !== -1) continue;
      const r = (idx / W) | 0;
      const c = idx % W;
      for (const v of [1, 0]) {
        const trial = g.slice();
        trial[idx] = v;
        const [st] = this.propagate(trial, unk - 1, [r, H + c]);
        if (st === ST_BUDGET) return [ST_BUDGET, unk];
        if (st === ST_CONTRA) {
          // v is impossible: the cell must be the opposite value.
          g[idx] = 1 - v;
          unk--;
          const [st2, u2] = this.propagate(g, unk, [r, H + c]);
          if (st2 === ST_BUDGET) return [ST_BUDGET, u2];
          if (st2 === ST_CONTRA) return [ST_CONTRA, u2];
          if (st2 === ST_SOLVED) return [ST_SOLVED, 0];
          unk = u2;
          break;
        }
        if (st === ST_SOLVED) {
          g.set(trial);
          return [ST_SOLVED, 0];
        }
      }
      if (this.steps > this.budget) return [ST_BUDGET, unk];
    }
    return [ST_OK, unk];
  }

  // Depth-first search with propagation at every node. Branch on the unknown
  // cell of the most-constrained row (fewest unknowns), breaking ties by the
  // most-constrained column, then lowest index. Returns a solved grid or null.
  dfs(g: Int8Array, unk: number): Int8Array | null {
    const { W, H } = this;
    const [st, u] = this.propagate(g, unk, 'all');
    if (st === ST_SOLVED) return g;
    if (st === ST_CONTRA) return null;
    if (st === ST_BUDGET) {
      this.aborted = true;
      return null;
    }
    unk = u;
    // Pick the branching cell.
    let bestRow = -1;
    let bestRowUnk = 1e9;
    for (let i = 0; i < H; i++) {
      let n = 0;
      for (let j = 0; j < W; j++) if (g[i * W + j] === -1) n++;
      if (n > 0 && n < bestRowUnk) {
        bestRowUnk = n;
        bestRow = i;
      }
    }
    if (bestRow < 0) return g;
    let bestCol = -1;
    let bestColUnk = 1e9;
    for (let j = 0; j < W; j++) {
      if (g[bestRow * W + j] !== -1) continue;
      let n = 0;
      for (let i = 0; i < H; i++) if (g[i * W + j] === -1) n++;
      if (n < bestColUnk) {
        bestColUnk = n;
        bestCol = j;
      }
    }
    const idx = bestRow * W + bestCol;
    for (const v of [1, 0]) {
      const child = g.slice();
      child[idx] = v;
      const res = this.dfs(child, unk - 1);
      if (res) return res;
      if (this.aborted) return null;
    }
    return null;
  }

  solve(): Int8Array {
    const { W, H } = this;
    const g = new Int8Array(W * H).fill(-1);
    let unk = W * H;
    let [st, u] = this.propagate(g, unk, 'all');
    unk = u;
    if (st === ST_SOLVED) return g;
    if (st === ST_CONTRA || st === ST_BUDGET) return g;
    // Full-pass probing until a pass forces nothing new. A first pass that
    // forces almost nothing means the puzzle is in the hard regime: probing
    // and single-cell DFS cannot finish it, so stop early and keep the run
    // fast instead of burning the whole budget on it.
    for (let pass = 0; pass < 8; pass++) {
      const before = unk;
      const [pst, pu] = this.probePass(g, unk);
      unk = pu;
      if (pst === ST_SOLVED) return g;
      if (pst === ST_CONTRA || pst === ST_BUDGET) return g;
      if (pass === 0 && before - unk < 10 && unk > 300) return g;
      if (unk === before) break;
    }
    // DFS only stands a chance from a nearly-solved grid; from thousands of
    // unknowns it is a hopeless tree, so answer best-effort instead.
    if (unk > 300) return g;
    const res = this.dfs(g, unk);
    if (res) return res;
    return g;
  }
}

// ---------------------------------------------------------------------------
// Driver: one run answers every instance under the input dir.

function parsePuzzle(text: string): { W: number; H: number; rowClues: number[][]; colClues: number[][] } {
  const lines = text.split('\n');
  const [W, H] = lines[0].trim().split(/\s+/).map(Number);
  const parseClue = (s: string | undefined): number[] => {
    const t = (s ?? '').trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rowClues: number[][] = [];
  for (let i = 0; i < H; i++) rowClues.push(parseClue(lines[1 + i]));
  const colClues: number[][] = [];
  for (let j = 0; j < W; j++) colClues.push(parseClue(lines[1 + H + j]));
  return { W, H, rowClues, colClues };
}

for (const id of readdirSync(INPUT).sort()) {
  const text = readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8');
  const { W, H, rowClues, colClues } = parsePuzzle(text);
  const solver = new Solver(W, H, rowClues, colClues);
  const grid = solver.solve();
  const rows: string[] = [];
  for (let i = 0; i < H; i++) {
    let line = '';
    for (let j = 0; j < W; j++) line += grid[i * W + j] === 1 ? '#' : '.';
    rows.push(line);
  }
  mkdirSync(join(OUTPUT, id), { recursive: true });
  writeFileSync(join(OUTPUT, id, 'solution.txt'), rows.join('\n') + '\n');
}
