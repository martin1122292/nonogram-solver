// Nonogram solver — own implementation.
//
// Reads every /input/<id>/puzzle.txt and writes /output/<id>/solution.txt
// ('#' filled, '.' empty, one line per row). A puzzle may have several
// solutions; any grid satisfying every clue scores.
//
// Two phases per puzzle:
//   1. Exact: line solving to a fixed point (exact DP per line), full
//      probing at the root, then depth-first search with propagation.
//      Solves the small and medium puzzles outright.
//   2. Simulated annealing (cell flips) for puzzles the exact phase leaves
//      unsolved: energy = sum over rows and columns of min flips to satisfy
//      the clue; a flip's exact delta comes from the line's forward/backward
//      DP tables in O(blocks). Deterministic: budgets are counted in work
//      (line solves / proposals), never wall time; the PRNG is seeded from
//      the puzzle's clues. No randomness, no clock.
//
// Output hygiene: every file under /output is chmod 0644 and every directory
// 0755 before exit (the grader collects outputs as another user).
import { chmodSync, mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Clue = number[];
type Puzzle = { width: number; height: number; rows: Clue[]; cols: Clue[] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const parts = lines[0]!.trim().split(/\s+/).map(Number);
  const width = parts[0]!;
  const height = parts[1]!;
  const clue = (l: string): Clue => {
    const t = l.trim();
    if (t === '' || t === '0') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: Clue[] = [];
  const cols: Clue[] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

function cluesOfLine(cells: Int8Array): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a: number[], b: number[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const buf = new Int8Array(Math.max(W, H));
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) buf[x] = grid[y * W + x];
    if (!sameClue(cluesOfLine(buf.subarray(0, W)), p.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) buf[y] = grid[y * W + x];
    if (!sameClue(cluesOfLine(buf.subarray(0, H)), p.cols[x]!)) return false;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Exact line solver: every placement of the blocks consistent with the known
// cells is considered; a cell is forced where all placements agree.
// Forward/backward DP over (blocks placed, position). Returns false when no
// placement fits (contradiction). Writes the forced value of every cell of
// `line` into `out` (UNKNOWN where placements disagree).
// ---------------------------------------------------------------------------
function solveLine(line: Int8Array, clue: Clue, out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
  const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;

  const fwd = new Uint8Array((k + 1) * (L + 1));
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * (L + 1);
    const prev = (j - 1) * (L + 1);
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * (L + 1) + L] !== 1) return false;

  const bwd = new Uint8Array((k + 1) * (L + 2));
  for (let i = 0; i <= L; i++) bwd[k * (L + 2) + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * (L + 2);
    const next = (j + 1) * (L + 2);
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * (L + 2) + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }

  const canEmpty = new Uint8Array(L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * (L + 1) + c] === 1 && bwd[j * (L + 2) + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  const fillMark = new Int32Array(L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    const prev = j * (L + 1);
    const next = (j + 1) * (L + 2);
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * (L + 2) + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const canFill = run > 0;
    const canBeEmpty = canEmpty[c] === 1;
    if (!canFill && !canBeEmpty) return false;
    out[c] = canFill && canBeEmpty ? UNKNOWN : canFill ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Work budget: counted in line solves, shared across the run, so the search
// is deterministic (no clock, no randomness).
// ---------------------------------------------------------------------------
type Budget = { spent: number; limit: number };
const spent = (b: Budget, n: number): boolean => {
  b.spent += n;
  return b.spent > b.limit;
};

// Propagate line solving to a fixed point. Only dirty lines are re-solved.
// Returns 'solved' | 'stuck' | 'contradiction' | 'out' (budget exhausted).
function propagate(
  p: Puzzle,
  grid: Int8Array,
  b: Budget,
  dirtyRows: Uint8Array | null = null,
  dirtyCols: Uint8Array | null = null,
): string {
  const { width: W, height: H } = p;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (spent(b, 1)) return 'out';
      if (!solveLine(rowBuf, p.rows[y]!, rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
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
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (spent(b, 1)) return 'out';
      if (!solveLine(colBuf, p.cols[x]!, colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

// One trial: set one cell, propagate a copy. Returns the copy + status.
function trial(p: Puzzle, grid: Int8Array, cell: number, value: number, b: Budget): { g: Int8Array; status: string } {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = p;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  return { g, status: propagate(p, g, b, dr, dc) };
}

// Full probing at the root: every unknown cell tried both ways. A value that
// contradicts is ruled out; cells both trials agree on are set. Repeats
// until a full pass moves nothing.
function probe(p: Puzzle, grid: Int8Array, b: Budget): string {
  let status = propagate(p, grid, b);
  if (status !== 'stuck') return status;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(p, grid, cell, FILLED, b);
      if (a.status === 'solved') {
        grid.set(a.g);
        return 'solved';
      }
      if (a.status === 'out') return 'out';
      const bb = trial(p, grid, cell, EMPTY, b);
      if (bb.status === 'solved' && a.status === 'contradiction') {
        grid.set(bb.g);
        return 'solved';
      }
      if (bb.status === 'out') return 'out';
      if (a.status === 'contradiction' && bb.status === 'contradiction') return 'contradiction';
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(bb.g);
        changed = true;
      } else if (bb.status === 'contradiction') {
        grid.set(a.g);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.g[i] !== UNKNOWN && a.g[i] === bb.g[i]) {
            grid[i] = a.g[i]!;
            changed = true;
          }
        }
        if (changed) {
          const r = propagate(p, grid, b);
          if (r !== 'stuck') return r;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// Branch cell: first unknown cell of the row or column with the fewest
// unknown cells (most constrained line first).
function branchCell(p: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// Depth-first search with propagation at every node (no probing inside:
// probing is far too dear per node on the large puzzles). Iterative, so deep
// trees cannot overflow the call stack. Returns a solved grid, or null when
// the budget ran out.
function search(p: Puzzle, start: Int8Array, b: Budget): Int8Array | null {
  type Frame = { grid: Int8Array; cell: number; triedFilled: boolean };
  const stack: Frame[] = [];
  let grid = start;
  for (;;) {
    const status = propagate(p, grid, b);
    if (status === 'solved') return grid;
    if (status === 'contradiction' || status === 'out') {
      let back = false;
      while (stack.length > 0) {
        const f = stack[stack.length - 1]!;
        if (!f.triedFilled) {
          f.triedFilled = true;
          grid = f.grid.slice();
          grid[f.cell] = EMPTY;
          back = true;
          break;
        }
        stack.pop();
      }
      if (!back) return null;
      continue;
    }
    const cell = branchCell(p, grid);
    if (cell < 0) return verify(p, grid) ? grid : null;
    stack.push({ grid: grid.slice(), cell, triedFilled: false });
    grid = grid.slice();
    grid[cell] = FILLED;
  }
}

// Exact phase for one puzzle. Returns {grid, solved}.
function solveExact(p: Puzzle, b: Budget): { grid: Int8Array; solved: boolean } {
  const grid = new Int8Array(p.width * p.height);
  const status = propagate(p, grid, b);
  if (status === 'solved') return { grid, solved: true };
  if (status === 'stuck') {
    const g = grid.slice();
    const ps = probe(p, g, b);
    if (ps === 'solved') return { grid: g, solved: true };
    if (ps === 'stuck') {
      const found = search(p, g, b);
      if (found) return { grid: found, solved: true };
      return { grid: g, solved: false };
    }
    return { grid: g, solved: false };
  }
  return { grid, solved: false };
}

// ---------------------------------------------------------------------------
// Simulated annealing (cell flips) for puzzles the exact phase leaves open.
// Energy = sum over rows and columns of min flips to satisfy the clue.
// A flip's exact delta comes from the line's forward/backward DP tables:
// with cfNew / cfOld the min flips forcing the cell to its new / old value,
// newVal = min(cfNew - 1, cfOld + 1) and oldVal = the line's current value,
// so one costForced call per line gives the delta (-1, 0 or +1).
// ---------------------------------------------------------------------------
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return function (): number {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// A line's min-flips DP tables, recomputed when its string changes.
class LineDP {
  L: number;
  fwd: Float64Array;
  bwd: Float64Array;
  fillPref: Float64Array;
  value: number;
  constructor(L: number, maxK: number) {
    this.L = L;
    this.fwd = new Float64Array((maxK + 1) * (L + 1));
    this.bwd = new Float64Array((maxK + 1) * (L + 1));
    this.fillPref = new Float64Array(L + 1);
    this.value = 0;
  }
  compute(s: Uint8Array, clue: Clue): number {
    const L = this.L;
    const k = clue.length;
    const W1 = L + 1;
    const { fwd, bwd, fillPref } = this;
    for (let i = 0; i < L; i++) fillPref[i + 1] = fillPref[i] + s[i]!;
    fwd.fill(Infinity);
    for (let i = 0; i <= L; i++) fwd[i] = fillPref[i]!;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * W1;
      const prev = (j - 1) * W1;
      for (let i = 1; i <= L; i++) {
        let best = fwd[base + i - 1]! + s[i - 1]!;
        const st = i - len;
        if (st >= 0) {
          const sep = st >= 1 ? fwd[prev + st - 1]! + s[st - 1]! : j === 1 ? 0 : Infinity;
          const cand = sep + (i - st - (fillPref[i]! - fillPref[st]!));
          if (cand < best) best = cand;
        }
        fwd[base + i] = best;
      }
    }
    bwd.fill(Infinity);
    for (let i = 0; i <= L; i++) bwd[k * W1 + i] = fillPref[L]! - fillPref[i]!;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * W1;
      const next = (j + 1) * W1;
      for (let i = L - 1; i >= 0; i--) {
        let best = bwd[base + i + 1]! + s[i]!;
        const e = i + len;
        if (e <= L) {
          const sep = e < L ? bwd[next + e + 1]! + s[e]! : j === k - 1 ? 0 : Infinity;
          const cand = (e - i - (fillPref[e]! - fillPref[i]!)) + sep;
          if (cand < best) best = cand;
        }
        bwd[base + i] = best;
      }
    }
    this.value = fwd[k * W1 + L]!;
    return this.value;
  }
  // Min flips to satisfy the clue with cell r forced to v (0/1).
  costForced(s: Uint8Array, clue: Clue, r: number, v: number): number {
    const L = this.L;
    const k = clue.length;
    const W1 = L + 1;
    const { fwd, bwd, fillPref } = this;
    if (v === 0) {
      let be = Infinity;
      for (let j = 0; j <= k; j++) {
        const cand = fwd[j * W1 + r]! + s[r]! + bwd[j * W1 + r + 1]!;
        if (cand < be) be = cand;
      }
      return be;
    }
    let bf = Infinity;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let a = Math.max(0, r - len + 1); a <= Math.min(r, L - len); a++) {
        const e = a + len;
        const left = a === 0 ? (j === 0 ? 0 : Infinity) : fwd[j * W1 + a - 1]! + s[a - 1]!;
        if (left === Infinity) continue;
        const right = e === L ? (j === k - 1 ? 0 : Infinity) : bwd[(j + 1) * W1 + e + 1]! + s[e]!;
        if (right === Infinity) continue;
        const cand = left + (e - a - (fillPref[e]! - fillPref[a]!)) + right;
        if (cand < bf) bf = cand;
      }
    }
    return bf;
  }
}

function solveAnneal(p: Puzzle, maxProps: number): { grid: Int8Array; solved: boolean } {
  const { width: W, height: H, rows, cols } = p;
  let seed = 13579;
  for (const c of [...rows, ...cols]) for (const v of c) seed = (seed * 31 + v) >>> 0;
  const rnd = mulberry32(seed);
  const maxK = Math.max(...cols.map((c) => c.length), ...rows.map((c) => c.length));
  // Initial density from the clues (fraction of cells the clues fill).
  let filled = 0;
  for (const c of rows) for (const v of c) filled += v;
  const density = Math.min(0.7, Math.max(0.3, filled / (W * H)));
  const grid = new Uint8Array(W * H);
  for (let i = 0; i < grid.length; i++) grid[i] = rnd() < density ? 1 : 0;
  const colBuf = new Uint8Array(H);
  const getCol = (x: number): Uint8Array => {
    for (let y = 0; y < H; y++) colBuf[y] = grid[y * W + x]!;
    return colBuf;
  };
  const rowDP = rows.map(() => new LineDP(W, maxK));
  const colDP = cols.map(() => new LineDP(H, maxK));
  let E = 0;
  for (let y = 0; y < H; y++) E += rowDP[y]!.compute(grid.subarray(y * W, (y + 1) * W), rows[y]!);
  for (let x = 0; x < W; x++) E += colDP[x]!.compute(getCol(x), cols[x]!);
  let bestE = E;
  let bestGrid = grid.slice();
  let T = 1.0;
  const cool = Math.pow(0.05 / 1.0, 1 / Math.max(1, maxProps));
  const reheatEvery = 150000;
  let sinceBest = 0;
  let props = 0;
  while (E > 0 && props < maxProps) {
    props++;
    // A random violated line, then a random cell in it.
    let isRow = rnd() < 0.5;
    let li = -1;
    let liIsRow = isRow;
    for (let t = 0; t < 8; t++) {
      liIsRow = isRow;
      if (isRow) {
        li = Math.floor(rnd() * H);
        if (rowDP[li]!.value > 0) break;
      } else {
        li = Math.floor(rnd() * W);
        if (colDP[li]!.value > 0) break;
      }
      isRow = !isRow;
    }
    isRow = liIsRow;
    let y: number;
    let x: number;
    if (isRow) {
      y = li;
      x = Math.floor(rnd() * W);
    } else {
      x = li;
      y = Math.floor(rnd() * H);
    }
    const idx = y * W + x;
    const cur = grid[idx]!;
    const nv = 1 - cur;
    const cfR = rowDP[y]!.costForced(grid.subarray(y * W, (y + 1) * W), rows[y]!, x, nv);
    const dRow = cfR === rowDP[y]!.value ? -1 : cfR === rowDP[y]!.value + 1 ? 0 : 1;
    const cfC = colDP[x]!.costForced(getCol(x), cols[x]!, y, nv);
    const dCol = cfC === colDP[x]!.value ? -1 : cfC === colDP[x]!.value + 1 ? 0 : 1;
    const delta = dRow + dCol;
    if (delta <= 0 || rnd() < Math.exp(-delta / T)) {
      grid[idx] = nv;
      rowDP[y]!.compute(grid.subarray(y * W, (y + 1) * W), rows[y]!);
      colDP[x]!.compute(getCol(x), cols[x]!);
      E += delta;
      if (E < bestE) {
        bestE = E;
        bestGrid = grid.slice();
        sinceBest = 0;
      }
    }
    T *= cool;
    sinceBest++;
    if (sinceBest > reheatEvery) {
      T = 1.0;
      sinceBest = 0;
    }
  }
  if (bestE === 0) {
    const g = new Int8Array(W * H);
    for (let i = 0; i < g.length; i++) g[i] = bestGrid[i] === 1 ? FILLED : EMPTY;
    if (verify(p, g)) return { grid: g, solved: true };
  }
  const g = new Int8Array(W * H);
  for (let i = 0; i < g.length; i++) g[i] = bestGrid[i] === 1 ? FILLED : EMPTY;
  return { grid: g, solved: false };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// ---------------------------------------------------------------------------
// Main: work budgets shared by the whole set (counts, never the clock).
// Exact phase first (smallest puzzles first, cheap wins banked early); then
// annealing on the puzzles still unsolved, smallest first. Every instance
// always gets a well-formed answer file, solved or not.
// ---------------------------------------------------------------------------
const INPUT = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Total exact work for the set, in line solves (measured locally at roughly
// 40us a solve: 300k solves is about 12s of wall, far inside the 60s wall
// budget for the set). Annealing: 800k proposals in all, at most 400k on one
// puzzle (measured at roughly 90k proposals a second: about 9s).
const EXACT_BUDGET = 300000;
const EXACT_PER_PUZZLE = 120000;
const ANNEAL_TOTAL = 800000;
const ANNEAL_PER_PUZZLE = 400000;

const ids = readdirSync(INPUT).sort();
const puzzles: { id: string; p: Puzzle }[] = [];
for (const id of ids) {
  try {
    puzzles.push({ id, p: parsePuzzle(readFileSync(join(INPUT, id, 'puzzle.txt'), 'utf8')) });
  } catch {
    // No readable puzzle: still write a degenerate answer below.
  }
}
puzzles.sort((a, b2) => a.p.width * a.p.height - b2.p.width * b2.p.height);

const exactBudget: Budget = { spent: 0, limit: EXACT_BUDGET };
const results = new Map<string, string>();
const unsolved: { id: string; p: Puzzle }[] = [];

for (const { id, p } of puzzles) {
  const share = Math.min(EXACT_PER_PUZZLE, EXACT_BUDGET - exactBudget.spent);
  const local: Budget = { spent: 0, limit: Math.max(0, share) };
  const r = solveExact(p, local);
  exactBudget.spent += local.spent;
  if (r.solved) {
    results.set(id, gridText(p, r.grid));
  } else {
    unsolved.push({ id, p });
    results.set(id, gridText(p, r.grid));
  }
}

let annealLeft = ANNEAL_TOTAL;
for (const { id, p } of unsolved) {
  if (annealLeft <= 0) break;
  const props = Math.min(ANNEAL_PER_PUZZLE, annealLeft);
  const r = solveAnneal(p, props);
  annealLeft -= props;
  if (r.solved) results.set(id, gridText(p, r.grid));
}

// Write every answer (and a degenerate one for any id we could not parse).
for (const id of ids) {
  const dir = join(OUTPUT, id);
  mkdirSync(dir, { recursive: true });
  const text = results.get(id) ?? '.\n';
  const file = join(dir, 'solution.txt');
  writeFileSync(file, text);
  chmodSync(file, 0o644);
  chmodSync(dir, 0o755);
}
