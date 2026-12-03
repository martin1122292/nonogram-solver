# Nonogram solver

One program (`main.ts`, Node 22) that answers every instance of a set in one
run: it reads `/input/<id>/puzzle.txt` and writes `/output/<id>/solution.txt`
(`#` filled, `.` empty, one line per row). Any grid satisfying every clue
counts; a puzzle may have several solutions.

## Method

Two phases per puzzle, smallest first:

1. **Exact** — line solving to a fixed point (every placement of a line's
   blocks considered with a forward/backward DP, cells forced where all
   placements agree), full probing at the root (each unknown cell tried both
   ways; a value that contradicts is ruled out), then depth-first search
   with propagation, branching on the most constrained line. This solves
   the small and medium puzzles outright.
2. **Simulated annealing** (cell flips) for puzzles the exact phase leaves
   open: energy = sum over rows and columns of min flips to satisfy the
   clue. A flip's exact delta comes from the line's forward/backward DP
   tables in O(blocks), so millions of proposals are affordable.

## Determinism and budgets

All budgets are counted in work, never wall time: line solves for the exact
phase, proposals for annealing. The annealing PRNG is seeded from the
puzzle's clues. Two runs on the same set produce identical bytes.

## Local results (practice set, `grade-local --driver process`)

- Score **600,000** (6 of 10 instances solved; the house baseline scores
  200,000), all 10 instances answered in format, both executions
  deterministic, ~17.5 s of the 60 s wall budget.
- On two freshly drawn sets from the kit's generator the same entry scored
  700,000 and 600,000 (annealing solved one 60–70 puzzle in the first set).

## Run locally

```sh
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
