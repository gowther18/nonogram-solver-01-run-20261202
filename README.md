# Nonogram solver — make.fun bounty entry

Solver for the make.fun bounty "Build the best nonogram solver, 2 December 2026"
(nonogram-solver-01-run-20261202).

`main.ts` reads ten puzzles from `/input/i001..i010/puzzle.txt` and writes a
clue-satisfying grid for each to `/output/<id>/solution.txt`.

Approach: exact line DP with incremental propagation, belief propagation over
lines with exact weighted marginals, trail-based DFS with conflict-directed
backjumping and probing, large-neighbourhood search, and a CDCL SAT solver with
an automaton encoding per line — all under one deterministic work budget so two
executions write identical bytes. A format-valid fallback grid is written for
every puzzle before search starts.

Practice result: 1,000,000 points (10/10 puzzles solved) against the house
line-guess baseline's 200,000.
