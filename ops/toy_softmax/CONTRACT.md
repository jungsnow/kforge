### What the kernel computes

`kernel.py` defines `softmax_rows(x)`: for a list of rows (each a non-empty list of floats), return the list of
`exp(v - max(row)) / sum(exp(w - max(row)) for w in row)` for every value `v` of every row, as new lists of floats.

- Plain Python only. `import math` is the only import allowed. The evaluator rejects anything else.
- Values can be large (|v| up to 1000), so subtract the row maximum before exponentiating.
- Results must match a float64 reference within 1e-12 relative error per element.

### What you are measured on

Wall time of 20 calls on random rows of 256 and 64 values (64 and 512 rows). Other shapes are checked before
anything is promoted.
