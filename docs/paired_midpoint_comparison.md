# Paired midpoint comparison

`scripts/compare_midpoint_outcomes_v1.py` compares two mappings of strict
built-in Python integer IDs 0–19 to Python `bool` outcomes. It reports
descriptive gains and losses and a two-sided exact McNemar p-value. It requires
Python 3.8+ and uses only the standard library.

NumPy integer scalar keys and custom `int` subclasses are rejected rather than
silently converted. Callers must validate and convert IDs before building the
mapping if their data use those types.

## Pairing and provenance

Matching numeric labels **do not establish matching states**. Before calling
the function, independently verify each pair's initial-state identity, task
namespace, checkpoints, dataset and evaluator versions, seed mapping, and
compatible evaluation settings. Preserve the source of those checks. A dict
cannot reveal duplicated records that were discarded before the call.

The exact McNemar result is meaningful only when the paired comparison and
cross-pair independence assumptions are appropriate. It does not automatically
promote checkpoints, replace a progression gate or establish a causal claim;
the corresponding return fields are fixed descriptive flags, not proofs.
Gains and losses include IDs and can be sensitive when derived from real runs.
The included tests use synthetic booleans only.

## Tests

From the repository root, run either `PYTHONNOUSERSITE=1 python3 -B -m unittest
discover -v` or `PYTHONNOUSERSITE=1 python3 -B -m unittest discover -s tests
-v`. These synthetic tests do not run a simulation or establish a policy result.
