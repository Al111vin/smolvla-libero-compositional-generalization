---
pretty_name: SmolVLA LIBERO Compositional Generalization Benchmark
task_categories:
  - robotics
language:
  - en
tags:
  - robotics
  - libero
  - smolvla
  - vision-language-action
  - lerobot
  - compositional-generalization
  - benchmark
  - imitation-learning
license: other
---

# SmolVLA × LIBERO: Compositional Generalization and Failure Diagnosis

> Research in progress. Historical results below are observations under the
> stated protocols, not evidence that generalization has been solved.

## Research question

Can a vision-language-action policy recombine familiar objects, manipulation
skills and spatial relations into task combinations not present in that
policy's training set? Before answering that question, we need to establish
that the policy can reliably perform tasks it has already seen and that the
training and evaluation pipelines are comparable.

The project uses SmolVLA and LIBERO to study task learning, combination
coverage and failure modes in robotic manipulation. A negative result is
reported as a result, not silently removed from the evaluation.

## Two separate tracks

| Track | Purpose | Boundary |
| --- | --- | --- |
| Native LIBERO-Spatial tasks | Study existing learning performance, variation across seeds and failure cases. | A native task ID is not interchangeable with a custom task ID. |
| Custom compositional benchmark | Study object × skill × spatial combinations under explicitly defined training and test splits. | Held-out claims require verified split isolation and comparable evaluation. |

## Recorded results and current limitations

- **Custom benchmark feasibility:** the project's frozen Gate 5 decision records
  32 of 36 logical tasks as feasible and excludes tasks 15, 17, 33 and 35 from
  the feasible training set. A later independent audit of the default diagnostic
  evidence directory found gaps; the frozen decision should not be presented as
  a complete independent re-verification of all 32 tasks.
- **Dataset collection:** historical project records describe five successful
  demonstrations for each of the 32 included custom tasks, totaling 160
  episodes. These are collection records, not policy success rates.
- **Earlier held-out evaluations:** the existing public README reports 0/150
  for Fold 01 Task 22 and 0/300 for a separate Task 023 evaluation. These are
  separate protocols and should not be combined into a single trial count.
- **Stage E1 seen-task check:** the recorded strict result is 0/50 against a
  registered 28/50 threshold. The cause remains unresolved: a same-protocol
  expert positive control and complete runtime-loading evidence are not yet
  established. This result alone cannot identify a generalization failure or
  prove why the policy failed.
- **Preprocessing diagnostic:** for 25 indexed frames, a candidate using
  fixed full-dataset statistics reproduces all 50 historically recorded state
  minima and maxima exactly. The LeRobot frames and historical HDF5 diagnostic
  were associated by episode and frame indices; their raw state vectors have
  not been directly verified element by element. Matching extrema are not proof
  of all 15 processed values, the historical tensor file actually loaded, or
  the formal evaluation runtime.
- **Provenance gaps:** the versions and task isolation of some historical
  held-out data, and the runtime/API and full training-evaluation recipe parity,
  remain incompletely verified. No aggregate generalization claim follows from
  those records.
- **Next experiments:** Fold 02 and the eight-task design remain locked until
  their applicable requirements are met. No new training or generalization
  claim follows merely from the diagnostic results above.

## Repository guide

- [Historical detailed README](https://github.com/Al111vin/smolvla-libero-compositional-generalization/blob/ec7be648971d921b95d2328e3b8d8ab75d7f5a6d/README.md):
  the previous public snapshot, including its historical protocols and links;
  its status statements should be read as of that snapshot.
- [`scripts/`](scripts/): benchmark preparation, evaluation and diagnostic
  utilities from multiple research stages. Check each script's task namespace,
  data version and assumptions before using it.
- [`results/V4_LOCO_RESULTS.md`](results/V4_LOCO_RESULTS.md): recorded V4
  LOCO results and their experimental scope.
- [`data/training/libero36_feasible_v1/inventory.json`](data/training/libero36_feasible_v1/inventory.json)
  and [`manifest.json`](data/training/libero36_feasible_v1/manifest.json):
  existing lightweight collection metadata, not the raw demonstrations.
- [`requirements.txt`](requirements.txt): a historical environment snapshot;
  it is not a validated one-command setup for every platform.

Some legacy split and coverage scripts describe earlier task sets. Their
outputs are not automatically the current custom32 training or evaluation
split. Check protocol and provenance before drawing comparisons.

## Data and reproducibility

Raw demonstrations and other sensitive research assets are intended to remain
private, not to be added as part of this update. The public repository contains
code and selected lightweight evidence. Access to private material,
environment recreation and full experiment reproduction may require additional
permissions and verification. No dataset, model weight or checkpoint is made
public by this README.

The project prioritizes preserving historical failures, version identifiers,
evaluation denominators and the distinction between diagnostic and formal
results. New experiments require separately defined hypotheses, budgets,
inputs, outputs and success criteria.

## Project status

The project is still in the evidence-reconciliation and learning-capability
diagnosis stage. A bounded same-protocol re-evaluation is a candidate next
step; it has not been performed as part of this README update. Subsequent
training and a formal compositional-generalization matrix remain future work,
subject to the applicable prerequisites and authorization.
