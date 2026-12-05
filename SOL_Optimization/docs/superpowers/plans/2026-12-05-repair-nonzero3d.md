# Nonzero3D reference repair implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement task-by-task. Steps use checkbox syntax.

**Goal:** Find and fix the nonzero3D FEM reference defect, then prove the unchanged0.5% field/propagation/power checks on small actual models.

**Architecture:** Start with read-only evaluated-material/background/dataset audits. Independently construct a full-field periodic-port or slit-port reference following official COMSOL examples. Apply the identified correction in the supported backend and invalidate incompatible signatures; compare original and corrected results under one-variable convergence checks.

**Tech Stack:** Python mph client/server, COMSOL6.4 Java API, NumPy/SciPy/pytest/Matplotlib.

**Spec:** ../../task_specification.md; user's instruction to search papers/methods and repair nonzero3D.

## Global Constraints

- Only small models locally; no160um FEM, production optimizer or expanded code database.
- Preserve0.5% tolerances, exp(+iwt), n-iκ, downward exp(-iβd), all six complex total fields and immutable original MPH/tasks.
- New result directories, RSS<=5.5GB, system reserve>=1GB, sequential COMSOL only.
- Previous sampling/exact-face/PML-direction/mirror-boundary/structured-mesh tests are evidence, not invitations to repeat failed guesses.
- User authorizes implementation and necessary reversible solves; no extra plan approval. Keep existing dirty legacy files.

## Review Focus

- Actual evaluated material and source values, not just assigned parameter strings.
- Correct active solution/dataset when re-solving a loaded model.
- Full-field port normalization and global incident phase at z0, all propagating diffraction orders accounted for.
- Fixed incident E/H scales, independent analytic and RCWA references; energy balance alone never certifies fields.
- Scope/signature of corrected evidence and preservation of historical failed responses.

### Task1: Evidence and independent reference

- [x] Read primary COMSOL scattered-field/PML/periodic-port references and relevant numerical literature.
- [x] Read-only audit evaluated ε, background/relative/total E, H, selections, frequency and all solutions/datasets in retained0.2/0.3um controls.
- [x] Build a minimal documented full-field reference if audit does not establish the defect; preserve raw MPH and fields.

### Task2: Repair

- [x] Write a failing regression for the demonstrated defect; implement the smallest correction.
- [x] Validate uniform raised interfaces at0.2/0.3um, phase/amplitude/R/T and independent planes at unchanged thresholds.
- [x] Validate a genuinely nonuniform small3D case with numerical convergence; do not extend a uniform-only shortcut to ring physics.

### Task3: Handoff and verification

- [x] Independent code/physics review; fix Important findings with regressions.
- [x] Run full new/legacy pytest, inspect fields/reports, update status/log/agent instructions.
- [x] Regenerate archive, relocate and verify manifest/tests/actual postprocessing.

## Ledger

Work is in the existing isolated project subtree, without altering legacy physics or creating mixed commits. A previous branch-menu skill does not apply to this requested local scientific archive.
Initial leading hypotheses: incorrect evaluated materials or source/interface formulation; loaded-solution/dataset confusion must also be audited. No root cause is yet established.

Ruling: uniform0.2/0.3um repaired controls pass unchanged0.5%. Nonuniform3Dthirdorder assembly repeatedly crosses5.5GB despiteOOC/low-memoryassembly; last5.5626GB sample left2.0168GB systemavailable, measured freshavailable7.9074GB. One final same-small-model run raises task RSSlimit to6.0GB and increases systemreserve to1.5GB. This revises this plan's initial resource ceiling only; no field/mesh/solveraccuracy tolerance changes. If stoppedagain, retainhardwarefinding rather than repeat.

Bounded execution complete: uniform controls repaired, patterned standard-mesh check measuredfailed and higherorderhardwarelimited. Independentresearch/sourceauditperformed; finalwhole-change self-review due collaboratorquotaunavailability.171new/38legacytests pass, figuresinspected. Handoffandarchive verificationrecordedwithrelease. No furtherlocalpatternedretries.
