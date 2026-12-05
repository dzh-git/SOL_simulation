# Small propagation and locality diagnostic implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Separate export sampling, upward waves and FEM reference errors; measure remote-environment sensitivity at fixed K=4 without starting production.

**Architecture:** Re-extract saved full complex COMSOL fields on multiple cell-centred grids and at three physical depths. Independent diagnostic Fourier projection and E/H modal separation compare both outgoing-only and bidirectional propagation. A separate two-structure planar experiment changes only bits outside a fixed nine-cell neighbourhood.

**Tech Stack:** Python/mph COMSOL Java API, NumPy/SciPy, pytest, Matplotlib.

**Spec:** ../../task_specification.md and the user's 2026-12-05 diagnostic instructions in this chat.

## Global Constraints

- exp(+i omega t), passive n-i*kappa, downward exp(-i beta d); actual complex E/H and original MPH files retained.
- Numerical tolerance 0.005 and locality tolerance 0.01 remain unchanged. No production simulation or optimizer.
- 0.3/0.2um are lateral periods; actual old source grids are 30/10nm or finer. Re-exporting is not a new solution.
- New diagnostic directories only. Existing dirty parent files and solved states preserved. RSS <=5.5GB and available RAM >=1GB.

## Review Focus

- Cell-centre Fourier origin versus physical-origin direct projection.
- Upward evanescent amplification: diagnostic bidirectional propagation restricted to existing physical planes and finite values.
- Field errors use separate E/H scales; weak components never divide pointwise by zero.
- Fixed K experiment changes neither central nine bits nor period, mesh settings, source plane, incident normalization or evaluation window.
- Failed numerical reference must not certify a locality pass or a 350um focus.

### Task 1: Saved-field diagnostics

Files: solopt/propagation/diagnostics.py; tools/diagnose_saved_planes.py; tests/test_diagnostic_planes.py.

- [x] Test direct projection vs FFT for odd/even grids; analytic zero/oblique/evanescent waves and coherent upward mixtures; all six components; fixed-scale metrics.
- [x] Implement projection, E/H modal diagnostics and guarded saved-model re-extraction at approximately60/40/25/10nm on identical physical planes.
- [x] Run saved000/111/010 and0.2um111 models without solving; retain dense raw fields, per-order coefficients, phase and error tables, low-pass/resampling comparisons and face-pair checks.

### Task 2: Fixed neighbourhood experiment

Files: solopt/coupling/fixed_neighborhood.py; tools/check_fixed_neighborhood.py; tests/test_fixed_neighborhood.py; docs/FIXED_NEIGHBORHOOD_NOTES.md.

- [x] Test central-neighbourhood invariance, true fixed scaling, self-comparison and the triangle-inequality lower bound.
- [x] Implement dry-run plan and two guarded17-bit TE/TM full-wave structures, retaining central nine bits and altering outer bits only.
- [x] Execute the small pair and report central complexE/H differences, numerical-floor caveats and physical window widths.

### Task 3: Root-cause experiment and alternatives

- [x] Read primary COMSOL/propagation/RCWA/overlapping-domain literature, record supported facts separately from hypotheses.
- [x] Select at most two new small3D single-variable solves ONLY if saved-model diagnostics identify a concrete hypothesis. Preserve failed cases and never relax tolerances.
- [x] If reference remains inaccurate, document a reproducible independent RCWA convergence path and retain the failed gate.

### Task 4: Verified handoff

- [x] Run complete project/parent pytest, inspect diagnostic figures, perform independent review.
- [x] Update status, report, both logs and agent workflow/prompt; package, re-extract and verify checksum/manifest/tests.

## Execution ledger

Ruling: User explicitly requested executing these diagnostics; proceed without another plan approval. Work stays in the existing independently scoped SOL_Optimization subtree, preserving the dirty parent and original states; no branch/commit operations.

Ruling: This is a new bounded diagnostic authorization; prior delivery's eight-case count is historical. This pass budgets two planar tasks (each TE/TM) and at most two3D tasks, plus read-only re-extraction.

Completed bounded diagnostics, not physics acceptance. Final whole-project review found three Important portability/config issues, each fixed RED→GREEN. Suite149/149 and parent38/38. Figures inspected. Explicit-PML solve omitted because measured coordinate audit already confirmed vertical stretching; equivalent lateral boundary and structured uniform mesh were the two actual3D probes. Root cause remains unresolved. See docs/DIAGNOSTIC_FOLLOWUP.md for evidence and next tasks.
