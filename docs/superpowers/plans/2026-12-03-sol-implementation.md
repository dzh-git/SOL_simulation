# SOL Automation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [x]`) syntax for tracking.

**Goal:** Run a physically documented SOL workflow with real COMSOL solves and independently repeatable vector propagation.
**Architecture:** Flat Python modules, JSON configuration and immutable per-run results. COMSOL 6.4 is accessed only through mph/Java. Separate computational unit tests from solver-backed validation.
**Tech Stack:** Python 3.12, mph 1.4, JPype, COMSOL EWFD, NumPy, SciPy, Matplotlib, pytest.
**Spec:** `docs/task_specification.md` (verbatim user task).

## Global Constraints
- No MATLAB or GUI automation; no fabricated solver data.
- Explicit exp(+i omega t), exp(-i m phi) conventions, complex E/H and coherent m=+1/-1 reconstruction.
- Physical finite substrate and finite illumination, actual exterior transmitted field retained.
- Small test cases first; report failed targets and unresolved limitations honestly.
- User explicitly requested autonomous execution; implement in this empty non-git workspace. No branch/commit operations apply.

## Review Focus
- All-zero patterns retain the substrate and its multiple reflections.
- Invalid sampling/configurations fail before solving or extrapolating.
- Axis reconstruction is finite and linear polarization stays Cartesian.
- Backward/evanescent spectra and phase convention cannot silently change.
- No meaningful focus yields null focal metrics, never a fabricated focus.

### Task 1: Environment and COMSOL API feasibility
**Files:** `check_environment.py`, `tools/probe_api.py`, `results/environment/`.
**Interfaces:** `check_environment.run_check(out_dir, cores) -> dict`.
- [x] Discover versions/resources, launch mph, inspect licensed physics and local documentation.
- [x] Build/solve/save a uniform EWFD smoke model and extract a complex field.
- [x] Record exact API and physical conventions from installed documentation.

### Task 2: Configuration, geometry and exact incident beam
**Files:** `config.json`, `configuration.py`, `geometry.py`, `illumination.py`, `tests/test_geometry.py`, `tests/test_optics.py`.
**Interfaces:** `load_config(path) -> dict`, `parse_pattern(pattern, width_m) -> list[dict]`, `beam_modes(r,z,cfg) -> (E,H)` with arrays `(2,3,n)`.
- [x] Test merged runs, center disk, gaps, all-zero and invalid patterns; run failing tests.
- [x] Implement validation and geometry CSV/top/cross-section figures.
- [x] Test Maxwell-consistent finite angular-spectrum illumination and analytic slab transfer before implementation.

### Task 3: COMSOL builder, solver, export
**Files:** `comsol_builder.py`, `comsol_solver.py`, `nearfield_export.py`.
**Interfaces:** `build_model(client,cfg,out) -> model`, `solve_modes(model,cfg,out)`, `export_fields(model,cfg,out)`.
- [x] Use named geometric selections, finite substrate, dielectric rings, separated radial/axial PML and documented background beam.
- [x] Save pre/post solve states, mesh/DOF/runtime/resource information.
- [x] Export complex total E/H, both modes, reference/flux surfaces and near-field maps to NPZ/CSV.
- [x] Execute uniform/slab/ring models; inspect actual field and flux errors.

### Task 4: Vector ASM and physical analysis
**Files:** `vector_asm.py`, `analysis.py`, `tests/test_vector_asm.py`, `tests/test_analysis.py`.
**Interfaces:** `reconstruct(nearfield,x,y) -> (E,H)`, `VectorASM(E,H,dx,wavelength,n).propagate(dz) -> (E,H)`, `analyze_run(out,cfg) -> dict`.
- [x] Test plane/oblique/backward/evanescent waves, modal polarization, slab conservation, no-focus and stable FWHM first.
- [x] Implement E/H direction separation, transverse projection, consistent complex kz, zero padding, sampling/edge diagnostics.
- [x] Produce maps, cuts, flux-derived powers and explicitly defined focus metrics.

### Task 5: Stages, solver validation and convergence
**Files:** `main.py`, `validation.py`, `tests/test_cli.py`, `results/validation_*`.
**Interfaces:** CLI stages check/build/solve/export/propagate/analyze/validate/all; `--run-dir` reuses a configuration snapshot and saved states.
- [x] Verify independent stage persistence and refuse mismatched physics snapshots.
- [x] Run environment, uniform beam, finite slab, rings, extended-domain comparison at multiple physical z planes.
- [x] Vary mesh/PML/domain/extraction/sampling/FFT one at a time and record actual errors against requested targets.
- [x] Implement modal Hankel propagation only after FFT baseline checks; clearly label any incomplete or unvalidated functionality.

### Task 6: Documentation and final review
**Files:** `README.md`, `AGENTS.md`, `DEVELOPMENT_LOG.md`, `requirements.txt`, validation reports.
- [x] Document every configuration value/unit, commands, limitations, normalization and errors.
- [x] Run full pytest and reproducible CLI integration; inspect generated figures.
- [x] Review source and physics independently; correct important findings with regression tests.
- [x] Report implemented vs actually validated vs incomplete with links to real results.

## Completion evidence
All tasks executed in the requested non-git workspace. See DEVELOPMENT_LOG.md, FINAL_REPORT.md and results/verification_manifest.json. All focal metric tests needing a real effective SOL remain explicitly not applicable to the no-focus test structure. No git commits were attempted because the workspace was not a repository.
