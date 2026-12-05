# 周期方形 SOL 衬底内部聚焦项目 Implementation Plan

> Use the plan task-by-task with test-driven implementation and a final independent review. The user's latest six instructions authorize implementation and limited local COMSOL validation. Preserve the older finite-cylinder project and all its results.

**Goal:** Deliver an independent, portable `SOL_Optimization` project with small local validation, resumable offline COMSOL response generation, periodic vector propagation, gated fast evaluation and binary optimization, and a short Chinese result report.

**Architecture:** `solopt/comsol_backend`, `coupling`, `response_database`, `nearfield`, `propagation`, `objectives`, `initialization`, `optimization`, `reporting`; JSON profiles, sequential isolated mph workers, immutable snapshots and signatures. Uniform normal illumination, G2 square-periodic radial pattern, +iωt and downward depth d=−z. Current 400nm substrate cannot contain a 350um internal focus; the user confirmed near-field COMSOL plus Python homogeneous substrate propagation; the outgoing GaN halfspace is adopted.

**Tech Stack:** Python, mph/COMSOL6.4 Java API, NumPy/SciPy, Matplotlib, HDF5/SQLite, psutil. No MATLAB/GUI.

**Spec:** Latest user message in this chat plus `../specs/2026-12-04-large-sol-user-requirements.md`; this update supersedes earlier +z illumination, finite beam and isolated G1 assumptions.

## Constraints and decisions

- Existing working tree is already on `feat/gan-405nm-cases` with user changes. Isolate the distributable in a new subdirectory; do not replace those edits, create another checkout, or commit mixed work.
- Air z>0; substrate z<0; relief0<z<150nm; target z=−350um from the substrate top surface. Plane-wave amplitude reference z=0.
- G2 is a periodic seam between identical cells, not an isolated physical square edge. Periodic sources cover the full cell; no spatial zero padding/taper in periodic propagation.
- Substrate/illumination parameters are confirmed; no silent reuse of400nm.
- A new halfspace would remove the old film's back-interface and its slab-mode-count argument. Re-test local response feasibility for this model.
- COMSOL runs are real and saved before/after solving; total complex E/H, local/periodic side flux, absorption and closed-box balance are retained. κ=0 absorption is explicitly analytic zero.
- Source, response and target hashes differ. Changing focal depth can reuse a compatible response database but invalidates propagated contributions/fitness; changing material/extraction mesh invalidates response reuse.
- Missing responses return unavailable and missing keys, never zero or a penalty. Production optimization requires passing locality and periodic reconstruction gates, with matching signatures and scope. A failed gate produces a report and stops dependent stages.
- Local machine runs bounded test cases only; production sampling, larger locality sweeps and full databases run on the destination computer. Code existence is not proof of160um fullwave validation.

## Tasks

- [x] 1. Configuration/contracts and geometry: SI conversion; reject thin finite substrate; exact1132-cell clipping; immutable runs/hashes; tests RED→GREEN.
- [x] 2. Periodic numerical engine: E/H directional separation, passive branch, separable CZT target evaluation, exact disk/pixel area weights, positive focusing seed. Analytic interface and oblique/evanescent modes, arbitrary target axes and power tests RED→GREEN.
- [x] 3. mph backend: small2D interface/strips with fixed periodic-supercell sides (the lateralPML variant failed actual TM validation); small3D periodic square cell with top/bottomPML. Actual API probe before claiming support. Solve TE/TM strips and x-polarized3D without m=0 substitution; axisymmetric baselines remain coherent±1.
- [x] 4. Finite sample response database/queue and P1: real sample response integrity, multiple backgrounds, flip/remote-completion and K comparisons; mesh/PML error floor. Full profile expands the same experiments without changing equations.
- [x] 5. G2 reconstruction/periodic seam gate: rotate full vector TE/TM fields, preserve substrate/background, compare small periodic3D source and propagated powers; include seam and corner errors. Partial tests never become a universal feasibility pass.
- [x] 6. Contribution cache and optimization: complete recomputation reference, bounded on-demand contributions, dependency unions, no per-candidateCOMSOL; DBS first, unified SA/GA/BPSO/NSGA-II interfaces, cache/seed/checkpoint/version checks.
- [x] 7. CLI/workflows/portable launchers and report: local/full profiles, resource preflight, new directories/resume, one-click Windows scripts, installation instructions, short actual results report and reproducible ZIP manifest.
- [x] 8. Full existing and new pytest suites, real limited COMSOL validation, figure inspection, final independent review, DEVELOPMENT_LOG evidence/limitations.

## Numerical interface boundary

Independent numerical implementation owns only propagation/objectives/initialization and their tests. `PeriodicPropagator(E,H,period_m,wavelength_m,substrate_index)` accepts full Cartesian arrays(3,Ny,Nx) on cell-centered grids. `fields(depth_m,x_m=None,y_m=None)` propagates additional downward depth and optionally evaluates a small uniform target grid with separable CZT. `disk_weights(x_m,y_m,radius_m)` returns true area weights. `disk_powers(...)` never clips negative flux. `fresnel_pattern(...)` covers square corners with positive phase compensation.

Other code consumes these signatures without changing conventions. Responses are canonical cylindrical-basis samples(r,phi,z), converted from the actual2D right-handed coordinate map (native x,y,z)->(physical r,z,−phi). Planar TE excitation nativeEz=−1; TM nativeEx=+1. In reconstruction incident x polarization projects as cosφ radial and−sinφ tangential.

## Review focus

Thin substrate/focus inconsistency; periodic seams mistaken for isolated edges; down-going H and power signs; total/background double counting; local-plane center/seam error; stale hash or scope overriding failed validation; missing response during optimization; source Nyquist and huge allocation; target-only cache retaining all candidate fields; invalid-focus metrics and incomplete power audit.

