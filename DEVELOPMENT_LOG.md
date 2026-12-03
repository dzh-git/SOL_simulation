# Development log

## 2026-12-03 — initial inspection
- User supplied the complete task and explicitly requested autonomous local execution.
- Workspace is empty and is not a git repository; work proceeds in the requested directory.
- Python 3.12.4 (Anaconda), mph 1.4.0, JPype, NumPy, SciPy, Matplotlib, psutil and pytest are available.
- Discovered COMSOL 6.4.0.293 at `D:/Program Files/COMSOL/COMSOL64/Multiphysics`.
- 12 logical CPUs, 16.89 GB RAM, approximately 6.89 GB initially available. WMI queries denied; psutil works.
- Plan: `docs/superpowers/plans/2026-12-03-sol-implementation.md`.
- Ruling: use a small explicitly labeled test geometry because no production SOL design is supplied.
- Ruling: execute inline in the existing empty workspace; no git setup or installation is needed.
- Pending: license/solver smoke test, physical beam/background choice, all implementation and validations.

## Solver and numerical implementation
- Default client-server mph starts successfully outside the restricted sandbox; Wave Optics is available.
- Standalone mph crashes inside COMSOL native license initialization with Anaconda's MSVCP140.dll loaded. Preserve `hs_err_pid*.log`; use external COMSOL server to isolate native libraries.
- Custom COMSOL preference directory caused client/server login mismatch; standard mph preferences work. No license files were modified.
- Actual uniform EWFD solve: 4,128 mesh elements, 35,061 DOF, m=+1 solve 2.90 s; model saved before/after solve.
- API compatibility fix: explicit JPype JInt for selection entity dimension (integer/boolean overload ambiguity).
- Export investigation: Interp returns zero coordinates when its geometric selection is empty. Installed COMSOL API reference states solution datasets use selections and ignore edim; adding selection().all() yields finite complex E/H at all probe coordinates.
- 12 pure-Python tests pass. One elevated test run hit sandbox-owned temporary-directory ACLs; project-local `--basetemp=results/pytest_tmp` resolves it.
- Ruling: use exact finite projected Gaussian angular-spectrum illumination, analytic Bessel modal sums with Gauss-Legendre radial quadrature. Background is the homogeneous embedding medium; finite substrate and all rings are solved as actual dielectric contrasts, including all reflections.
- Ruling: version 1 requires equal incident and exit background indices; differing surrounding half-spaces are rejected explicitly rather than using an inconsistent scattered-field background.
- Implemented geometry, material/PML/mesh builder, double-mode solver, complex field/flux export, vector E/H direction separation, propagation and analysis. Solver-backed physical validation remains in progress.

## Completed solver validation and numerical corrections
- Interp selection-order root cause confirmed on the same saved solution: setting `edim` after `selection().all()` resets selection in COMSOL 6.4. Production ordering now yields `(6,191)` finite complex data without extrapolation.
- `results/validation_001` completed the first six-test suite and is retained as development evidence. Initial near-PML flux surfaces had about 3% balance residual and coarse-mesh slab H error about 7.66%; these were not accepted as final accuracy.
- Flux diagnosis on saved fields showed strong surface-location sensitivity near the PML interface. Selecting only physical domains did not remove it. Direct interface `Poav` integration also differed from nearby physical fields. Defined a fixed closed cylinder at homogeneous-air band midpoints, independent of measured error; preserved all diagnostic output.
- Refined mesh_scale from 1 to 0.5. `results/validation_002`: rings have 17,133 elements and 135,505 DOF per mode; direct solves approximately 5.8 s/mode in the baseline suite. COMSOL process-tree RSS after solves approximately 1.16–1.24 GB, not a peak measurement.
- Uniform medium: complex E relative L2 2.4593e-7, H 3.2807e-6; actual multi-plane COMSOL/ASM comparisons also match analytic propagation.
- Finite substrate vs same incident finite-beam TE/TM transfer matrix: power error 3.7808e-5 (0.00378%), complex E 0.2695%, H 3.3363%. All configured baseline targets pass.
- Rings closed-cylinder energy residual 0.18674%; extended model 0.12186%; refined mesh variant 0.13767%. Incident-only closed-box balance is also reported separately.
- FFT support validation now requires the entire extraction disk to fit inside actual Cartesian coordinates; default dx changed 22 -> 23 nm. Source data/earlier runs remain unchanged.
- Padding sensitivity exposed 6.5% complex-field error for padding=2 on the corrected grid. Measured padding=3 and 4; final default padding=4. Final COMSOL/ASM complex E errors at z=450/650/850 nm are 1.369/1.420/1.455%; H 1.661/1.625/1.591%; intensity-distribution errors 0.888/0.580/1.135%. No arbitrary phase alignment was applied.
- One-parameter studies cover mesh, PML, domain radius, extraction z/radius, radial sampling, padding and FFT grid; report both common-reference errors and direct sensitivities to nominal. Maximum tested intensity sensitivity is approximately 1.34% (extraction radius).
- Extraction-z variation initially attempted an observation scan upstream of its new plane; correctly rejected as invalid backward evanescent amplification. Its diagnostic scan now starts at/after extraction; common COMSOL comparison planes stay fixed.
- Implemented direct vector modal Hankel propagation after FFT baseline checks. Analytic beam and independently checked backward x/y beam signs pass. Actual ring near-field Hankel/FFT complex-field differences about 2.3–2.4% in the observation disk. Large-SOL performance and dedicated Hankel convergence remain unverified.

## Independent review and regression fixes
- A fresh read-only reviewer checked physics, persistence, sampling and Hankel transforms. Confirmed signs, coherent ±1 fields, axis regularity and null focus behavior.
- Fixed persisted postprocessing configuration being ignored by later analyze stages; added propagation_config provenance and rejection of stale focus/propagation-dependent data.
- Fixed extraction-resume relabeling of stale fields; source snapshots stay unchanged, physics/extraction mismatch rejects reuse, postprocessing-only changes are saved independently.
- Observation A -> B -> A resumption now checks the actual observation_z_m arrays in BOTH modal NPZ exports, including extraction caches, rather than inferring state from the immutable snapshot.
- Added radial sampling/full FFT support validation, finite nonempty observation lists, positive tolerances and focus thresholds. Empty comparisons cannot pass via all([]).
- Focus selection now filters every candidate by all criteria before choosing; FWHM uses the selected peak rather than an unrelated larger boundary value.
- Hankel grazing spectra now follow FFT's explicit branch-point masking. The reviewer verified both final fixes; no remaining findings in that requested scope.
- Material mesh size now also resolves field attenuation length for nonzero extinction; for all actually solved test cases this computes the same mesh sizes as those recorded by COMSOL. Strong-loss accuracy itself remains unverified.

## Final execution evidence
- `python -X utf8 main.py --stage all --run-dir results/run_001`: completed with real COMSOL and all figures/data/model states.
- `tools/verify_stages.py`: independently executed check, build, solve, export, propagate, analyze and real saved-field analysis override persistence. Exact directory recorded in `results/integration_summary.json`.
- Additional actual weak-loss case (ring kappa=0.02, substrate kappa=0.005): positive absorption 1.2792e-16 W (10.5124% of Pin), balance residual 0.16902%; COMSOL volume integration includes revolved 2pi r weight.
- `python -X utf8 main.py --stage validate --validation-level offline`: completed.
- Final full pytest: 24 passed; output stored in `results/environment/pytest_final.log`. Test-first failures and subsequent passes were observed during implementation and review fixes.
- Inspected real near-field r-z, propagated x-z and diagnostic x-y figures. No valid focus in z=0.35–3.5 um for the default test pattern; focal/FWHM/depth/efficiency metrics remain null and display plane is labeled diagnostic.
- Final manifest checks complex finite E/H, both modes, saved .mph/CSV/NPZ files, stage statuses and numerical baseline target flags; stores source/config SHA256 in `results/verification_manifest.json`.
- Full delivered interpretation and limitations: `FINAL_REPORT.md`. Complete detailed measured suite: `results/validation_002/validation_report.md`.

## Remaining scope and limitations
- No production SOL design was supplied; only the explicitly labeled small test is solved. An effective focusing design is still needed to validate focal distance/FWHM/sidelobe/focusing-efficiency targets.
- Version 1 rejects different incident/exit embedding indices, oblique incidence and unsupported polarization. Actual COMSOL tests use x polarization/PARDISO; MUMPS and strong absorption were not solver-benchmarked.
- Reported transmission is net finite-aperture top flux on the documented cylinder. Infinite-plane total transmission is not extrapolated. Side power and background-only flux make that limitation explicit.
- Large aperture/long distance sampling, asymptotic convergence, and large-SOL Hankel efficiency remain future work. Direct COMSOL/ASM cross-validation covers the stated three z planes, not every plane through 3.5 um.
