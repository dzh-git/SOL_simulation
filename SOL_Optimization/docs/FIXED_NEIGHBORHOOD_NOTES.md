# Fixed K=4 neighborhood diagnostic

This is a bounded identifiability experiment for a deterministic predictor that
uses only the target bit and its four neighbors on either side. It is a 2D
translational periodic strip experiment, not a 3D ring-array, 160 µm SOL, or
350 µm focusing validation. No optimization is performed.

## Structures and physical coordinates

The retained seed405 reference is `01000111110000010`. Its completion is
`10110111110001101`. Both are full17-bit structures. The target is index8
(zero based); indices4…12 remain `011111000`. Only indices0…3 and13…16 change.
Neither structure is replaced by a nine-bit truncated solve. The zero bits remove
only relief; the homogeneous GaN substrate remains present.

With the original small configuration, each bit is100nm, the encoded interval is
[-850,850]nm, and the fixed nine-bit interval is[-450,450]nm. The measured target
cell is[-50,50)nm at physicalz=-100nm. The fixed periodic solver width is actually
2300nm:17×100nm plus two300nm zero guards. It must not be described as a1700nm
period. The relief is150nm high; physical substrate depth before the bottom PML
is250nm; top and bottom PML are200nm each. The plan also records these quantities
from the configuration and checks the completed model's actual width.

For each structure and TE/TM, retain all three complex components of E and H,
including zero components, at the exact same eight target-cell midpoint samples.
The physical component basis is the existing planar export's(r,phi,z), with the
documented native(x,y,z) → physical(r,z,-phi) rotation. No modal m=0 substitution
is involved in this Cartesian2D study.

## Fixed scales and the triangle argument

Keep the original incident phase and amplitude. Use the same E0=1V/m and
H0=n_air E0/Z0 for both structures. The fixed-scale vector L2 metric is

`D_F = sqrt(sum_j sum_c |F_B[c,j]-F_A[c,j]|² / N) / F0`.

The uniform central midpoint samples have equal width weights100nm/N; the width
normalization cancels that weight in this RMS expression. The vector peak metric
is`max_j sqrt(sum_c |delta_F[c,j]|²)/F0`. Component RMS/peak errors use the same
global incident scale, so zero field components never create divisions by zero.
Separate common-pair-norm and global-pair-vector-peak relative errors are also
reported for context. They are not used for the fixed-scale triangle conclusion.
The six-field dimensionless vector[E/E0,H/H0] is reported additionally; the main
identifiability conclusion uses the separate E and H metrics.

The identical nine bits force an identical deterministic local outputP. On the
same samples and scale, triangle inequality gives
`max(||A-P||,||B-P||) >= ||A-B||/2`.
Therefore a pair difference strictly greater than2% forces at least one
fixed-scale error strictly greater than1%. No fitted phase, per-candidate
transmission normalization, or reference-specific field denominator is allowed
in that conclusion. A difference at or below2% does not establish locality.

This argument applies directly to the recorded discrete FEM fields. This helper
does not run pair-specific mesh/PML convergence, and existing010/101 numerical
baselines are not a rigorous error bound for these new structures. Physical
acceptance still requires an independent numerical-error assessment. The1%
locality and0.5% numerical targets are unchanged.

## Pure extraction/slicing self-check

The worker already interpolates the target-cell E/H directly from each solved
model. The helper checks that those offsets exactly match the existing midpoint
contract and that slicing the central interval leaves all target samples and
components intact. Separately it slices the retained full-width scan and checks
the result against physical-coordinate index selection. The scan has a different
sample grid from the direct target export, so no interpolated equality between
those two grids is asserted. This is an array/grid bookkeeping check, not an
independent saved-MPH interpolation or numerical convergence check.

## Execution and evidence

The default is a dry run; no mph client, server, or worker starts. An explicit
reference uses its exact solved configuration by default. An explicit`--config`
may differ only in resource budgets, and that fact is recorded without rewriting
the original task. Source task, NPZ and MPH checksums are recorded. Both TE/TM
power audits, including measured side flux, absorption source and closed-box
balance, are retained and checked at the existing numerical tolerance.

```powershell
python -X utf8 tools/check_fixed_neighborhood.py --reference-job results/all_20261204_225919_63a01058/validation/jobs/P1_reference_random_405_9c6856cbb0 --dry-run
python -X utf8 tools/check_fixed_neighborhood.py --run-dir results/<printed_run> --solve
```

An explicit run directory resumes the immutable plan/configuration. A compatible
reference leaves only one new full17-bit structure, sequential TE and TM. Without
a reference there are at most two sequential full17-bit structure tasks(four
polarization solves). Existing`run_task` supplies resource guards, append-only
attempts and preserved original MPH states. There are no alternate solver starts.

The result includes`fixed_neighborhood_summary.json`, original central complex
pair arrays in`central_pair_TE/TM.npz`, and`fixed_neighborhood_difference.png`.
The result states the fixed-scale lower bounds, all source audits and provenance,
limitations, and`production_authorized=false`. A failed power/extraction check
stops before launching the next structure and writes`diagnostic_failure.json`.

## Implementation verification(2026-12-05)

- Observed initial RED: five new tests failed because the diagnostic module was
  absent. Implemented the small pure planning/slicing/comparison module; five
  tests then passed.
- Observed a second RED for the absent CLI. Added the dry-run/guarded-run helper;
  seven focused tests passed, including actual saved-reference dry-run validation
  with solver invocation forbidden at the external boundary.
- Ran`python -X utf8 -m pytest -q`:127 tests passed in4.99s at this stage.
- Prepared a dry-run plan at
  `results/fixed_neighborhood_K4_20261205_104216_8b547140`, preserving the original
  4.5GB RSS cap and1GB reserve. It plans one new structure(two polarization
  solves). No COMSOL solve or server was started by the implementation agent.
- Actual measured pair results, figure inspection and pair-specific numerical
  limitations must be recorded by the executing agent after the bounded run.
