# Direct projected GridVIE Implementation Plan

> Use superpowers:executing-plans inline and test-driven-development; one independent review after integration. User supplied the mathematical route, limits and acceptance; execute without repeating approval. Reuse the independent SOL_Optimization subtree; do not switch/reset the dirty parent feature branch.

**Goal:** Keep RHS, Krylov action, diagnostics and radiation in axial coefficient coordinates; validate same-grid A/B/C and measure restart memory/time,0newFEM.

**Architecture:** New projected_green.py caches QᴴGQ by integer m²+n² and applies frequency blocks. GridVIE gains explicit projected execution alongside expanded reference. Project RHS and outgoing integrals directly, stream full-residual layers, save compact coefficients and transfer same-physics initial guesses. Memory preflight separately counts material/mirror Krylov, rank FFT/workspaces and kernels.

**Spec:** Latest user request in this conversation; docs/task_specification.md and configs/output_acceptance.json. Current basis is8 over24 cells, not a new physical discretization. Python NumPy/SciPy only.

## Constraints / decisions

- 0newFEM, no real160um solve.5.5GB process-tree guard,systemavailable≥1.5GB,serial numerical jobs. Preserve all old requests,MPH,data,failures and timing scopes.
- exp(+iωt),passive n−iκ,−z outgoing exp(−iβd); configuredκ0, power−0.5Re(E×H*)z,fixedPin,periodic side cancellation/zeroabsorption/closedbalance retained.
- Keep expanded/default library route for compatibility; new explicit execution='projected' uses no fullphysicalP. Nyquist policy unchanged; mirror still requires explicit symmetric.
- Qᴴ for Galerkin projection, Q (no conjugate) in physical radiation integrals. Exact depolarization and self terms retained. Complex bases supported.
- Full residual is streamed one physical layer at a time, and reported separately from Galerkin residual. Compact coefficients are state, not fitted reference inputs.
- Direct projection changes cost, not resolution or tolerances.160um preflight uses smallest admissible even grid2012 and actual saved1132-bit material sampling; Nyquist alone does not establish geometry accuracy.

## Tasks

- [x] T1 RED/GREEN independent36-case projected-axial tests (near grazing,propagating/evanescent,complexQR bases,multiple nz/rank): compare five matrices, individual physical-layer rows and outgoing integrals with independent dense analytic cell integrals. Implement AxialProjection and frequency-block ProjectedResponse with radius reuse.
- [x] T2 RED/GREEN GridVIE execution integration: random coefficients match expanded response for legacy/symmetric Nyquist; projected solves match exteriorE/H,power and full residual. Spy-fail CurrentSpace.expand/_response to prove projected end-to-end never uses physical3D arrays. Direct RHS/outgoing and projected column-Jacobi. Save flat coefficients and no implicitP property.
- [x] T3 RED/GREEN coefficient persistence/initial guess and preflight: physics/basis mismatch rejects, periodic cell-center interpolation retains analytic low modes, cold/warm solves agree. Actual material+mirror count; GMRES(restart+aux)bytes separate from rankFFT and projection cache; no fullrank allocation in160um preflight.
- [x] T4 Freeze code/inputs in fresh directories. Reuse A/B/C96 rank8 predictions for end-to-end comparison (matching actual column/diagonal). Fresh A128 expanded control and projected restart10/20/30, plus B128 selected restart as bounded cost allows. Record build,operator,solve,diagnostics,radiation,total times and sampled process-tree peak/minfree. Save all converged coefficient states.
- [x] T5 Only if A128 same-equation projected timing improves, run4.6um192 projected vs retained192, then256 with valid same-structure initial guess.900s each; no weakenedtolerance. Compare192/256 spectrum,image,eta and actual cost. If stopped, preserve and report.
- [x] T6 Complete project/parent tests, independent review/fixes, Chinese report and resource table, parameter CLI/handoff/status/logs; package freshv16 with hash/relocation/replay and publish existing GitHub branch via connector.

## Review focus / tests

- Complex QR basis,fullrank and nonorthogonal input: conjugate projection/radiation distinct,orthonormal validation.
- Zero contrast,zero code,y polarization and even-grid Nyquist parity: same physics in both routes.
- Very evanescent/grazing kernels: stable expm1 integrals, no growing branch or dense globalnz temporaries.
- Source/target phase and lower/upper radiation: test fullcomplex amplitudes,not intensity alone.
- Warm state from different material/geometry,basis or phase: reject rather than silently reuse; source-level resume preserves input.

## Ledger

- Preflight: T1 produces projected kernel/radiation/layer operators; T2 consumes these and CurrentSpace coefficient codec; T3 uses saved T2 coefficients; T4/T5 consume frozen exact same config identities. No unresolved shared interfaces.
- Ruling: user's explicit scope authorizes implementation/testing and same-branch source publication; do not introduce a design approval pause. No production/focus acceptance implied.
- T1 complete:37 tests passed,36 independent Gaussian cases include near-air/substrate grazing and complexQR. Bounded axial dense blocks used only to construct projected kernels; stableD−R formula avoids grazing cancellation. No physicalz current arrays.
- T2 complete:18 integration tests include legacy/symmetric,x/y,diagonal/column,complex bases and spy-fail fullphysical expand. T2 fullsuite353 passed in20.88s. New initial-state warm3 tests then passed; one initial x0 argument applied to wrong branch was caught RED, corrected GREEN.
- T3 preflight actual2012²/1132bits:590017 materialquarterpoints,14160408complexunknowns,226566528B/vector. restart+4=7703261952B; conservative restart+7=8382961536B;rankgrid1554487296B;cache1716517728B. No actual160um solve or fullrank grid allocation.
- T4 active frozen campaign:results/projected_vie_20261206_204546_9dca98de,execsession72160. A/B/C96 matched saved8basis rawcomplex max1.29463e-13, completed76.344/31.531/16.547s. FreshA128expanded203.890s/308.63MB;projectedrestart10/20/30=75.203/53.953/47.094s,818/692/613iterations;warm96->12836.875s468iter. B128selected59.812s. Same-restart speedup4.329. Conditional4.6um work remains under900s serialguards.
- Independent staticreview complete, no math error found. Important: frequency_block copies not counted in guard, needs RED/GREEN allocation-blocking regression. Minor promoted to Important under preserve-state rule: missing .npz suffix can overwriteexistingstate; guardregression written, pendingRED/fix after performance campaign. Default8basis/2048 is unaffected. expanded timing split remains unmeasured and is labeled inreport; compare end-to-endwall only.
- Review declined actualperformance/4.6um (pendingjob),160umphysics (explicitlynotrun) and tests (reviewerread-onlytoavoidtimingpollution); executor accepts those limits and will verify itself. No unreviewed assumption upgraded to physicalacceptance.

- Final: all11boundedjobs succeeded;4.6um256 converged; independentreviewguard/suffix findings observedRED and fixedGREEN;361project/38parent tests pass. Release/relocation/publication verified by external receipts; real160um remains pending.
