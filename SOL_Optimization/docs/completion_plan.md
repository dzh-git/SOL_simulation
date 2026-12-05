# Complete the approved plan at small validation scale

User authorization: complete all planned implementation/delivery tasks, perform only small method validation locally, and hand a self-contained project to an agent on a stronger computer. Existing software and failed evidence are reused.

Ruling: the latest request reopens bounded verification; it supersedes the prior ledger's decision to stop local probes. Limit this continuation to at most 10 new solves, 3D period <=0.3 um, planar reference <=17 cells with the existing 300 nm guards, worker RSS <=5.5 GB and system reserve >=1 GB. Never launch production locally. Changed discretization is a new signed case; never overwrite historical states or tolerances.

Files and steps:

- [x] 1. `results/small_completion_*/`: inspect the previously failed3D uniform solution and compare quadratic/cubic discretization on a smaller periodic cell. Record analytic E/H, power and actual resources. Stop at the resource bound; a failed trial is evidence, not a passing result.
- [x] 2. `solopt/coupling/experiments.py`, `comsol_backend/model.py`, tests: export an additional real COMSOL plane before PML and compare Python outgoing propagation from the first plane against the independent saved FEM values. Test the checker RED/GREEN with explicitly analytic test fields. Include sampling diagnostics and unchanged0.5% numerical tolerance.
- [x] 3. A bounded K sweep using compatible retained17-cell references and at most four new2D strips (K2/K4, random/all1). No exhaustive larger database. Report exact K/supercell limits; do not infer production feasibility.
- [x] 4. `solopt/postprocessing.py`, CLI/tests: standalone saved3D near-field propagation without COMSOL or local-response gate; source contract rejects changed physics/geometry/extraction while allowing target changes. Preserve original source data and identify output as Python prediction. Use file-local source task snapshots so relocated copies work.
- [x] 5. `AGENT_START_HERE.md`, `AGENT_PROMPT.txt`, `PROJECT_STATUS.json`, tools: exact statuses for all original8tasks, evidence paths, commands and ordered outstanding research tasks. Fresh-machine preflight reports resources and next safe actions. No hidden approvals or unsupported production success guarantee.
- [x] 6. Final full suites, real evidence/figure inspection, review, updated concise report/log, fresh ZIP/manifest and short-path relocation verification. Keep old ZIPs and all source/solver records. Mark software completion separately from physical acceptance; full160um design remains destination work.

No new approval question is needed: this executes the user's existing explicit scope and approved architecture. The substrate/illumination parameters are confirmed and are not reopened.

Completion note: all six implementation/finite-investigation/delivery activities have been executed. Check marks record completion of this bounded work, not successful acceptance of nonzero3D or locality physics. Those failures are explicit destination-agent tasks in PROJECT_STATUS.json. The first release candidate exposed a preflight codec error; a regression test and final corrected package supersede it.

