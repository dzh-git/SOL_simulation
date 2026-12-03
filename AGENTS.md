# SOL simulation maintenance rules

- Use only Python mph and its COMSOL Java API for modeling, solving and extraction. Never use MATLAB or GUI automation.
- Read `docs/task_specification.md`, `config.json`, `README.md`, and `DEVELOPMENT_LOG.md` before altering physics.
- Default case is a small numerical test, not an optimized SOL design.
- Keep exp(+i omega t), exp(-i m phi), forward exp(-i kz z) and passive n-i*kappa consistent. Use physical `ewfd.Ephi`, not the covariant dependent variable.
- Solve m=+1 and m=-1 coherently with their half-amplitude incident fields; never substitute m=0 for linear polarization.
- A zero code cell removes only the overlying ring; the substrate stays intact.
- Preserve complex total E and H and original .mph states. No synthetic data may be labeled COMSOL data.
- New runs get new directories. Existing --run-dir is for explicit resume or postprocessing; preserve the solved configuration snapshot.
- Power metrics use .5 Re(E cross H*) and full area weights. Always report side flux, absorption and closed-box balance.
- Do not report focus/FWHM if the scan has no valid focusing region. Failed tolerances are findings, not reasons to weaken targets.
- Run `python -X utf8 -m pytest -q`. For COMSOL changes run solver validation and inspect figures/reports before claiming success.
- COMSOL 6.4 Interp: set dataset/edim/options BEFORE selection().all(); otherwise edim can reset the selection and getData returns zero points.
- This Anaconda environment requires mph client-server. Standalone native initialization crashed; see preserved logs. Do not modify license files or installed DLLs.
- Update DEVELOPMENT_LOG.md with evidence, failures, fixes and unresolved limitations.
