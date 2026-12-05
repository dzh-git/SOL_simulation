"""Bounded fixed-K4 diagnostic; default writes a plan and starts no solver.

With --solve, execute at most two full 17-bit structures, each sequential TE/TM,
through the existing resource-guarded mph worker. A compatible saved reference
reduces this to one new structure. All source models and tasks remain intact.
"""
from copy import deepcopy
from pathlib import Path,PureWindowsPath
import argparse
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from solopt.configuration import load_config, normalized, signature, write_json
from solopt.comsol_backend.worker import new_run, run_task
from solopt.coupling.experiments import _load_fields, audit_acceptance, workflow_snapshot
from solopt.coupling.fixed_neighborhood import make_plan, central_cell, compare_pair, slicing_self_check
from solopt.response_database.store import file_hash


def relocated_reference(project_root,previous):
    """Resolve the local preserved reference and check its immutable task hash."""
    record=previous['reuse_reference'];text=record['directory']
    parts=(PureWindowsPath(text) if '\\' in text else Path(text)).parts
    indices=[i for i,part in enumerate(parts) if part=='results']
    if not indices:raise ValueError('Reference has no project-relative results location')
    root=Path(project_root).resolve();local=root.joinpath(*parts[indices[-1]:]).resolve()
    if not local.is_relative_to(root) or not local.is_dir():raise ValueError('Local preserved reference missing')
    if file_hash(local/'task.json')!=record['task_sha256']:raise ValueError('Local reference task checksum differs')
    return local


def plan_identity(plan):
    """Content identity excludes only the historical absolute source location."""
    value=deepcopy(plan)
    if value.get('reuse_reference'):value['reuse_reference'].pop('directory',None)
    return signature(value)


def source_attempt(path):
    path = Path(path).resolve()
    if (path/'solved_TE.mph').is_file() and (path/'solved_TM.mph').is_file():
        return path
    record = json.loads((path/'completed.json').read_text(encoding='utf8'))
    relative = record.get('artifact_relative_directory')
    if relative:
        attempt = (path/relative).resolve()
    else:
        text=record['artifact_directory']
        name=PureWindowsPath(text).name if '\\' in text else Path(text).name
        attempt=(path/name).resolve()
    if not attempt.is_relative_to(path) or not attempt.is_dir():
        raise ValueError('Reference attempt must exist within its local job directory')
    return attempt


def _physical_config(cfg):
    result = deepcopy(normalized(cfg))
    result.pop('resources')
    return result


def load_case(path, cfg, pattern, expected_width):
    """Read preserved total fields and require original tasks, models and audits."""
    path = source_attempt(path)
    task = json.loads((path/'task.json').read_text(encoding='utf8'))
    if task['kind'] not in ('planar', 'planar_periodic') or task.get('uniform', False) or task['pattern'] != pattern:
        raise ValueError('Saved source task is not the requested full patterned planar structure')
    if signature(_physical_config(task['config'])) != signature(_physical_config(cfg)):
        raise ValueError('Saved source physical/numerical configuration differs; no implicit reuse')
    record = json.loads((path/'completed.json').read_text(encoding='utf8'))
    if record.get('source') != 'COMSOL' or record['stats']['dimension'] != 2:
        raise ValueError('Original completed COMSOL2D record required')
    if not np.isclose(record['stats']['width_m'], expected_width, rtol=1e-13, atol=1e-18):
        raise ValueError('Actual solved periodic extent differs from diagnostic plan')
    if set(record.get('power_audits', {})) != {'TE', 'TM'}:
        raise ValueError('Both original TE/TM power audits are required')
    checks = {pol: audit_acceptance(record['power_audits'][pol], cfg['locality']['numerical_tolerance'])
              for pol in ('TE', 'TM')}
    # Export provenance validation is performed by the same loader as the main workflow.
    fields = {pol: _load_fields(path, pol) for pol in ('TE', 'TM')}
    provenance = {'directory': str(path), 'pattern': pattern, 'task_sha256': file_hash(path/'task.json'),
                  'task_configuration_signature': signature(task['config']),
                  'resource_only_config_difference': task['config']['resources'] != cfg['resources'],
                  'files': {name: file_hash(path/name) for name in
                            ('fields_TE.npz', 'fields_TM.npz', 'solved_TE.mph', 'solved_TM.mph')},
                  'power_audits': record['power_audits'], 'power_checks': checks,
                  'solves': record.get('solves', []), 'stats': record['stats']}
    return fields, provenance


def _render(out, plan, cases, comparisons):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 6), sharex=True)
    for row, pol in enumerate(('TE', 'TM')):
        for col, key in enumerate(('E', 'H')):
            scale = plan['scales']['E0_V_per_m' if key == 'E' else 'H0_A_per_m']
            a, b = cases[0][pol], cases[1][pol]
            axes[row, col].plot(a['offset_m']*1e9, np.linalg.norm(b[key]-a[key], axis=0)/scale*100, 'o-')
            axes[row, col].axhline(2., color='red', linestyle='--')
            error = comparisons[pol][key]['fixed_incident_vector_l2']*100
            axes[row, col].set(title=f'{pol}: complex {key}; RMS difference {error:.3g}%')
            axes[row, col].set_ylabel('Pair difference / incident scale (%)',fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel('Physical target-cell coordinate (nm)')
    fig.suptitle('Same central nine bits; only farther bits changed (2D COMSOL strip)')
    fig.tight_layout()
    fig.savefig(out/'fixed_neighborhood_difference.png', dpi=150)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', help='Default: original reference task configuration, otherwise local_validation.json')
    parser.add_argument('--reference-job', help='Saved full17 reference job or attempt; original task config is preserved')
    parser.add_argument('--run-dir', help='Explicit resume of a previously written diagnostic plan')
    parser.add_argument('--output-root', default=str(ROOT/'results'))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--solve', action='store_true', help='Run bounded sequential guarded tasks and compare')
    mode.add_argument('--dry-run', action='store_true', help='Write plan only (the default)')
    args = parser.parse_args(argv)
    previous = None
    if args.run_dir:
        out = Path(args.run_dir).resolve()
        previous = json.loads((out/'diagnostic_plan.json').read_text(encoding='utf8'))
        if args.reference_job is None and previous.get('reuse_reference'):
            args.reference_job = str(relocated_reference(ROOT,previous))
    reference = source_attempt(args.reference_job) if args.reference_job else None
    source_task = json.loads((reference/'task.json').read_text(encoding='utf8')) if reference else None
    if args.config:
        cfg = load_config(args.config)
    elif args.run_dir:
        cfg = normalized(json.loads((out/'config_snapshot.json').read_text(encoding='utf8')))
    elif source_task:
        cfg = normalized(source_task['config'])
    else:
        cfg = load_config(ROOT/'configs/local_validation.json')
    plan = make_plan(cfg, source_task['pattern']) if source_task else make_plan(cfg)
    reused_fields, reused_provenance = None, None
    if reference:
        reused_fields, reused_provenance = load_case(reference, cfg, plan['patterns'][0],
                                                   plan['geometry']['actual_periodic_width_m'])
    plan['reuse_reference'] = reused_provenance
    plan['budget']['planned_new_structure_tasks'] = 1 if reference else 2
    plan['budget']['planned_new_polarization_solves'] = 2 if reference else 4
    if previous is not None and plan_identity(previous) != plan_identity(plan):
        raise ValueError('Diagnostic plan/source provenance mismatch; create a new run')
    if previous is None:
        out = new_run(args.output_root, 'fixed_neighborhood_K4')
    cfg = workflow_snapshot(cfg, out, resume=previous is not None)
    if previous is None:
        write_json(out/'diagnostic_plan.json', plan)
    print(json.dumps({'run': str(out), 'mode': 'solve' if args.solve else 'dry-run',
                      'patterns': plan['patterns'], 'budget': plan['budget']}, ensure_ascii=False), flush=True)
    if not args.solve:
        return 0
    cases, sources, self_checks = [], [], []
    for index, pattern in enumerate(plan['patterns']):
        if index == 0 and reference:
            fields, provenance = reused_fields, reused_provenance
        else:
            record = run_task(cfg, out/('job_'+str(index)), 'planar', pattern, resume=previous is not None)
            fields, provenance = load_case(record['artifact_directory'], cfg, pattern,
                                           plan['geometry']['actual_periodic_width_m'])
        cases.append({pol: central_cell(fields[pol], cfg['si']['cell_width_m']) for pol in ('TE', 'TM')})
        sources.append(provenance)
        self_checks.append({pol: slicing_self_check(fields[pol], cfg) for pol in ('TE', 'TM')})
        # Stop after preserving diagnostic evidence if any extraction/audit fails.
        if not all(check['passed'] for check in self_checks[-1].values()) or not all(
                check['passed'] for check in provenance['power_checks'].values()):
            write_json(out/'diagnostic_failure.json', {'source': provenance, 'slicing_checks': self_checks[-1]})
            raise ValueError('Source power audit or central slicing self-check failed; no extra tasks launched')
    comparisons = {pol: compare_pair(cases[0][pol], cases[1][pol],
                      cfg['physics']['amplitude_V_per_m'], cfg['physics']['incident_n']) for pol in ('TE', 'TM')}
    excluded = any(comparisons[pol][key]['triangle_bound']['incompatible_with_one_percent_for_both']
                   for pol in ('TE', 'TM') for key in ('E', 'H'))
    summary = {'source': 'Original COMSOL complex total fields; arithmetic comparison only',
               'plan': plan, 'sources': sources, 'central_slicing_self_checks': self_checks,
               'comparisons': comparisons, 'identical_K4_prediction_excluded_at_one_percent': excluded,
               'theorem_scope': 'Fixed incident E0/H0 scale, same central samples, recorded discrete FEM fields. '
                   'Any deterministic predictor using only the identical nine bits has the same output for A/B. '
                   'Triangle inequality forces at least one fixed-scale error >= half their separation.',
               'numerical_error_floor_for_this_pair_independently_validated': False,
               'limitations': ['No pair-specific mesh/PML convergence is measured here.',
                   'Existing numerical baselines do not establish a rigorous error bound for these two structures.',
                   'A <=2% pair separation cannot establish locality or acceptance.',
                   'Not a 3D radial/G2 seam test, 160um design, optimization or focus result.'],
               'production_authorized': False}
    for pol in ('TE', 'TM'):
        np.savez_compressed(out/f'central_pair_{pol}.npz', offset_m=cases[0][pol]['offset_m'],
                            E_A=cases[0][pol]['E'], H_A=cases[0][pol]['H'],
                            E_B=cases[1][pol]['E'], H_B=cases[1][pol]['H'],
                            metadata_json=json.dumps({'source': 'COMSOL', 'sources': sources,
                                                       'field_type': 'complex total E/H', 'plan': plan}))
    write_json(out/'fixed_neighborhood_summary.json', summary)
    _render(out, plan, cases, comparisons)
    print(json.dumps({'run': str(out), 'identical_K4_prediction_excluded_at_one_percent': excluded,
                      'fixed_scale_E_H_RMS': {pol: {k: comparisons[pol][k]['fixed_incident_vector_l2']
                                                    for k in ('E', 'H')} for pol in ('TE', 'TM')}}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
