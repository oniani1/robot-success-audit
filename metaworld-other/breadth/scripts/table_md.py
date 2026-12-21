"""Render per_task.csv as a compact markdown table (written to out/per_task_table.md)."""
import csv
from pathlib import Path

D = Path(__file__).resolve().parents[1]
rows = list(csv.DictReader((D / 'per_task.csv').open()))


def tol(r):
    t = r['tolerance_m']
    try:
        return f"{float(t) * 100:g} cm"
    except ValueError:
        return t or '-'


def attach(r):
    if r['target_fixed'] == '1':
        return 'fixed'
    if r['target_rigid_to_object'] == '1':
        return 'on part'
    return 'independent'


STOP = {'stop in zone': 'yes', 'beyond stop': 'no: beyond', 'interior band': 'no: interior',
        'outside declared range': 'no: outside range', 'continuous': 'n/a', '': '-'}
lines = ['| Task | Randomized (cm) | Target span (cm) | Target | Scenes | Success rule (tol.) | Nominal limit in zone | Replay overrun (median) | Live | Replay [95% CI] | Replay at 500 | Grid | Capture r cm (acc) |',
         '|---|---|---:|---|---:|---|---|---|---:|---|---:|---:|---|']
for r in rows:
    spans = [s for s in r['rand_vec_span_cm'].split() if float(s) >= 0.5]
    rule = r['success_rule'].replace('|', '\\|')
    cells = [r['task'].replace('-v3', ''), ' x '.join(spans) or '-', f"{float(r['target_span_cm']):.1f}", attach(r),
             r['physical_scenes'], f"{rule} ({tol(r)})", STOP[r['joint_stop']], r['replay_overrun_median'] or '-',
             r['live'], f"{r['replay']} [{r['replay_ci95']}]", r['replay_end'], r['grid_any_frac'] or '-',
             (f">= {float(r['max_hit_distance_cm']):.1f} (all hit)" if r['replay'] == '100' else
              f"{float(r['capture_radius_cm']):.1f} ({r['capture_rule_acc']})" if float(r['capture_rule_acc']) >= float(r['capture_base_acc']) + 0.02 else '-')]
    lines.append('| ' + ' | '.join(cells) + ' |')
(D / 'out' / 'per_task_table.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
print('\n'.join(lines[:14]))
