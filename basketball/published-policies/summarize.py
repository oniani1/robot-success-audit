"""Aggregate run JSONL files into results.csv and print the tables used in REPORT.md.

python -I summarize.py <data>/runs/main <data>/runs/sample ...
"""
import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load(dirs):
    rows = []
    for d in dirs:
        for f in sorted(Path(d).glob('*.jsonl')):
            rows += [dict(json.loads(line), run=Path(d).name) for line in f.open()]
    return rows


def table(rows):
    groups = {}
    for r in rows:
        groups.setdefault((r['run'], r['checkpoint'], r['env'], r['weld'], r['eval_mode'], r['steps']), []).append(r)
    out = []
    for (run, ckpt, env, weld, mode, steps), g in sorted(groups.items()):
        n = len(g)
        for h in sorted({100, steps}):
            x = [r[f'h{h}'] for r in g]
            succ = [e for e in x if e['any_env']]
            out.append(dict(
                run=run, checkpoint=ckpt, env=env, weld=weld, eval_mode=mode, horizon=h, episodes=n,
                final_step=sum(e['final'] for e in x), any_step=sum(e['any_agent'] for e in x),
                any_env_step=sum(e['any_env'] for e in x),
                passages_obs=sum(e['passages_obs'] > 0 for e in x), passages_400hz=sum(e['passages_tick'] > 0 for e in x),
                passages_10mm_monotone=sum(e['passages_tick_10mm_monotone'] > 0 for e in x),
                down_crossings_any=sum(e['down_crossings_any'] > 0 for e in x),
                grip_at_first_success=f"{sum(e['grip_first_env'] == 1 for e in succ)}/{len(succ)}",
                grip_in_zone_mean=round(sum(e['grip_in_zone'] for e in succ) / max(len(succ), 1), 3),
                zone_steps_mean=round(sum(e['zone_agent_steps'] for e in x) / n, 1),
                first_success_median=sorted(e['first_agent'] for e in succ)[len(succ) // 2] if succ else '',
                ends_held=sum(e['final_touch'] for e in x),
                gripper_opened_after_success=sum(e['max_grip_open_after_first'] > e['grip_at_first'] + 0.2 for e in succ),
                ball_below_rim_at_end=sum(e['final_ball'][2] < 0.249 for e in x),
                sim_warnings=sum(r['sim_warnings'] for r in g),
            ))
    return out


def main():
    rows = load(sys.argv[1:])
    out = table(rows)
    with open(HERE / 'results.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(out[0]))
        w.writeheader()
        w.writerows(out)
    keys = ['run', 'checkpoint', 'env', 'eval_mode', 'horizon', 'episodes', 'final_step', 'any_step', 'passages_obs',
            'passages_400hz', 'grip_at_first_success', 'zone_steps_mean', 'ends_held', 'ball_below_rim_at_end']
    print('| ' + ' | '.join(keys) + ' |')
    print('|' + '---|' * len(keys))
    for o in out:
        print('| ' + ' | '.join(str(o[k]) for k in keys) + ' |')
    print()
    print('| Policy | Env | Actions | Episodes | Horizon | Final step | Any step | Passages (obs / 400 Hz / 10 mm) '
          '| Both pads at first success | Mean steps in zone | Ball gripped at last step | Ball below rim at end |')
    print('|' + '---|' * 12)
    for o in out:
        print(f"| {o['checkpoint']} | {o['env']} | {o['eval_mode']} | {o['episodes']} | {o['horizon']} | {o['final_step']} "
              f"| {o['any_step']} | {o['passages_obs']} / {o['passages_400hz']} / {o['passages_10mm_monotone']} "
              f"| {o['grip_at_first_success']} | {o['zone_steps_mean']} | {o['ends_held']} | {o['ball_below_rim_at_end']} |")


if __name__ == '__main__':
    main()
