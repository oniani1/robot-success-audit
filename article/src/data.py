"""Extract every number the article's charts plot, from the project's saved results, into x-article-v2/data/.

Reads only: basketball-check/episodes.csv, learning/summary.csv, robot-study/tie.csv,
audit/act-transfer/published/human_classified.csv, <data>/runs/{main,sf}/*.jsonl, and fresh
Meta-World 3.1.2 resets for the plate-slide layouts. Run with the project interpreter:
    .venv/Scripts/python.exe -B x-article-v2/src/data.py
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'x-article-v2' / 'data'
RUNS = Path('<data>/runs')


def rows(rel):
    with (ROOT / rel).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def write(name, records):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)
    print(name, len(records))


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def scoreboard():
    pilot = [r for r in rows('basketball-check/episodes.csv') if r['mode'] == 'script']
    summ = {(r['source'], r['fit']): r for r in rows('learning/summary.csv')}
    td = [r for c in (1, 2, 3) for r in jsonl(RUNS / 'main' / f'tdmpc2-s{c}-v2-v3-mean-seed1.jsonl')]
    sf = jsonl(RUNS / 'sf' / 'sf-basketball-v2-runA-det-seed1.jsonl')
    recs = [
        dict(key='expert', label="Meta-World's built-in expert", who='benchmark', episodes=len(pilot),
             success=sum(int(r['first']) > 0 for r in pilot), through=sum(int(r['through']) for r in pilot),
             rule='any step, 500 steps', source='basketball-check/episodes.csv'),
        dict(key='clones', label='Networks trained to copy it', who='ours', episodes=int(summ['script', 'all']['N']),
             success=int(summ['script', 'all']['success']), through=int(summ['script', 'all']['through']),
             rule='any step, 500 steps', source='learning/summary.csv'),
        dict(key='tdmpc2', label='TD-MPC2, released checkpoints', who='published', episodes=len(td),
             success=sum(r['h100']['final'] for r in td),
             through=sum(r[f"h{r['steps']}"]['passages_tick'] for r in td),
             rule='final step, 100 decisions (TD-MPC2 protocol)', source='<data>/runs/main'),
        dict(key='sf', label='Sample Factory expert, released', who='published', episodes=len(sf),
             success=sum(r['h500']['any_agent'] for r in sf), through=sum(r['h500']['passages_tick'] for r in sf),
             rule='any step, 500 steps', source='<data>/runs/sf'),
        dict(key='edited', label='Networks trained on our edited ending', who='ours', episodes=int(summ['center', 'all']['N']),
             success=int(summ['center', 'all']['success']), through=int(summ['center', 'all']['through']),
             rule='any step, 500 steps', source='learning/summary.csv'),
    ]
    for r in recs:
        r['success_pct'] = round(100 * r['success'] / r['episodes'], 1)
        r['through_pct'] = round(100 * r['through'] / r['episodes'], 1)
    write('scoreboard.csv', recs)


def parking():
    out = []
    for c in (1, 2, 3):
        for r in jsonl(RUNS / 'main' / f'tdmpc2-s{c}-v2-v3-mean-seed1.jsonl'):
            hx, hy = r['hoop_xy']
            b = r['h100']['final_ball']
            out.append(dict(policy='TD-MPC2', ckpt=c, episode=r['episode'], at='decision 100 (scored step)',
                            dx_mm=round(1000 * (b[0] - hx), 2), dy_mm=round(1000 * (b[1] - hy), 2),
                            dz_mm=round(1000 * (b[2] - 0.249), 2), success=r['h100']['final']))
    for r in jsonl(RUNS / 'sf' / 'sf-basketball-v2-runA-det-seed1.jsonl'):
        hx, hy = r['hoop_xy']
        b = r['h500']['final_ball']
        out.append(dict(policy='Sample Factory', ckpt=1, episode=r['episode'], at='step 500',
                        dx_mm=round(1000 * (b[0] - hx), 2), dy_mm=round(1000 * (b[1] - hy), 2),
                        dz_mm=round(1000 * (b[2] - 0.249), 2), success=r['h500']['final']))
    write('parking.csv', out)


def opening_pair():
    t = rows('robot-study/tie.csv')
    a = [r for r in t if r['mode'] == 'script']
    b = [r for r in t if r['mode'] == 'center']
    assert len(a) == len(b) == 500
    ca = cb = 0.0
    out = []
    for ra, rb in zip(a, b):
        ca += float(ra['reward'])
        cb += float(rb['reward'])
        out.append(dict(step=int(ra['step']), reward_A=float(ra['reward']), reward_B=float(rb['reward']),
                        cum_A=round(ca, 3), cum_B=round(cb, 3), success_A=int(ra['success']), success_B=int(rb['success']),
                        z_A_mm=round(1000 * float(ra['rel_z']), 2), z_B_mm=round(1000 * float(rb['rel_z']), 2)))
    write('opening_pair.csv', out)


def act():
    out = []
    for r in rows('audit/act-transfer/published/human_classified.csv'):
        if r['success'] != 'True':
            continue
        out.append(dict(seed=r['seed'], category=r['category'], first_credit_step=r['first4_step'],
                        credit_to_giver_release_steps=r['steps_first4_to_donor_release'],
                        credit_to_giver_release_s=round(int(r['steps_first4_to_donor_release']) / 50, 3)))
    write('act_published.csv', out)


def plates():
    import metaworld
    out = []
    for name in ('plate-slide-v3', 'plate-slide-side-v3'):
        bench = metaworld.MT1(name, seed=9017)
        env = bench.train_classes[name]()
        for i, task in enumerate(bench.train_tasks):
            env.set_task(task)
            env.reset()
            env.step(np.zeros(4))
            cab = env.data.body('puck_goal').xpos
            tgt = env._target_pos
            out.append(dict(task=name, layout=i, cabinet_x_mm=round(1000 * cab[0], 2), cabinet_y_mm=round(1000 * cab[1], 2),
                            target_x_mm=round(1000 * tgt[0], 2), target_y_mm=round(1000 * tgt[1], 2),
                            gap_mm=round(1000 * float(np.hypot(*(cab[:2] - tgt[:2]))), 2)))
        env.close()
    write('plate_targets.csv', out)


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    scoreboard()
    parking()
    opening_pair()
    act()
    plates()
