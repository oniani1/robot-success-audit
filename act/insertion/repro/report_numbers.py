"""Print every published-policy number cited in REPORT.md, straight from the result files.

Usage: python -I report_numbers.py DATA_POLICY_DIR
"""
import json
import os
import sys

import numpy as np

D = sys.argv[1]
r = json.load(open(os.path.join(D, 'human500_summary.json')))
s, E = r['summary'], r['episodes']
C = [e for e in E if e['success_500']]
alt = json.load(open(os.path.join(D, 'alternative_rules.json')))


def q(v, p=(0, 25, 50, 75, 100)):
    return [round(float(x), 3) for x in np.percentile(v, p)]


print('episodes', s['episodes'], 'seeds', s['seeds'])
print('success_400', s['success_400'], s['success_400_pct'], s['success_400_wilson95'])
print('success_500', s['success_500'], s['success_500_pct'], s['success_500_wilson95'])
print('max reward hist @400', s['max_reward_hist_400'])
print('categories (500) among credited', s['categories_500_among_success_500'])
print('categories (400-step judgement) among credited@400', s['categories_400_among_success_400'])
print('sustained', s['sustained_500'], s['sustained_500_pct_of_success'], s['sustained_500_wilson95'])
print('sensitivity', {k: v for k, v in s.items() if 'threshold' in k})
print('steps first4 -> dwell', s['steps_first4_to_dwell'])
print('table at first credit', s['at_first4_table'], '| table at any reward-4 step', s['any_table_while_4'])
print('both held at first credit', s['at_first4_both_held'],
      '| both held at end', sum(e['end']['peg_held_right'] and e['end']['socket_held_left'] for e in C))
print('end reward 4', s['end_reward_4'], '| end inserted', s['end_inserted'])
print('pin bouts median', s['pin_touch_bouts_median'], '| frac4 after credit quartiles', q([e['frac4_after_first'] for e in C]))
print('first4 step min/q1/median/q3/max', q([e['first4_step'] for e in C]))
print('credited only after 400', [(e['seed'], e['first4_step']) for e in C if e['first4_step'] > 400])
print('credited in last 0.5 s before 400', [(e['seed'], e['first4_step']) for e in C if 376 <= e['first4_step'] <= 400])
print('deepest corner at first credit min/med/max', q([e['at_first4']['depth_mm'] for e in C], (0, 50, 100)))
print('centre depth at first credit min/med/max', q([e['at_first4']['centre_depth_mm'] for e in C], (0, 50, 100)))
print('pin dist at first credit (mm) min/med/max', q([e['at_first4']['pin_dist_mm'] for e in C], (0, 50, 100)))
print('tilt at first credit median/max', s['at_first4_misalign_deg'])
print('reversed-order pin contacts', s['pin_contacts_missed_by_ordered_check'])
sp = sorted(((e['max_peg_speed_m_s'], e['seed'], e['success_500']) for e in E), reverse=True)
print('top peg speeds', sp[:4], '| episodes > 2 m/s', sum(v > 2 for v, *_ in sp))
print('deep (corner >= 19 mm) without credit', s['deep_without_credit'])
print('NOT sustained:')
for e in C:
    if not e['category'].startswith('sustained'):
        print('  ', e['seed'], e['category'], 'first4', e['first4_step'], 'longest_deep', e['longest_deep_run_after_first4'],
              'end', {k: e['end'][k] for k in ('reward', 'depth_mm', 'inserted', 'peg_table', 'socket_table',
                                               'peg_held_right', 'socket_held_left')})
print('alternative rules:')
for k, v in alt['alternative_rules'].items():
    print('  ', k, v)
print('events', json.dumps(alt['events'])[:600])
