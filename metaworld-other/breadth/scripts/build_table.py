"""Merge all outputs into per_task.csv and per_task.md (randomization range vs tolerance vs replay rate)."""
import csv
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parents[1] / 'out'
DEST = Path(__file__).resolve().parents[1]


def load(name, key='task'):
    p = OUT / name
    if not p.exists():
        return {}
    return {r[key]: r for r in csv.DictReader(p.open())}


spans, rec, cap, grid, goal = load('spans.csv'), load('recount.csv'), load('capture.csv'), load('grid_summary.csv'), load('goal_use.csv')
st = {}
if (OUT / 'stops.csv').exists():
    for r in csv.DictReader((OUT / 'stops.csv').open()):
        st.setdefault(r['task'], []).append(r)
ANG = {'door-close-v3', 'faucet-open-v3', 'faucet-close-v3', 'door-open-v3', 'lever-pull-v3'}
jt_rows = list(csv.DictReader((OUT / 'joint_targets.csv').open())) if (OUT / 'joint_targets.csv').exists() else []

# Success rule and tolerance, read from metaworld 3.1.2 envs/<file> (line of the success expression)
RULE = {
 'assembly-v3': ('peg aligned and hooked on the wrench (composite)', '', 'sawyer_assembly_peg_v3.py:164'),
 'basketball-v3': ('|ball - target| (3D)', 0.08, 'sawyer_basketball_v3.py:87'),
 'bin-picking-v3': ('|cube - target| (3D)', 0.05, 'sawyer_bin_picking_v3.py:107'),
 'box-close-v3': ('|lid - target| (3D)', 0.08, 'sawyer_box_close_v3.py:225'),
 'button-press-topdown-v3': ('|button_z - target_z|', 0.024, 'sawyer_button_press_topdown_v3.py:74'),
 'button-press-topdown-wall-v3': ('|button_z - target_z|', 0.024, 'sawyer_button_press_topdown_wall_v3.py:76'),
 'button-press-v3': ('|button_y - target_y|', 0.02, 'sawyer_button_press_v3.py:74'),
 'button-press-wall-v3': ('|button_y - target_y|', 0.03, 'sawyer_button_press_wall_v3.py:76'),
 'coffee-button-v3': ('|button_y - target_y|', 0.02, 'sawyer_coffee_button_v3.py:80'),
 'coffee-pull-v3': ('|mug - target| (3D)', 0.07, 'sawyer_coffee_pull_v3.py:77'),
 'coffee-push-v3': ('|mug - target| (3D)', 0.07, 'sawyer_coffee_push_v3.py:77'),
 'dial-turn-v3': ('|dial point - target| (3D)', 0.07, 'sawyer_dial_turn_v3.py:76'),
 'disassemble-v3': ('wrench z > target z', '', 'sawyer_disassemble_peg_v3.py:215'),
 'door-close-v3': ('|handle - target| (3D)', 0.08, 'sawyer_door_close_v3.py:112'),
 'door-lock-v3': ('|lock_z - target_z|', 0.02, 'sawyer_door_lock_v3.py:78'),
 'door-open-v3': ('|handle_x - target_x| (x only)', 0.08, 'sawyer_door_v3.py:79'),
 'door-unlock-v3': ('|lock_x - target_x|', 0.02, 'sawyer_door_unlock_v3.py:76'),
 'drawer-close-v3': ('|handle - target| (3D)', 0.055, 'sawyer_drawer_close_v3.py:81'),
 'drawer-open-v3': ('|handle - target| (3D)', 0.03, 'sawyer_drawer_open_v3.py:79'),
 'faucet-close-v3': ('|handle end - target| (3D)', 0.07, 'sawyer_faucet_close_v3.py:77'),
 'faucet-open-v3': ('|handle end - target| (3D)', 0.07, 'sawyer_faucet_open_v3.py:76'),
 'hammer-v3': ('nail joint > 0.09 m', '', 'sawyer_hammer_v3.py:204'),
 'hand-insert-v3': ('|obj - target| (3D)', 0.05, 'sawyer_hand_insert_v3.py:84'),
 'handle-press-side-v3': ('|handle_z - target_z|', 0.02, 'sawyer_handle_press_side_v3.py:91'),
 'handle-press-v3': ('|handle_z - target_z|', 0.02, 'sawyer_handle_press_v3.py:78'),
 'handle-pull-side-v3': ('scaled |handle - target|', 0.08, 'sawyer_handle_pull_side_v3.py:79'),
 'handle-pull-v3': ('|handle_z - target_z|', 0.05, 'sawyer_handle_pull_v3.py:78'),
 'lever-pull-v3': ('|lever angle - desired|', 'pi/24 rad', 'sawyer_lever_pull_v3.py:92'),
 'peg-insert-side-v3': ('|peg head - target| (3D)', 0.07, 'sawyer_peg_insertion_side_v3.py:115'),
 'peg-unplug-side-v3': ('|peg - target| (3D)', 0.07, 'sawyer_peg_unplug_side_v3.py:75'),
 'pick-out-of-hole-v3': ('|obj - target| (3D)', 0.07, 'sawyer_pick_out_of_hole_v3.py:79'),
 'pick-place-v3': ('|obj - target| (3D)', 0.07, 'sawyer_pick_place_v3.py:98'),
 'pick-place-wall-v3': ('|obj - target| (3D)', 0.07, 'sawyer_pick_place_wall_v3.py:98'),
 'plate-slide-back-side-v3': ('|puck - target| (3D)', 0.07, 'sawyer_plate_slide_back_side_v3.py:93'),
 'plate-slide-back-v3': ('|puck - target| (3D)', 0.07, 'sawyer_plate_slide_back_v3.py:78'),
 'plate-slide-side-v3': ('|puck - target| (3D)', 0.07, 'sawyer_plate_slide_side_v3.py:78'),
 'plate-slide-v3': ('|puck - target| (3D)', 0.07, 'sawyer_plate_slide_v3.py:80'),
 'push-back-v3': ('|puck - target| (3D)', 0.07, 'sawyer_push_back_v3.py:82'),
 'push-v3': ('|puck - target| (3D)', 0.05, 'sawyer_push_v3.py:101'),
 'push-wall-v3': ('|puck - target| (3D)', 0.07, 'sawyer_push_wall_v3.py:102'),
 'reach-v3': ('|hand - target| (3D)', 0.05, 'sawyer_reach_v3.py:86'),
 'reach-wall-v3': ('|hand - target| (3D)', 0.05, 'sawyer_reach_wall_v3.py:88'),
 'shelf-place-v3': ('|obj - target| (3D)', 0.07, 'sawyer_shelf_place_v3.py:81'),
 'soccer-v3': ('|ball - target| (3D)', 0.07, 'sawyer_soccer_v3.py:82'),
 'stick-pull-v3': ('|handle - target| <= 0.12 and stick inserted', 0.12, 'sawyer_stick_pull_v3.py:84'),
 'stick-push-v3': ('|container - target| <= 0.12 and stick grasped+lifted', 0.12, 'sawyer_stick_push_v3.py:82,91'),
 'sweep-into-v3': ('|puck - target| (3D)', 0.05, 'sawyer_sweep_into_goal_v3.py:84'),
 'sweep-v3': ('|puck - target| (3D)', 0.05, 'sawyer_sweep_v3.py:83'),
 'window-close-v3': ('|handle - target| (3D)', 0.05, 'sawyer_window_close_v3.py:96'),
 'window-open-v3': ('|handle - target| (3D)', 0.05, 'sawyer_window_open_v3.py:92'),
}

MECH = {
 'plate-slide-side-v3': 'A1: one physical scene; expert never reads goal (one identical command sequence in all 100 layouts); goal box 5x12 cm has 3D circumradius 6.7 cm < 7 cm, so one puck position satisfies every possible goal (steps 54-57); 0/100 at step 500',
 'plate-slide-back-v3': 'A2: one physical scene; expert never reads goal; goal is a 20 cm segment the puck sweeps; any-step rule credits the pass; 0/100 at step 500 (live too)',
 'plate-slide-back-side-v3': 'A2: as plate-slide-back (20 cm segment swept; 0/100 at step 500)',
 'door-close-v3': 'B end-of-travel: door closes against an effective stop (overrun <=1.8 deg); success = within 10.0 deg of closed; target fixed to door; 36 cm panel vs +/-5 cm shift; grid 81/81, end 100%',
 'drawer-close-v3': 'B end-of-travel: drawer rests 4.1 mm past its nominal closed limit; success = within 3.1 cm of closed; target fixed to drawer; 20 cm front vs 20 cm x-range; grid 41/41, end 100%',
 'faucet-open-v3': 'B2 pass-through: lever overruns its +90 deg soft limit by 36 deg (median); success band 79-111 deg crossed en route; target fixed to base; 11 cm lever vs +/-2.5 cm y; grid 81/81; end 67/100',
 'faucet-close-v3': 'B2 pass-through: overrun 29 deg (median); band -117..-72 deg; misses only at far x edge; grid 0.94',
 'handle-press-v3': 'B2 pass-through: handle overruns its soft limit by 51 mm (median); success band 7.7-11.7 cm of travel; misses when the fixed path misses the handle; grid 0.86; end 43/100',
 'handle-press-side-v3': 'B2 pass-through: overrun 40 mm (median); grid 0.90; end 43/100',
 'button-press-wall-v3': 'B3 overdrive: threshold is 3.1 mm beyond the soft stop; replay overdrives 12-25 mm; grid 0.92',
 'button-press-v3': 'B3 overdrive: threshold 13.1 mm beyond the soft stop',
 'button-press-topdown-v3': 'B3 overdrive: threshold 9.2 mm beyond the soft stop',
 'button-press-topdown-wall-v3': 'B3 overdrive: threshold 9.2 mm beyond the soft stop',
 'drawer-open-v3': 'B: success at/after open limit; drawer pulled 39 mm past it (median); capture radius ~7.4 cm (threshold-rule accuracy 0.99)',
 'window-close-v3': 'B: limit in zone (overrun 3 mm median); capture radius ~10.6 cm (accuracy 1.00)',
 'window-open-v3': 'B: limit in success zone',
 'coffee-button-v3': 'B: limit in success zone',
 'door-unlock-v3': 'B: limit in success zone',
 'door-lock-v3': 'B: limit in success zone',
 'handle-pull-v3': 'B: limit in success zone',
 'handle-pull-side-v3': 'B: limit in success zone; replay 0/100',
 'lever-pull-v3': 'success pose (q=-pi/2 +/- pi/24) lies outside the declared joint range [0, 1.57]; lever overruns it by up to 140 deg',
 'dial-turn-v3': 'continuous dial (range +/-pi); success set wraps',
 'door-open-v3': 'C interior band: success band 79.4-104.0 deg, stop at 114.6 deg not in band; replay ends ~113 deg; end 0/100; capture radius ~4.6 cm (accuracy 0.95)',
 'stick-push-v3': 'D: container start identical in all layouts; target varies 4.9 cm inside the 12 cm radius (push needs no goal information); stick (5x4 cm) must be grasped and lifted',
 'hammer-v3': 'E: nail and goal identical in every layout; only the hammer moves (20x9.4 cm); expert must grasp the hammer',
 'basketball-v3': 'D: free object + independent goal; ball 20x10 cm, hoop 20x4.9 cm vs 8 cm radius',
 'pick-out-of-hole-v3': 'D: one physical scene; goal varies 20x10x15 cm vs 7 cm',
 'bin-picking-v3': 'target fixed; cube varies 18x10 cm',
 'sweep-into-v3': 'target fixed; puck varies 20x10 cm',
}

rows = []
jt = {}
for r in jt_rows:
    jt.setdefault(r['task'], []).append(r)
for t in sorted(spans):
    s, c = spans[t], rec[t]
    rule, tol, src = RULE[t]
    j = jt.get(t)
    stop = ''
    if j:
        within = sum(int(x['reachable_within_limits']) for x in j)
        inc = sum(int(x['includes_lo']) or int(x['includes_hi']) for x in j)
        stop = 'beyond stop' if within == 0 else ('stop in zone' if inc == len(j) else 'interior band')
        if t == 'lever-pull-v3':
            stop = 'outside declared range'
        if t == 'dial-turn-v3':
            stop = 'continuous'
    g = grid.get(t, {})
    rows.append(dict(
        task=t, success_rule=rule, tolerance_m=tol, source=f'metaworld/envs/{src}',
        randomized_dims=s['rand_dims'], rand_vec_span_cm=s['rand_span'],
        object_span_cm=s['obj1_maxpair_cm'], target_span_cm=s['target_maxpair_cm'],
        target_rigid_to_object=int(float(s['target_minus_obj1_maxpair_cm']) < 1.0 and float(s['target_maxpair_cm']) > 0),
        target_fixed=int(float(s['target_maxpair_cm']) == 0),
        physical_scenes=s['unique_physical'],
        target_span_over_2tol=(round(float(s['target_maxpair_cm']) / 100 / (2 * tol), 2) if isinstance(tol, float) else ''),
        expert_goal_sensitive_steps=goal.get(t, {}).get('goal_sensitive_steps', ''),
        joint_stop=stop,
        live=c['live'], replay=c['replay'], replay_ci95=f"{float(c['replay_lo'])*100:.1f}-{float(c['replay_hi'])*100:.1f}",
        replay_end=c['replay_end'], live_end=c['live_end'],
        grid_any_frac=g.get('any_frac_trapezoid', ''), grid_end_frac=g.get('end_frac_trapezoid', ''),
        capture_rule_acc=cap[t]['acc_euclid'], capture_radius_cm=cap[t]['thr_euclid_cm'],
        capture_base_acc=cap[t]['base_rate_acc'],
        max_hit_distance_cm=s['src_dist_cm_hit_max'],
        source_pos_in_box=cap[t]['source_position_in_box'],
        replay_overrun_median=(f"{np.median([float(x['max_past_limit']) for x in st[t]]) * (57.29578 if t in ANG else 1000):.1f} {'deg' if t in ANG else 'mm'}" if t in st and t not in ('door-open-v3', 'lever-pull-v3') else ''),
        follow_up=c['follow_up'], mechanism=MECH.get(t, '')))
with (DEST / 'per_task.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: (-int(r['replay']), r['task'])))
print('wrote', DEST / 'per_task.csv', len(rows))
