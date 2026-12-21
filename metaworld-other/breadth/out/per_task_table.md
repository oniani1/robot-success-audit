| Task | Randomized (cm) | Target span (cm) | Target | Scenes | Success rule (tol.) | Nominal limit in zone | Replay overrun (median) | Live | Replay [95% CI] | Replay at 500 | Grid | Capture r cm (acc) |
|---|---|---:|---|---:|---|---|---|---:|---|---:|---:|---|
| door-close | 9.9 x 9.4 | 12.4 | on part | 100 | \|handle - target\| (3D) (8 cm) | yes | 1.0 deg | 100 | 100 [96.3-100.0] | 100 | 1.0 | >= 10.1 (all hit) |
| drawer-close | 19.9 | 19.9 | on part | 100 | \|handle - target\| (3D) (5.5 cm) | yes | 4.1 mm | 100 | 100 [96.3-100.0] | 100 | 1.0 | >= 10.3 (all hit) |
| faucet-open | 9.9 x 4.7 | 10.4 | on part | 100 | \|handle end - target\| (3D) (7 cm) | yes | 35.6 deg | 100 | 100 [96.3-100.0] | 67 | 1.0 | >= 6.5 (all hit) |
| plate-slide-back-side | 19.9 | 19.9 | independent | 1 | \|puck - target\| (3D) (7 cm) | - | - | 100 | 100 [96.3-100.0] | 0 | 1.0 | >= 18.8 (all hit) |
| plate-slide-back | 19.9 | 19.9 | independent | 1 | \|puck - target\| (3D) (7 cm) | - | - | 100 | 100 [96.3-100.0] | 0 | 1.0 | >= 18.8 (all hit) |
| plate-slide-side | 5.0 x 11.9 | 12.1 | independent | 1 | \|puck - target\| (3D) (7 cm) | - | - | 100 | 100 [96.3-100.0] | 0 | 1.0 | >= 6.8 (all hit) |
| faucet-close | 19.9 x 4.7 | 19.9 | on part | 100 | \|handle end - target\| (3D) (7 cm) | yes | 28.7 deg | 100 | 93 [86.3-96.6] | 78 | 0.938 | - |
| button-press-wall | 9.9 x 4.7 | 10.4 | on part | 100 | \|button_y - target_y\| (3 cm) | no: beyond | 12.3 mm | 95 | 92 [85.0-95.9] | 33 | 0.922 | 5.9 (0.96) |
| handle-press | 19.9 x 9.4 | 20.9 | on part | 100 | \|handle_z - target_z\| (2 cm) | yes | 51.3 mm | 100 | 90 [82.6-94.5] | 43 | 0.859 | 11.9 (0.92) |
| handle-press-side | 9.9 x 9.4 | 12.4 | on part | 100 | \|handle_z - target_z\| (2 cm) | yes | 39.6 mm | 100 | 89 [81.4-93.7] | 43 | 0.895 | - |
| drawer-open | 19.9 | 19.9 | on part | 100 | \|handle - target\| (3D) (3 cm) | yes | 38.6 mm | 100 | 78 [68.9-85.0] | 44 | 0.725 | 7.4 (0.99) |
| coffee-button | 19.9 x 9.4 | 20.9 | on part | 100 | \|button_y - target_y\| (2 cm) | yes | - | 100 | 74 [64.6-81.6] | 23 | - | 10.2 (0.85) |
| window-close | 14.1 | 14.1 | on part | 100 | \|handle - target\| (3D) (5 cm) | yes | 3.0 mm | 100 | 71 [61.5-79.0] | 71 | 0.713 | 10.6 (1.0) |
| door-unlock | 19.9 x 4.7 | 19.9 | on part | 100 | \|lock_x - target_x\| (2 cm) | yes | - | 100 | 69 [59.4-77.2] | 51 | - | - |
| button-press | 19.9 x 4.7 | 19.9 | on part | 100 | \|button_y - target_y\| (2 cm) | no: beyond | - | 100 | 67 [57.3-75.4] | 52 | - | 7.1 (0.93) |
| stick-push | 5.0 x 4.0 x 4.9 | 4.9 | independent | 100 | \|container - target\| <= 0.12 and stick grasped+lifted (12 cm) | - | - | 100 | 65 [55.3-73.6] | 0 | 0.625 | 3.7 (0.7) |
| button-press-topdown-wall | 19.9 x 9.4 | 20.9 | on part | 100 | \|button_z - target_z\| (2.4 cm) | no: beyond | - | 100 | 56 [46.2-65.3] | 13 | - | 7.1 (0.71) |
| door-open | 9.9 x 9.4 | 12.4 | on part | 100 | \|handle_x - target_x\| (x only) (8 cm) | no: interior | - | 97 | 35 [26.4-44.7] | 0 | 0.395 | 4.5 (0.95) |
| plate-slide | 19.9 x 4.9 | 20.0 | independent | 100 | \|puck - target\| (3D) (7 cm) | - | - | 100 | 34 [25.5-43.7] | 34 | - | 7.1 (1.0) |
| reach-wall | 9.9 x 4.9 x 10.0 x 4.9 x 24.7 | 25.6 | independent | 100 | \|hand - target\| (3D) (5 cm) | - | - | 100 | 31 [22.8-40.6] | 7 | - | 8.4 (0.85) |
| window-open | 19.9 x 18.8 | 24.9 | on part | 100 | \|handle - target\| (3D) (5 cm) | yes | - | 100 | 31 [22.8-40.6] | 26 | - | 6.0 (0.76) |
| box-close | 10.0 x 4.9 x 19.9 x 7.4 | 20.5 | independent | 100 | \|lid - target\| (3D) (8 cm) | - | - | 93 | 29 [21.0-38.5] | 2 | - | 8.0 (0.74) |
| button-press-topdown | 19.9 x 9.4 | 20.9 | on part | 100 | \|button_z - target_z\| (2.4 cm) | no: beyond | - | 100 | 28 [20.1-37.5] | 3 | - | 5.9 (0.99) |
| coffee-push | 19.9 x 8.9 x 9.8 x 5.0 | 10.4 | independent | 100 | \|mug - target\| (3D) (7 cm) | - | - | 100 | 25 [17.5-34.3] | 18 | - | 2.7 (0.78) |
| sweep-into | 19.7 x 10.0 | 0.0 | fixed | 100 | \|puck - target\| (3D) (5 cm) | - | - | 84 | 21 [14.2-30.0] | 3 | - | 2.7 (0.89) |
| lever-pull | 19.9 x 9.4 | 20.9 | on part | 100 | \|lever angle - desired\| (pi/24 rad) | no: outside range | - | 100 | 18 [11.7-26.7] | 0 | - | 3.5 (0.86) |
| push-wall | 9.9 x 4.9 x 10.0 x 4.9 x 1.0 | 10.1 | independent | 100 | \|puck - target\| (3D) (7 cm) | - | - | 100 | 17 [10.9-25.5] | 2 | - | 4.3 (0.92) |
| bin-picking | 17.9 x 9.9 | 0.0 | fixed | 100 | \|cube - target\| (3D) (5 cm) | - | - | 100 | 15 [9.3-23.3] | 14 | - | 3.5 (0.98) |
| coffee-pull | 10.0 x 4.8 x 19.9 x 9.2 | 20.9 | independent | 100 | \|mug - target\| (3D) (7 cm) | - | - | 100 | 15 [9.3-23.3] | 13 | - | 2.5 (0.87) |
| handle-pull | 19.9 x 9.4 | 20.9 | on part | 100 | \|handle_z - target_z\| (5 cm) | yes | - | 100 | 14 [8.5-22.1] | 14 | - | 3.3 (0.88) |
| soccer | 19.7 x 9.4 x 19.9 x 9.9 | 21.3 | independent | 100 | \|ball - target\| (3D) (7 cm) | - | - | 93 | 14 [8.5-22.1] | 13 | - | 8.6 (0.88) |
| door-lock | 19.9 x 4.7 | 19.9 | on part | 100 | \|lock_z - target_z\| (2 cm) | yes | - | 100 | 13 [7.8-21.0] | 13 | - | - |
| pick-out-of-hole | 19.9 x 9.9 x 14.8 | 23.8 | independent | 1 | \|obj - target\| (3D) (7 cm) | - | - | 100 | 13 [7.8-21.0] | 2 | - | 5.4 (0.96) |
| pick-place-wall | 9.9 x 4.9 x 10.0 x 4.9 x 24.7 | 25.6 | independent | 100 | \|obj - target\| (3D) (7 cm) | - | - | 100 | 10 [5.5-17.4] | 2 | - | 5.4 (0.96) |
| stick-pull | 9.9 x 9.9 x 10.0 x 9.9 | 12.2 | independent | 100 | \|handle - target\| <= 0.12 and stick inserted (12 cm) | - | - | 94 | 10 [5.5-17.4] | 3 | - | - |
| disassemble | 9.9 x 14.9 x 19.4 x 14.5 | 17.0 | independent | 100 | wrench z > target z (-) | - | - | 93 | 9 [4.8-16.2] | 8 | - | 4.6 (0.96) |
| assembly | 19.9 x 9.9 | 20.1 | independent | 100 | peg aligned and hooked on the wrench (composite) (-) | - | - | 100 | 8 [4.1-15.0] | 8 | - | 2.3 (0.98) |
| hammer | 19.9 x 9.4 | 0.0 | fixed | 100 | nail joint > 0.09 m (-) | - | - | 100 | 8 [4.1-15.0] | 8 | - | - |
| dial-turn | 19.9 x 9.4 | 20.9 | on part | 100 | \|dial point - target\| (3D) (7 cm) | n/a | - | 100 | 6 [2.8-12.5] | 6 | - | - |
| push-back | 19.6 x 5.0 x 19.8 x 9.6 | 20.9 | independent | 100 | \|puck - target\| (3D) (7 cm) | - | - | 100 | 6 [2.8-12.5] | 6 | - | - |
| push | 19.7 x 9.4 x 19.9 x 9.9 x 1.0 | 21.3 | independent | 100 | \|puck - target\| (3D) (5 cm) | - | - | 100 | 5 [2.2-11.2] | 1 | - | 5.2 (0.97) |
| peg-insert-side | 19.9 x 19.8 x 10.0 x 29.6 | 30.0 | independent | 100 | \|peg head - target\| (3D) (7 cm) | - | - | 100 | 3 [1.0-8.5] | 2 | - | - |
| reach | 19.7 x 9.4 x 19.9 x 9.9 x 24.7 | 27.0 | independent | 100 | \|hand - target\| (3D) (5 cm) | - | - | 100 | 2 [0.6-7.0] | 2 | - | - |
| sweep | 19.9 x 9.4 | 9.4 | independent | 100 | \|puck - target\| (3D) (5 cm) | - | - | 100 | 2 [0.6-7.0] | 2 | - | - |
| hand-insert | 19.4 x 10.0 x 8.0 x 7.9 | 10.6 | independent | 100 | \|obj - target\| (3D) (5 cm) | - | - | 100 | 1 [0.2-5.4] | 1 | - | - |
| pick-place | 19.7 x 9.4 x 19.9 x 9.9 x 24.7 | 27.0 | independent | 100 | \|obj - target\| (3D) (7 cm) | - | - | 100 | 1 [0.2-5.4] | 1 | - | - |
| basketball | 19.9 x 9.9 x 19.9 x 4.9 | 20.0 | independent | 100 | \|ball - target\| (3D) (8 cm) | - | - | 98 | 0 [0.0-3.7] | 0 | - | - |
| handle-pull-side | 9.9 x 9.4 | 12.4 | on part | 100 | scaled \|handle - target\| (8 cm) | yes | - | 100 | 0 [0.0-3.7] | 0 | - | - |
| peg-unplug-side | 9.9 x 18.8 | 19.8 | on part | 100 | \|peg - target\| (3D) (7 cm) | - | - | 97 | 0 [0.0-3.7] | 0 | - | - |
| shelf-place | 19.9 x 9.9 x 19.9 x 9.9 | 20.1 | independent | 100 | \|obj - target\| (3D) (7 cm) | - | - | 91 | 0 [0.0-3.7] | 0 | - | - |
