# Reproduce every number in ../REPORT.md (Windows PowerShell 5.1, run from this folder).
# Inputs are on D: (see ../REPORT.md, "Setup"); outputs go to ../results and ../figures.
# At most three of these were run at once on a shared machine; each is single-threaded.

$py = "<data>\envs\robomimic\Scripts\python.exe"
$ck = "<data>\downloads\robomimic\ckpt"
$env:OPENBLAS_NUM_THREADS = "1"; $env:OMP_NUM_THREADS = "1"; $env:MKL_NUM_THREADS = "1"

# 0. Per-state scan of all 1,000 PH demos with the unmodified checker (needed by everything below)
& $py -B scan_demos.py lift can square tool_hang transport

# F1. ToolHang: momentary credit at the 5 % hook-insertion edge
& $py -B continue_demos.py tool_hang first 2 hold,ghost      # first credit -> 2 s, robot frozen / non-colliding
& $py -B toolhang_components.py                            # which sub-condition fails 2 s later
& $py -B continue_demos.py tool_hang final 2 ghost          # same from the demos' last saved state (control)
& $py -B policy_rollouts.py tool_hang "$ck\tool_hang_ph_low_dim_epoch_2000_succ_14.pth" 50 700 100000
& $py -B replay_policy_episode.py tool_hang "$ck\tool_hang_ph_low_dim_epoch_2000_succ_14.pth" 13 100000 700
& $py -B fig_toolhang.py demo_60

# F2. Square: the 'released' proxy cannot see a handle grasp
& $py -B square_never_release.py 50                         # constructed never-release continuations
& $py -B continue_demos.py square first 2                   # hold / open / away / carry from first credit
& $py -B policy_rollouts.py square "$ck\square_ph_low_dim_epoch_1850_succ_84.pth" 50 400 100000
& $py -B fig_square.py demo_43

# F3. ToolHang: 'robot not touching the tool' only looks at the two fingerpads
& $py -B toolhang_contacts.py                               # robot-tool contacts and forces at first credit
# (the ghost rows of results/tool_hang_continue_first.csv split by contact are printed by summarize.py)

# Context: Transport BC-RNN and the stored last-transition labels
& $py -B policy_rollouts.py transport "$ck\transport_ph_low_dim_epoch_1000_succ_78.pth" 30 700 100000
& $py -B final_label.py can square tool_hang

& $py -B summarize.py
