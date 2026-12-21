# Environment used for every result in ../REPORT.md (Windows 11, Python 3.10, CPU only).
# robosuite 1.4.1 is the version recorded in the datasets' env_args ("env_version": "1.4.1").
$env:UV_CACHE_DIR = "<data>\downloads\robomimic\uv-cache"
$venv = "<data>\envs\robomimic"
uv venv --python 3.10 $venv
$py = "$venv\Scripts\python.exe"
uv pip install --python $py "robosuite==1.4.1" "mujoco==2.3.7" "numpy==1.26.4" h5py pillow imageio imageio-ffmpeg matplotlib psutil tqdm termcolor pandas pypdf
uv pip install --python $py --index-url https://download.pytorch.org/whl/cpu "torch==2.2.2" "torchvision==0.17.2"
uv pip install --python $py --no-deps "robomimic==0.3.0"   # its egl_probe dependency does not build on Windows
uv pip install --python $py tensorboardX

$sp = "$venv\Lib\site-packages"
# Windows workarounds; none of them touches physics or checker code:
# 1. robosuite 1.4.1 loads utils\mujoco.dll on Windows but the wheel does not ship it.
Copy-Item "$sp\mujoco\mujoco.dll" "$sp\robosuite\utils\mujoco.dll"
# 2. robosuite forces MUJOCO_GL=egl when MUJOCO_GPU_RENDERING is True, which Windows rejects.
(Get-Content "$sp\robosuite\macros.py") -replace '^MUJOCO_GPU_RENDERING = True', 'MUJOCO_GPU_RENDERING = False' |
    Where-Object { $_ -notmatch '^\s*#' } | Set-Content -Encoding utf8 "$sp\robosuite\macros_private.py"
# 3. robomimic 0.3.0 imports mujoco_py at module level only to name an exception class.
New-Item -ItemType Directory -Force "$sp\mujoco_py" | Out-Null
Set-Content -Encoding utf8 "$sp\mujoco_py\__init__.py" "class builder:`n    class MujocoException(Exception):`n        pass"

# Data (PH low_dim, robosuite v1.4.1 extraction) and robomimic v0.1 model-zoo BC-RNN checkpoints.
# The Stanford server returns 503 to parallel downloads: fetch one at a time.
foreach ($t in "lift", "can", "square", "transport", "tool_hang") {
    New-Item -ItemType Directory -Force "<data>\downloads\robomimic\data\$t" | Out-Null
    curl.exe -s -o "<data>\downloads\robomimic\data\$t\low_dim_v141.hdf5" "http://downloads.cs.stanford.edu/downloads/rt_benchmark/$t/ph/low_dim_v141.hdf5"
}
New-Item -ItemType Directory -Force "<data>\downloads\robomimic\ckpt" | Out-Null
foreach ($u in "square/bc_rnn/square_ph_low_dim_epoch_1850_succ_84.pth", "transport/bc_rnn/transport_ph_low_dim_epoch_1000_succ_78.pth", "tool_hang/bc_rnn/tool_hang_ph_low_dim_epoch_2000_succ_14.pth") {
    curl.exe -s -o ("<data>\downloads\robomimic\ckpt\" + (Split-Path $u -Leaf)) "http://downloads.cs.stanford.edu/downloads/rt_benchmark/model_zoo/$u"
}
# The checkpoints' pickles reference only collections.OrderedDict, torch.FloatStorage and
# torch._utils._rebuild_tensor_v2 (checked with pickletools), so policy_rollouts.py loads them with weights_only=True.
