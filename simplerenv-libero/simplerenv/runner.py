"""Persistent job runner: importing sapien/simpler_env over the WSL 9p mount takes ~80 s, so import once and
run each job script (jobs/*.py) in this single simulation process. Create jobs/STOP to exit."""
import io
import os
import runpy
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
T0 = time.time()
import headless_simpler  # noqa: E402,F401

headless_simpler.patch()
print("runner ready, import %.1fs" % (time.time() - T0), flush=True)

JOBS = HERE / "jobs"
JOBS.mkdir(exist_ok=True)
while not (JOBS / "STOP").exists():
    for job in sorted(JOBS.glob("*.py")):
        running = job.with_suffix(".running")
        job.rename(running)
        buf = io.StringIO()
        t = time.time()
        with redirect_stdout(buf), redirect_stderr(buf):
            try:
                runpy.run_path(str(running), run_name="__main__")
            except SystemExit:
                pass
            except Exception:  # noqa: BLE001
                traceback.print_exc()
        buf.write("\n[job wall time %.1fs]\n" % (time.time() - t))
        job.with_suffix(".out").write_text(buf.getvalue(), encoding="utf-8")
        running.rename(job.with_suffix(".done"))
        print("finished", job.name, flush=True)
    time.sleep(1.0)
(JOBS / "STOP").unlink()
print("runner stopped", flush=True)
