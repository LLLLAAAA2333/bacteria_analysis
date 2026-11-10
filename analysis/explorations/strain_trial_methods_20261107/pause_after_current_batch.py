"""Finish the six active folds, then stop this local run at the user's request."""
from pathlib import Path
import json
import os
import signal
import subprocess
import time

OUT=Path(__file__).resolve().parent
RUNNER_PID=68788
TARGET_FOLDS=list(range(12))


def process_tree():
    rows=subprocess.check_output(['ps','-axo','pid,ppid,command'],text=True).splitlines()[1:]
    processes={}
    for row in rows:
        fields=row.strip().split(None,2)
        if len(fields)==3:processes[int(fields[0])]=(int(fields[1]),fields[2])
    if RUNNER_PID not in processes or 'run_comparison.py' not in processes[RUNNER_PID][1]:return []
    selected={RUNNER_PID}
    while True:
        new={pid for pid,(parent,_) in processes.items() if parent in selected}
        if new<=selected:break
        selected|=new
    return sorted(selected)


request=dict(request='Finish active folds 6–11, retain completed folds 0–11, then pause local computation.',
             target_folds=TARGET_FOLDS,runner_pid=RUNNER_PID,status='waiting_for_current_batch')
(OUT/'pause_request.json').write_text(json.dumps(request,ensure_ascii=False,indent=2))
while not all((OUT/'folds'/f'{fold:02d}'/'fold.json').exists() for fold in TARGET_FOLDS):
    if not process_tree():
        raise RuntimeError('Runner stopped before all requested folds completed; inspect run.log')
    time.sleep(2)
pids=process_tree()
for pid in pids:
    try:os.kill(pid,signal.SIGTERM)
    except ProcessLookupError:pass
time.sleep(2)
request.update(status='local_computation_paused',terminated_pids=pids,
               completed_folds=[int(p.parent.name) for p in sorted((OUT/'folds').glob('*/fold.json'))])
(OUT/'pause_request.json').write_text(json.dumps(request,ensure_ascii=False,indent=2))
manifest=json.loads((OUT/'manifest.json').read_text())
manifest.update(status='paused_after_current_batch',completed_outer_folds=request['completed_folds'],
                pause_reason='User will resume remaining folds on a stronger Linux server.')
(OUT/'manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(request,ensure_ascii=False,indent=2),flush=True)
