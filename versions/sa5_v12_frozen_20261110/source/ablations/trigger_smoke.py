"""Start the smoke once after the benchmark releases the machine."""
import os
import subprocess
import sys
from coordinator import R, predecessor_complete

if __name__ == '__main__':
    if (R/'SMOKE.json').exists():
        print('Smoke receipt exists')
    elif not predecessor_complete():
        print('Waiting for benchmark completion, final audit and process exit')
    else:
        claim=R/'smoke_trigger.claim'
        try:
            with claim.open('x',encoding='utf8') as f:
                f.write('Automatic benchmark handoff\n')
        except FileExistsError:
            print('Smoke already dispatched; inspect smoke_trigger.log')
        else:
            with (R/'smoke_trigger.log').open('ab') as log:
                proc=subprocess.Popen([sys.executable,'-B','-X','utf8',str(R/'repo/smoke.py')],
                                      cwd=R, stdout=log, stderr=subprocess.STDOUT,
                                      env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1'),
                                      creationflags=subprocess.CREATE_NO_WINDOW|subprocess.CREATE_NEW_PROCESS_GROUP)
                f=open(claim,'a',encoding='utf8')
                with f:f.write(f'{proc.pid}\n')
                print(f'Smoke dispatched, PID {proc.pid}')
