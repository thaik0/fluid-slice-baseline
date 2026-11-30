"""Watch one non-array Slurm job over authenticated SSH; no model/API calls."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import time

TERMINAL={'COMPLETED','FAILED','CANCELLED','TIMEOUT','NODE_FAIL','BOOT_FAIL','OUT_OF_MEMORY','PREEMPTED','DEADLINE','REVOKED'}


def parse_accounting(output,job):
    rows=[]
    for line in output.splitlines():
        fields=line.split('|')
        if len(fields)>=4 and fields[0]==job:
            state=fields[1].split()[0].rstrip('+')
            rows.append(dict(job=job,state=state,exit_code=fields[2],elapsed_seconds=fields[3]))
    if len(rows)!=1:raise ValueError('Job accounting is not yet available or job is not a single allocation')
    return rows[0]


def poll(host,socket,job):
    if not re.fullmatch(r'[1-9][0-9]*',job):raise ValueError('Expected a numeric, non-array job ID')
    # Fixed shell template; only the validated numeric ID is interpolated.
    command=f'squeue -h -j {job} -o "%i|%T"; sacct -n -X -j {job} --parsable2 --format=JobIDRaw,State,ExitCode,ElapsedRaw'
    r=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','-o','StrictHostKeyChecking=yes','-o','ControlMaster=no','-S',socket,host,command],capture_output=True,text=True,timeout=45,check=True)
    queued=[];accounting=[]
    for line in r.stdout.splitlines():
        fields=line.split('|')
        if len(fields)==2 and fields[0]==job:queued.append(fields[1])
        elif len(fields)>=4:accounting.append(line)
    if queued:return dict(job=job,state=queued[0],terminal=False)
    try:row=parse_accounting('\n'.join(accounting),job)
    except ValueError:return dict(job=job,state='AWAITING_ACCOUNTING',terminal=False)
    row['terminal']=row['state'] in TERMINAL
    return row


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--job',required=True);p.add_argument('--host',default='tak86@perlmutter.nersc.gov');p.add_argument('--socket',default='/tmp/fluid-baseline-ssh');p.add_argument('--interval',type=int,default=300);p.add_argument('--max-hours',type=float,default=24);p.add_argument('--out',required=True)
    a=p.parse_args()
    if a.interval<60 or a.max_hours<=0:p.error('Interval must be >=60 seconds and duration positive')
    if not re.fullmatch(r'[1-9][0-9]*',a.job):p.error('Expected a numeric, non-array job ID')
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);deadline=time.monotonic()+a.max_hours*3600;previous=None
    while time.monotonic()<deadline:
        try:status=poll(a.host,a.socket,a.job)
        except (subprocess.SubprocessError,OSError) as e:
            out.write_text(json.dumps(dict(job=a.job,state='CONNECTION_FAILED',error=str(e)),indent=2));raise SystemExit('SSH failed; stopping watcher without authentication retries')
        status['checked_at_unix']=time.time();out.write_text(json.dumps(status,indent=2))
        if status['state']!=previous:print(json.dumps(status),flush=True);previous=status['state']
        if status['terminal']:return
        time.sleep(min(a.interval,max(0,deadline-time.monotonic())))
    raise SystemExit('Watch duration reached; no job was cancelled or submitted')


if __name__=='__main__':main()
