"""One bounded recovery of an existing M8 workflow after transport failure.
Never starts new experimental variants, changes parameters, or reruns a
scientifically failed but technically successful model.
"""
import json,os,re,subprocess,time

REPO='fims9000/railway-vision-robustness'
M8=48098665956
DEPENDENCIES={
    48111706124:('prerequisites','Wait for the already-running locked M8 experiment'),
    48114647634:('audit','Avoid concurrent Zenodo downloads during M8'),
}
def gh(path,method='GET'):
    assert os.environ.get('GITHUB_REPOSITORY')==REPO
    return subprocess.check_output(['gh','api','--method',method,'repos/'+REPO+'/'+path],text=True,timeout=120)
def get(run):return json.loads(gh('actions/runs/'+str(run)))
def jobs(run):return json.loads(gh('actions/runs/'+str(run)+'/jobs?per_page=100'))['jobs']
def complete(run,deadline):
    while time.monotonic()<deadline:
        v=get(run)
        print('M8_RECOVERY_STATUS',run,v['run_attempt'],v['status'],v['conclusion'],flush=True)
        if v['status']=='completed':return v
        time.sleep(60)
    raise TimeoutError('bounded prerequisite wait ended')

def retry_delay(js,logs):
    failed=[j for j in js if j['conclusion']=='failure']
    assert failed and all(j['conclusion'] in ('success','failure','skipped') for j in js)
    delays=[]
    for j in failed:
        log=logs[j['id']]
        if re.fullmatch(r'folds \([012], (42|43)\)',j['name']):
            assert 'run_support_shard.py' in log and 'M8_ACQUIRE' in log,('not verified acquisition failure',j['name'])
            m=re.findall(r'RuntimeError: HTTP (429|503); retry deferred; Retry-After=(\d+)\b',log)
            assert m,('not an explicitly retryable transport error',j['name'])
            delays.extend(int(delay) for _,delay in m)
        elif j['name']=='summary':
            assert 'not all prospectively specified folds/seeds complete' in log
        else:raise RuntimeError('unexpected failed job: '+j['name'])
    assert delays,'no transient acquisition failure'
    return max(60,max(delays)+60)

def recover_dependency(run):
    v=get(run)
    if v['status']!='completed' or v['conclusion']=='success':
        print('DEPENDENCY_UNCHANGED',run,v['status'],v['conclusion'],flush=True);return
    assert v['run_attempt']==1 and v['conclusion']=='failure'
    js=jobs(run);bad=[j for j in js if j['conclusion']=='failure']
    name,step=DEPENDENCIES[run]
    assert len(bad)==1 and bad[0]['name']==name
    assert [s['name'] for s in bad[0]['steps'] if s['conclusion']=='failure']==[step]
    # Only an unexecuted prerequisite failure may be automatically retried.
    gh('actions/runs/'+str(run)+'/rerun-failed-jobs','POST')
    print('DEPENDENCY_RETRY_REQUESTED',run,flush=True)

def main():
    deadline=time.monotonic()+150*60
    v=complete(M8,deadline)
    if v['conclusion']!='success':
        assert v['run_attempt']==1 and v['conclusion']=='failure'
        js=jobs(M8)
        logs={j['id']:gh('actions/jobs/'+str(j['id'])+'/logs') for j in js if j['conclusion']=='failure'}
        delay=retry_delay(js,logs)
        assert time.monotonic()+delay<deadline
        print('RESPECT_RETRY_AFTER_SECONDS',delay,flush=True);time.sleep(delay)
        # Re-check immediately before posting; avoid duplicate human retry.
        v=get(M8)
        if v['status']=='completed' and v['conclusion']=='failure' and v['run_attempt']==1:
            gh('actions/runs/'+str(M8)+'/rerun-failed-jobs','POST')
            print('M8_FAILED_JOBS_RETRY_REQUESTED',M8,flush=True)
        v=complete(M8,deadline)
    assert v['conclusion']=='success','M8 incomplete or retry failed; no further automatic retry'
    for run in DEPENDENCIES:recover_dependency(run)
    print('M8_RECOVERY_DONE',flush=True)
if __name__=='__main__':main()
