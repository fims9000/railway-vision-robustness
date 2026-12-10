"""Strict FP-first gate. No new challenge evaluation unless both seeds pass."""
import argparse,json
from pathlib import Path
import run_temporal_refinement_v2 as driver
import temporal_refinement_v2 as v2
import summarize_temporal_refinement as s
from support_shards import atomic,digest
from temporal_fuzzy_plan import TUNE

def choose(rows):
    result=s.choose(rows);raw=result['policies']['raw'];base=result['raw_fixed40']
    for seed in v2.SEEDS:
        q=result['seeds'][str(seed)]
        p=result['policies'].get(q['candidate'])
        q['gate']['per_group_fp']=bool(p and all(p['groups'][g]['fp']<=base['groups'][g]['fp'] for g in rows))
        q['eligible']=all(q['gate'].values());q['selected']=q['candidate'] if q['eligible'] else 'raw'
    return result

def main():
    p=argparse.ArgumentParser()
    for k in ('runs','receipt','output'):p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args();driver.bind();s.MODES=v2.MODES;s.METHODS=driver.METHODS;s.GRID=v2.GRID
    receipt=json.loads(a.receipt.read_text())
    assert receipt['status']=='COMPLETE' and receipt['frozen_verified'] and receipt['version']==2
    assert digest(receipt['val_manifest'])==receipt['val_manifest_sha']
    rows=s.read_rows(a.runs,receipt);assert set(rows)=={('freight',g) for g in TUNE}
    val_images={v['image_sha'] for rr in receipt['val_manifest'].values() for v in rr}
    for path in a.runs.glob('**/result.json'):
        d=json.loads(path.read_text())
        assert not any(v['image_sha'] in val_images for c in d['clips'] for v in c['identity'])
    freight=choose(s.subset(rows,'freight',TUNE));mot=choose(receipt['mot_tune'])
    gate=all(v['eligible'] for v in freight['seeds'].values())
    result=dict(status='COMPLETE_DEVELOPMENT_CALIBRATION',bundle_sha=receipt['bundle_sha'],
        fit_manifest_sha=receipt['fit_manifest_sha'],val_manifest_sha=receipt['val_manifest_sha'],
        tune_shas={g:rows['freight',g]['source_sha'] for g in TUNE},freight=freight,mot17=mot,
        both_seeds_rail_gate=gate,scope='Development only. No new independent evaluation; no test-derived thresholds.')
    atomic(a.output,result)
    print('V2_CALIBRATION',json.dumps(result),flush=True)
if __name__=='__main__':main()
