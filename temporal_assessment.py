"""Select and export untouched temporal assessment windows without refitting priors."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
import xarray as xr
from data import digest,load_manifest
from prepare_coarse import downsample,file_hash,shells
from run import write

WARNING=('Unused temporal assessment windows, not an independence-validated test set. Original train/val/test intervals are excluded with the original guard gap. Existing weights, normalization and priors stay frozen. No reserved test fields are read or refitted.')


def select(inventory,source,windows,count):
    if count<1:raise ValueError('Positive snapshot count required')
    reserved=[]
    for split in ['train','val','test']:
        requested=source.get('selection',{}).get('summaries',{}).get(split,{}).get('requested_window')
        times=[r['time'] for r in source['snapshots'] if r['split']==split]
        reserved.append(list(requested) if requested else [min(times),max(times)])
    gap=source['minimum_time_gap'];records={};shape=source['shape'];td,zd,yd,xd=source['dims']
    for row in sorted(inventory,key=lambda r:r['file']):
        p=Path(row['file'])
        if p.is_absolute() or '..' in p.parts:raise ValueError('Unsafe source filename')
        if [row['sizes'][yd],row['sizes'][xd]]!=shape or max(source['slice_indices'])>=row['sizes'][zd]:raise ValueError('Inventory geometry mismatch')
        times=np.asarray(row['time'],dtype='float64')
        if len(times)!=row['sizes'][td] or not np.isfinite(times).all() or np.any(np.diff(times)<=0):raise ValueError('Invalid time inventory')
        for index,t in enumerate(times):records.setdefault(float(t),dict(file=row['file'],time_index=index,time=float(t)))
    rows=[];bounds=[];labels=set()
    for label,lo,hi in windows:
        if not label.replace('-','').replace('_','').isalnum() or not np.isfinite([lo,hi]).all() or lo>=hi:raise ValueError('Invalid window label/bounds')
        if any(not (hi+gap<=a or lo>=b+gap) for a,b in reserved):raise ValueError('Assessment window touches an original interval or its guard gap')
        if any(not (hi+gap<=a or lo>=b+gap) for a,b in bounds):raise ValueError('Assessment windows overlap or violate guard gap')
        if label in labels:raise ValueError('Duplicate window label')
        labels.add(label);bounds.append([lo,hi]);edges=np.linspace(lo,hi,count+1);picked=[]
        for i in range(count):
            candidates=[t for t in records if edges[i]<=t and (t<=edges[i+1] if i==count-1 else t<edges[i+1])]
            if not candidates:raise ValueError('Empty assessment time bin')
            t=min(candidates,key=lambda t:(abs(t-(edges[i]+edges[i+1])/2),t));picked.append(records[t])
        rows.append(dict(label=label,requested_window=[lo,hi],snapshots=picked,planes=len(picked)*len(source['slice_indices'])))
    return dict(kind='unused_temporal_assessment',source_manifest_sha256=digest(source),source_shape=shape,source_spacing=source['spacing'],geometry_reference_file=next(r['file'] for r in source['snapshots'] if r['split']=='train'),channels=source['channels'],dims=source['dims'],slice_indices=source['slice_indices'],guard_gap=gap,excluded_intervals=reserved,windows=rows,selection='nearest center of fixed equal physical-time bins; exact-time duplicates keep lexicographically first filename',warning=WARNING)


def extract(root,plan,out,coarse_size):
    root=Path(root);out=Path(out)
    if out.exists() and any(out.iterdir()):raise ValueError('Use fresh assessment output directory')
    out.mkdir(parents=True,exist_ok=True);write(out/'assessment-plan.json',plan)
    td,zd,yd,xd=plan['dims']
    with xr.open_dataset(root/plan['geometry_reference_file'],decode_times=False) as ds:
        coordinates={d:np.asarray(ds[d].values,dtype='float64') for d in [zd,yd,xd]}
    h,w=plan['source_shape'];planes=plan['slice_indices'];channels=plan['channels'];report=dict(plan_sha256=digest(plan),windows=[],warning=WARNING)
    for window in plan['windows']:
        dest=out/window['label'];dest.mkdir();count=window['planes'];fine=np.lib.format.open_memmap(dest/'fine-physical.npy',mode='w+',dtype='float32',shape=(count,len(channels),h,w));coarse=np.lib.format.open_memmap(dest/'coarse-physical.npy',mode='w+',dtype='float32',shape=(count,len(channels),coarse_size,coarse_size));index=0;error=0.;snapshot_rows=[]
        for r in window['snapshots']:
            start=time.perf_counter()
            with xr.open_dataset(root/r['file'],decode_times=False,cache=False) as ds:
                if not np.isclose(float(ds[td].values[r['time_index']]),r['time'],rtol=0,atol=1e-9):raise ValueError('Actual coordinate differs from plan')
                for dim in [zd,yd,xd]:
                    values=np.asarray(ds[dim].values,dtype='float64')
                    if values.shape!=coordinates[dim].shape or not np.allclose(values,coordinates[dim],rtol=0,atol=1e-7) or not np.allclose(np.diff(values),plan['source_spacing'],rtol=1e-3,atol=1e-7):raise ValueError('Coordinates differ from original geometry')
                parts=[]
                for c in channels:
                    # Contiguous x,y,z storage: read one component/time sequentially,
                    # then retain all planned z planes. Peak component buffer <256MB.
                    volume=np.asarray(ds[c].isel({td:r['time_index']}).transpose(zd,yd,xd).values)
                    parts.append(np.take(volume,planes,axis=0).copy());del volume
                block=np.stack(parts,axis=1).astype('float32')
            if block.shape!=(len(planes),len(channels),h,w) or not np.isfinite(block).all():raise ValueError('Invalid extracted field')
            low=downsample(block,coarse_size)
            for raw,c in zip(block,low):
                fine[index]=raw;coarse[index]=c
                a=shells(np.asarray(raw,dtype='float64'));b=shells(c);limit=min(16,coarse_size//2-1)
                error=max(error,float(np.max(abs(a[1:limit+1]-b[1:limit+1])/np.maximum(a[1:limit+1],max(float(a.sum())*1e-12,1e-30)))));index+=1
            fine.flush();coarse.flush();snapshot_rows.append(dict(**r,first_plane=index-len(planes),seconds=time.perf_counter()-start));write(out/'partial.json',dict(window=window['label'],completed_snapshots=snapshot_rows));print(f'Prepared {window["label"]}: {len(snapshot_rows)}/{len(window["snapshots"])} snapshots',flush=True)
        if index!=count or error>1e-8:raise ValueError('Geometry/count preservation failed')
        report['windows'].append(dict(label=window['label'],planes=count,snapshots=snapshot_rows,max_relative_common_shell_error_before_storage=error,fine_array_sha256=file_hash(dest/'fine-physical.npy'),coarse_array_sha256=file_hash(dest/'coarse-physical.npy')))
    report['fine_shape']=[h,w];report['coarse_shape']=[coarse_size,coarse_size];report['source_hash']=file_hash(__file__);write(out/'preparation.json',report)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['plan','prepare']);p.add_argument('--inventory');p.add_argument('--source-manifest');p.add_argument('--plan');p.add_argument('--root');p.add_argument('--out',required=True);p.add_argument('--count',type=int,default=16);p.add_argument('--coarse-size',type=int,default=96)
    a=p.parse_args()
    if a.command=='plan':
        if not a.inventory or not a.source_manifest:p.error('Inventory and original manifest required')
        inventory=json.loads(Path(a.inventory).read_text());source=load_manifest(a.source_manifest);plan=select(inventory,source,[('future-170-190',170.,190.),('future-210-230',210.,230.)],a.count);plan['inventory_sha256']=file_hash(a.inventory);Path(a.out).parent.mkdir(parents=True,exist_ok=True);write(a.out,plan);print(json.dumps({k:plan[k] for k in ['source_manifest_sha256','excluded_intervals','windows']},indent=2))
    else:
        if not a.plan or not a.root:p.error('Frozen assessment plan and source root required')
        extract(a.root,json.loads(Path(a.plan).read_text()),a.out,a.coarse_size)


if __name__=='__main__':main()
