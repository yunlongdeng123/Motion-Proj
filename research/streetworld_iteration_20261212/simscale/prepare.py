"""Disjoint sessions, causal histories, native two-stage scene index."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import json
import pickle
import sys
import tarfile

import numpy as np
import yaml
from nuplan.common.actor_state.state_representation import StateSE2
from navsim.common.dataclasses import Scene, AgentInput, SensorConfig
from navsim.planning.simulation.planner.pdm_planner.utils.pdm_geometry_utils import convert_absolute_to_relative_se2_array

BASE=Path('upstream/navsim/planning/script/config/common/train_test_split')
FILTER=BASE/'scene_filter'
DATA=Path('data')
DEST=Path('prepared')
HARD='navhard_two_stage'
SYN=DATA/'navhard_two_stage/synthetic_scene_pickles'
LOG=DATA/'navsim_logs'
SENSORS=SensorConfig.build_no_sensors()
sha=lambda p:sha256(Path(p).read_bytes()).hexdigest()
id_sha=lambda s:sha256(str(s).encode()).hexdigest()
read=lambda p:json.loads(Path(p).read_text())

def emit(path,obj):
    p=Path(path)
    text=json.dumps(obj,sort_keys=True,allow_nan=False,indent=2)+'\n'
    if p.exists():
        assert p.read_text()==text, f'Would replace {p}'
    else:
        tmp=p.with_suffix(p.suffix+'.writing')
        tmp.write_text(text)
        tmp.replace(p)

def recording(name):
    # Original timestamp and vehicle. Remove file segment and generator suffix.
    return '_'.join(name.split('_')[:2])

def conf(name,base=FILTER):
    return yaml.load((base/(name+'.yaml')).read_text(),Loader=yaml.CSafeLoader)

def history(agent):
    assert len(agent.ego_statuses)==4
    return np.stack([np.r_[s.ego_pose,s.ego_velocity,s.ego_acceleration]
                     for s in agent.ego_statuses]).astype(np.float32)

def native_index():
    assert all((DATA/(name+'.json')).exists() for name in ('maps','scenes','test'))
    cfg=conf(HARD)
    m=conf(HARD,BASE)['reactive_all_mapping']
    wanted=set(cfg['tokens'])
    rows={}
    for name in cfg['log_names']:
        with (LOG/'test'/(name+'.pkl')).open('rb') as f:
            frames=pickle.load(f)
        for k in range(3,len(frames)-8):
            r=frames[k]
            if r['token'] in wanted:
                assert r['roadblock_ids'] and r['token'] not in rows
                rows[r['token']]=[name,k-3,r['map_location']]
    assert len(rows)==len(wanted)==450
    for i,path in enumerate(sorted(SYN.glob('*.pkl'))):
        with path.open('rb') as f:
            s=pickle.load(f)['scene_metadata']
        tok=s['initial_token']
        assert tok not in rows and s['num_history_frames']==4
        rows[tok]=[s['log_name'],path.name,s['map_name']]
        if i%1000==0:print('synthetic index',i,flush=True)
    assert set(rows)==wanted|set(cfg['reactive_synthetic_initial_tokens'])
    used=[]
    groups=[]
    for i,(a,b,pairs) in enumerate(m):
        tokens=[a,b]+[t for row in pairs for t in row]
        assert all(rows[t][0]==rows[a][0] for t in tokens), i
        used.extend(tokens)
        groups.append(dict(group=i,main=a,prev=b,second=pairs,log=rows[a][0],city=rows[a][2]))
    assert set(used)==set(rows) and len(used)==len(rows)==5912 and len(groups)==225
    # One hash-selected complete group per recording, before model scoring.
    first={}
    for g in sorted(groups,key=lambda g:id_sha('intake-v1-'+g['main'])):
        first.setdefault(recording(g['log']),g['group'])
    fixed=list(first.values())
    index=dict(rows=rows,groups=groups,screen=fixed)
    emit(DEST/'navhard.json',index)
    report=dict(groups=len(groups),stage1=len(wanted),stage2=len(rows)-len(wanted),
                by_city=Counter(g['city'] for g in groups),screen=fixed,
                screen_tokens=sum(2+2*len(groups[i]['second']) for i in fixed),
                mapping_sha256=sha(BASE/(HARD+'.yaml')),index_sha256=sha(DEST/'navhard.json'))
    emit(DEST/'native_receipt.json',report)
    print(report,flush=True)

def split():
    hardlogs=set(conf(HARD)['log_names'])
    trlogs=set(conf('navtrain')['log_names'])
    allmini={x.stem for x in (LOG/'mini').glob('*.pkl')}
    te=set(recording(x.stem) for x in (LOG/'test').glob('*.pkl'))
    mini=allmini&trlogs
    real=set(map(recording,mini))
    order=sorted(real,key=lambda x:id_sha('session_split_v1-'+x))
    dev=set(order[:8])
    # Reserve a second independent diagnosis set for real deployment error.
    audit=set(order[8:16])
    train=set(map(recording,trlogs))-dev-audit
    assert not ((dev|audit|train)&te or (dev&audit) or (train&(dev|audit)))
    report=dict(mini_logs=len(allmini),mini_direct_navhard_overlap=len(allmini&hardlogs),
                train_eligible_logs=sorted(mini),excluded_mini_logs=sorted(allmini-mini),
                eligible_train_recordings=sorted(train),mini_train_recordings=sorted(real&train),
                dev_recordings=sorted(dev),audit_recordings=sorted(audit),test_recordings=sorted(te),
                test_recording_overlap=0,navtrain_sha256=sha(FILTER/'navtrain.yaml'))
    emit(DEST/'split.json',report)
    return mini,train,dev,audit

def logs(name,mini):
    if name=='mini':
        for log in sorted(mini):
            with (LOG/'mini'/(log+'.pkl')).open('rb') as stream:
                yield log,pickle.load(stream)
    else:
        with tarfile.open(DATA/(name+'.tgz'),'r|gz') as t:
            for f in t:
                if f.isfile() and f.name.endswith('.pkl'):
                    with t.extractfile(f) as stream:
                        yield Path(f.name).stem,pickle.load(stream)

def features(name):
    assert (DATA/(name+'.json')).exists() and (DATA/'test.json').exists()
    mini,train,dev,audit=split()
    if name!='mini':
        conf_name=f'synthetic_reaction_{name}_v1.0-4'
        cfg=conf(conf_name)
        allowed=set(cfg['log_names'])
        whitelist=set(cfg['tokens'])
    xx=[]; yy=[]; tokens=[]; sessions=[]; tags=[]; anchors=[]; data_hash=[]
    seen=set(); scanned=set(); rejects=Counter()
    checked=0
    for log,frames in logs(name,mini):
        if name!='mini' and log not in allowed:
            rejects['not_whitelisted']+=1
            continue
        assert log not in scanned
        scanned.add(log)
        session=recording(log)
        tag='train' if session in train else 'dev' if session in dev else 'audit' if session in audit else None
        assert tag is not None, session
        # Synthetic shards have 12-frame clips. Real clips never share a raw frame.
        for first in range(0,len(frames)-11,12):
            f=frames[first:first+12]
            anchor=f[3]['token']
            if name!='mini' and anchor not in whitelist:
                rejects['token']+=1
                continue
            if not f[3]['roadblock_ids']:
                rejects['no_route']+=1
                continue
            if np.any(np.abs(np.diff([z['timestamp'] for z in f])-500000)>100000):
                rejects['clock_gap']+=1
                continue
            # Never expose label frames to the input builder, even for training.
            past=AgentInput.from_scene_dict_list(f[:4],Path('.'),4,SENSORS)
            x=history(past)
            pos=np.array([Scene._build_ego_status(z).ego_pose for z in f[3:]])
            y=convert_absolute_to_relative_se2_array(StateSE2(*pos[0]),pos[1:]).astype(np.float32)
            assert x.shape==(4,7) and y.shape==(8,3)
            if not np.isfinite(x).all() or not np.isfinite(y).all():
                rejects['nonfinite']+=1
                continue
            if checked<8:
                scene=Scene.from_scene_dict_list(f,Path('.'),4,8,SENSORS)
                assert np.allclose(scene.get_future_trajectory().poses,y,atol=5e-6)
                assert np.allclose(history(scene.get_agent_input()),x,atol=5e-6)
                checked+=1
            key=sha256(np.round(np.r_[x.flatten(),y.flatten()].astype(np.float64)*1e5).astype('<i8').tobytes()).hexdigest()
            if key in seen:
                rejects['identical_history_and_label']+=1
                continue
            seen.add(key)
            xx.append(x); yy.append(y); tokens.append(anchor); sessions.append(session)
            tags.append(tag); data_hash.append(key)
            anchors.append(anchor.split('-')[0])
        if len(scanned)%5000==0:print(name,len(scanned),len(xx),flush=True)
    assert len(set(tokens))==len(tokens)==len(seen)>0
    path=DEST/(name+'.npz')
    args=dict(x=np.array(xx),y=np.array(yy),token=tokens,session=sessions,split=tags,anchor=anchors,digest=data_hash)
    with path.open('xb') as out:
        np.savez(out,**args)
    rep=dict(dataset=name,sha256=sha(path),sessions=len(set(sessions)),clips=len(xx),
             samples=Counter(tags),logs=len(scanned),skipped=rejects,
             alignment_checks=checked,unique_tokens=len(set(tokens)),unique_history_label_hashes=len(seen),
             features='Four history poses, ego velocity and acceleration. No command, traffic, route or future.',
             target='Eight relative ego poses sampled every 0.5s after anchor.',
             stride=12,split_sha256=sha(DEST/'split.json'),data=read(DATA/(name+'.json')))
    emit(DEST/(name+'_receipt.json'),rep)
    print(name,rep['samples'],rejects,flush=True)

if __name__=='__main__':
    DEST.mkdir(exist_ok=True)
    for name in sys.argv[1:]:
        if name=='index':
            native_index()
        else:
            features(name)
