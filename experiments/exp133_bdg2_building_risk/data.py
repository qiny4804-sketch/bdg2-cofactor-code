"""Hash-fixed BDG2 windows plus train-only static metadata encoding."""
import csv
import hashlib
from pathlib import Path
import numpy as np
from runtime import HERE, read, write, sha, now

FIELDS = ('X','y','calendar','scale','baseline','building_id','site_id','origin_index','origin_s')


def verify_sources(out):
    inputs = read(HERE/'input_manifest.json')
    assert sha(Path(inputs['cache_parent'])/'output_manifest.json') == inputs['parent_manifest_sha256']
    checks = []
    for name in ('official_electricity','metadata','site_split'):
        spec = inputs[name]; p = Path(spec['path'])
        assert sha(p) == spec['sha256']
        if 'bytes' in spec: assert p.stat().st_size == spec['bytes']
        checks.append(dict(name=name,path=str(p),sha256=spec['sha256'],bytes=p.stat().st_size))
    write(Path(out)/'official_source_checks.json',dict(passed=True,objects=checks,raw_target_csv_parsed=False))


def read_metadata():
    path = read(HERE/'input_manifest.json')['metadata']['path']
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return {row['building_id']:row for row in csv.DictReader(stream)}


def area(row):
    try:
        value = float(row['sqm'])
        return float(np.log1p(value)) if np.isfinite(value) and value > 0 else None
    except (ValueError,TypeError):
        return None


def usage(row):
    return str(row.get('primaryspaceusage','')).strip().casefold()


def fit_encoder(part, metadata):
    ids = sorted(set(part['building_id'].tolist()))
    values = [area(metadata[b]) for b in ids]
    valid = np.asarray([v for v in values if v is not None],dtype=np.float64)
    assert len(valid)>0
    center = float(np.median(valid)); span = float(max(np.quantile(valid,.75)-np.quantile(valid,.25),1.))
    categories = sorted({usage(metadata[b]) for b in ids} - {''})
    return dict(training_buildings=ids,area_transform='log1p(sqm), missing filled by train-building median; median/IQR scaling with IQR floor1',
                log_area_center=center,log_area_span=span,categories=categories,
                feature_names=['log_area_scaled','area_missing']+['usage:'+c for c in categories],
                unknown_usage='all-zero categorical vector; no fitted test category',
                permitted_fields=['sqm','primaryspaceusage'],target_statistics_used=False)


def encode(ids, metadata, encoder):
    unique, inv = np.unique(ids,return_inverse=True)
    categories = {c:i for i,c in enumerate(encoder['categories'])}
    values = np.zeros((len(unique),len(encoder['feature_names'])),dtype=np.float32)
    missing_area, unknown_usage = [], []
    for i,b in enumerate(unique):
        row=metadata[str(b)]; value=area(row)
        if value is None:
            values[i,1]=1; missing_area.append(str(b))
        else:
            values[i,0]=(value-encoder['log_area_center'])/encoder['log_area_span']
        category=usage(row)
        if category in categories: values[i,2+categories[category]]=1
        else: unknown_usage.append(str(b))
    assert np.isfinite(values).all()
    return values[inv],dict(buildings=len(unique),missing_area_buildings=missing_area,unknown_usage_buildings=unknown_usage)


def annual_clock(origin_s):
    future=(np.asarray(origin_s,dtype=np.int64)[:,None]+3600*np.arange(1,25)[None,:]).astype('datetime64[s]')
    start=future.astype('datetime64[Y]').astype('datetime64[s]')
    end=(future.astype('datetime64[Y]')+1).astype('datetime64[s]')
    phase=2*np.pi*(future-start).astype(np.int64)/(end-start).astype(np.int64)
    return np.stack((np.sin(phase),np.cos(phase)),axis=-1).astype(np.float32)


def load_role(role,out,encoder=None,metadata=None):
    if role not in ('fit','monitor','external_development'): raise ValueError(role)
    out=Path(out)
    if role=='external_development' and not (out/'selection_commit.json').exists():
        raise RuntimeError('External evaluation access requires committed selection')
    inputs=read(HERE/'input_manifest.json'); spec=inputs['caches'][role]
    assert sha(spec['path'])==spec['sha256']
    with np.load(spec['path'],allow_pickle=False) as archive:
        part={k:archive[k] for k in FIELDS}
    assert len(part['X'])==dict(fit=279668,monitor=269859,external_development=137695)[role]
    assert not set(part['site_id']) & {'Lamb','Bobcat','Peacock'}
    year=2016 if role=='fit' else 2017
    origins=part['origin_s'].astype('datetime64[s]')
    assert np.all((origins-np.timedelta64(167,'h')).astype('datetime64[Y]')==np.datetime64(str(year),'Y'))
    assert np.all((origins+np.timedelta64(24,'h')).astype('datetime64[Y]')==np.datetime64(str(year),'Y'))
    if metadata is None: metadata=read_metadata()
    if encoder is None:
        assert role=='fit'; encoder=fit_encoder(part,metadata); write(out/'metadata_encoder.json',encoder)
    context,support=encode(part['building_id'],metadata,encoder)
    assert part['calendar'].shape[1:]==(24,5)
    original_calendar=part['calendar']
    part['calendar']=np.concatenate((original_calendar,annual_clock(part['origin_s']),
                                    np.broadcast_to(context[:,None],(len(context),24,context.shape[1]))),axis=-1)
    part['context']=context
    assert np.isfinite(part['calendar']).all()
    write(out/f'access_{role}.json',dict(role=role,loaded_at=now(),cache_sha256=spec['sha256'],origins=len(context),
          feature_sha256=hashlib.sha256(part['calendar'].tobytes()).hexdigest(),static_support=support,
          model_input_fields=['168 observed loads','published future clock5','known annual phase2','sqm','primaryspaceusage'],
          static_metadata_assumed_available_as_released=True,building_or_site_identity_embedding=False,final_test_loaded=False))
    return part,encoder


def take(part,indices):
    return {k:v[indices] for k,v in part.items()}
