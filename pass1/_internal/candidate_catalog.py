"""Lossless candidate storage and measurement navigation, without a winner/score."""
import argparse
import hashlib
import json
import zlib
from pathlib import Path
import sqlite3
import math

def sha256(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            value.update(chunk)
    return value.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')


def measurements(row):
    import numpy as np
    samples = row.get('samples', [])
    if row.get('status') != 'predicted' or not samples:
        return {}
    metrics = {}
    def put(key, value, unit, count):
        if np.isfinite(value):
            metrics[key] = dict(value=float(value), unit=unit, observed_samples=int(count))
    objects = set.intersection(*(set(s['observation'].get('objects', {})) for s in samples))
    hands = set.intersection(*(set(s['observation'].get('hands', {})) for s in samples))
    for name in sorted(objects):
        poses = np.asarray([s['observation']['objects'][name] for s in samples])
        delta = poses[:, :3, 3]-poses[0, :3, 3]
        put(f'object:{name}:end_height_delta', delta[-1,2], 'm', len(samples))
        put(f'object:{name}:sampled_max_height_delta', delta[:,2].max(), 'm', len(samples))
        put(f'object:{name}:end_translation', np.linalg.norm(delta[-1]), 'm', len(samples))
        for side in sorted(hands):
            roots = np.asarray([s['observation']['hands'][side]['root_pose'] for s in samples])
            relative = np.linalg.solve(roots, poses)
            drift = np.linalg.norm(relative[:,:3,3]-relative[0,:3,3], axis=1)
            put(f'object:{name}:hand:{side}:sampled_max_relative_translation', drift.max(), 'm', len(samples))
            if all('contacts' in s['observation'] for s in samples):
                forces = [sum(max(0., c['normal_force_n']) for c in s['observation']['contacts']
                              if sorted(c['owners']) == sorted([side,'object:'+name])
                              and c.get('active_constraint', True)) for s in samples]
                put(f'object:{name}:hand:{side}:sampled_loaded_fraction', np.mean(np.asarray(forces)>0.), 'fraction', len(samples))
                put(f'object:{name}:hand:{side}:sampled_peak_normal_force', max(forces), 'N', len(samples))
                put(f'object:{name}:hand:{side}:end_normal_force', forces[-1], 'N', 1)
    for side in hands:
        for digit_index,digit in enumerate(('thumb','index','middle','ring','pinky','palm')):
            for entity in sorted(objects):
                values=[]
                for sample in samples:
                    item=sample['observation'].get('digit_contact_forces')
                    if item and entity in item['entities']:
                        side_index=item['hand_order'].index(side) if 'hand_order' in item else ('left','right').index(side)
                        values.append(item['values'][side_index][digit_index][item['entities'].index(entity)])
                if values:
                    prefix=f'contact:{side}:{digit}:{entity}'
                    put(prefix+':sampled_loaded_fraction',sum(v>0 for v in values)/len(values),'fraction',len(values))
                    put(prefix+':end_normal_force',values[-1],'N',1)
                    put(prefix+':sampled_peak_force',max(values),'N',len(values))
    for side in sorted(hands):
        observations = [s['observation']['hands'][side] for s in samples]
        if all('q_command' in h and 'q_actual' in h for h in observations):
            error = np.asarray([h['q_actual'] for h in observations])-np.asarray([h['q_command'] for h in observations])
            put(f'hand:{side}:sampled_max_joint_tracking_error', np.abs(error).max(), 'rad', len(samples))
    contacts = [c for s in samples for c in s['observation'].get('contacts', [])]
    if contacts:
        put('contacts:sampled_max_penetration', max(0.,max(-c['signed_distance_m'] for c in contacts)), 'm',len(samples))
    # No contact pairs does not prove that every geometry pair is separated.
    put('coverage:sample_count',len(samples),'count',len(samples))
    put('clock:reference_end',samples[-1]['reference_time_s'],'s',1)
    for key,value in row.get('control_preferences',{}).items():
        put('control:'+key,value,'m' if key.endswith('_m') else 'rad',len(samples))
    tracking=row.get('object_progress',{})
    if tracking.get('schema')=='reference_tracking.observation.v1' and tracking.get('status')=='available':
        for key,value in tracking['metrics'].items():
            if value is not None:put('tracking:'+key,value,'s' if key.endswith('_s') else 'ratio' if 'ratio' in key else 'step',tracking['observed_steps'])
        for name,values in tracking.get('entities',{}).items():
            for key,value in values.items():
                if key!='status':put('object:'+name+':tracking:'+key,value,'m' if key.endswith('_m') else 'rad',tracking['observed_steps'])
        for name,values in tracking.get('contact_relations',{}).items():
            for key,value in values.items():put('contact_mode:'+name+':'+key,value,'N' if key.endswith('_n') else 'fraction',tracking['observed_steps'])
    for name, progress in row.get('object_progress', {}).get('entities', {}).items():
        if progress.get('status') not in ('moving_reference', 'stationary_reference'):
            continue
        for key, unit in {
            'aligned_fraction':'fraction', 'peak_fraction':'fraction', 'retreat_fraction':'fraction',
            'mean_position_error_m':'m', 'end_position_error_m':'m', 'max_position_error_m':'m',
            'initial_position_error_m':'m', 'mean_rotation_error_rad':'rad',
            'end_rotation_error_rad':'rad', 'max_rotation_error_rad':'rad', 'mean_normalized_error':'normalized',
        }.items():
            if key in progress:
                put(f'object:{name}:reference:{key}', progress[key], unit, progress['observed_steps'])
    return metrics


class CatalogWriter:
    def __init__(self, directory, *, compressed=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.compressed=compressed
        self.raw_path = self.directory/('CANDIDATES.jsonl.zlib' if compressed else 'CANDIDATES.jsonl')
        self.db_path = self.directory/'CANDIDATES.sqlite'
        if self.db_path.exists():
            raise FileExistsError(self.db_path)
        self.raw = self.raw_path.open('xb')
        self.db = sqlite3.connect(self.db_path)
        self.db.executescript('''
          CREATE TABLE candidates (name TEXT PRIMARY KEY, ordinal INTEGER UNIQUE, status TEXT,
            reason TEXT, offset INTEGER, length INTEGER, sha256 TEXT, clock TEXT);
          CREATE TABLE metrics (candidate TEXT, metric TEXT, value REAL, unit TEXT, observed INTEGER,
            PRIMARY KEY(candidate,metric));
          CREATE INDEX metric_values ON metrics(metric,value,candidate);
        ''')
        self.count = 0

    def add(self, name, row, measured=None):
        if self.db.execute('SELECT 1 FROM candidates WHERE name=?',(name,)).fetchone():
            raise ValueError('Duplicate candidate: '+name)
        summary = measurements(row) if measured is None else measured
        samples = row.get('samples', [])
        clock = dict(native_steps=[s['native_step'] for s in samples],
                     reference_times_s=[s['reference_time_s'] for s in samples],
                     physical_times_s=[s['observation']['time_s'] for s in samples])
        record = dict(candidate=name, **row, measurements=summary, measurement_clock=clock,
                      scope='Contact/hand metrics are sampled; object reference metrics use their declared dense trace. Neither certifies task success.')
        payload = (json.dumps(record,allow_nan=False,separators=(',',':'))+'\n').encode()
        if self.compressed:
            payload=zlib.compress(payload,level=1)
        offset = self.raw.tell()
        self.raw.write(payload)
        digest = hashlib.sha256(payload).hexdigest()
        self.db.execute('INSERT INTO candidates VALUES (?,?,?,?,?,?,?,?)',
                        (name,self.count,row['status'],row.get('reason'),offset,len(payload),digest,json.dumps(clock)))
        self.db.executemany('INSERT INTO metrics VALUES (?,?,?,?,?)',
                           [(name,k,v['value'],v['unit'],v['observed_samples']) for k,v in summary.items()])
        self.count += 1
        return dict(status=row['status'], **({'reason':row['reason']} if 'reason' in row else {}),
                    sample_count=len(samples), record=dict(path=self.raw_path.name,offset=offset,length=len(payload),sha256=digest))

    def flush(self):
        self.raw.flush()
        self.db.commit()

    def close(self, identity):
        self.flush()
        self.raw.close()
        self.db.close()
        schema='bimanual.candidate_catalog.v2' if self.compressed else 'bimanual.candidate_catalog.v1'
        receipt = dict(schema=schema,count=self.count,identity=identity,
                       files={p.name:sha256(p) for p in (self.raw_path,self.db_path)},
                       selection=None,training_accepted=False,
                       scope='All candidates retained. Object reference metrics use dense native steps when enabled; other metrics use recorded samples. No automatic task labels.')
        write_json(self.directory/'CATALOG.json',receipt)
        return receipt


class Catalog:
    def __init__(self, directory):
        self.root = Path(directory)
        self.receipt = json.loads((self.root/'CATALOG.json').read_text())
        raw_names={'bimanual.candidate_catalog.v1':'CANDIDATES.jsonl',
                   'bimanual.candidate_catalog.v2':'CANDIDATES.jsonl.zlib'}
        self.raw_name=raw_names.get(self.receipt.get('schema'))
        if self.raw_name is None or set(self.receipt.get('files',{}))!={'CANDIDATES.sqlite',self.raw_name}:
            raise ValueError('Incomplete candidate catalog receipt')
        result = {}
        result_path = self.root/'RESULT.json'
        if result_path.exists():
            result = json.loads(result_path.read_text())
            if result.get('catalog') != dict(path='CATALOG.json', **self.receipt):
                raise ValueError('Catalog is not bound to this forecast result')
            for key in ('request_sha256','start_sha256','start_clock_sha256','native_start_step','sample_steps','step_dt_s','object_progress'):
                if result.get(key) != self.receipt['identity'].get(key):
                    raise ValueError('Catalog forecast identity mismatch: '+key)
            if result.get('identity') != self.receipt['identity'].get('scene') or result.get('inputs') != self.receipt['identity'].get('inputs'):
                raise ValueError('Catalog scene/input identity mismatch')
        self.result = result
        self.baseline = result.get('compare_to','baseline') if result else 'baseline'
        self.progress_spec = None
        self.progress_spec_sha256 = None
        self._verified_traces = {}
        observer = self.receipt['identity'].get('object_progress')
        if observer is not None:
            if observer.get('path') != 'OBJECT_PROGRESS.json' or sha256(self.root/observer['path']) != observer['sha256']:
                raise ValueError('Changed object progress specification')
            self.progress_spec = json.loads((self.root/observer['path']).read_text())
            self.progress_spec_sha256 = hashlib.sha256(json.dumps(self.progress_spec, sort_keys=True, allow_nan=False).encode()).hexdigest()
        for name, expected in self.receipt['files'].items():
            if sha256(self.root/name) != expected:
                raise ValueError('Changed candidate catalog artifact: '+name)
        self.db = sqlite3.connect((self.root/'CANDIDATES.sqlite').resolve().as_uri()+'?mode=ro',uri=True)
        try:
            if self.db.execute('SELECT count(*) FROM candidates').fetchone()[0] != self.receipt['count']:
                raise ValueError('Candidate count mismatch')
            self.raw = (self.root/self.raw_name).open('rb')
        except Exception:
            self.db.close()
            raise

    def close(self):
        self.raw.close()
        self.db.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def detail(self, name):
        row = self.db.execute('SELECT offset,length,sha256 FROM candidates WHERE name=?',(name,)).fetchone()
        if row is None:
            raise ValueError('Unknown candidate: '+name)
        self.raw.seek(row[0])
        payload = self.raw.read(row[1])
        if hashlib.sha256(payload).hexdigest()!=row[2]:
            raise ValueError('Candidate record hash mismatch')
        if self.raw_name.endswith('.zlib'):
            payload=zlib.decompress(payload)
        result=json.loads(payload)
        if result['candidate']!=name:
            raise ValueError('Candidate name/record mismatch')
        trace = result.get('object_progress', {}).get('trace')
        if trace:
            filename = trace['path']
            if (self.progress_spec is None or Path(filename).name != filename
                    or self.progress_spec_sha256 != trace['spec_sha256']):
                raise ValueError('Changed object progress trace or reference binding')
            path = self.root / filename
            def fingerprint():
                stat = path.stat()
                return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns
            identity = fingerprint()
            cached = self._verified_traces.get(filename)
            if cached != (identity, trace['sha256']):
                if sha256(path) != trace['sha256'] or fingerprint() != identity:
                    raise ValueError('Changed object progress trace or reference binding')
                self._verified_traces[filename] = (identity, trace['sha256'])
        return result

    def metrics(self):
        return [dict(metric=k,unit=u,available_candidates=n,minimum=lo,maximum=hi)
                for k,u,n,lo,hi in self.db.execute('SELECT metric,unit,count(*),min(value),max(value) FROM metrics GROUP BY metric,unit ORDER BY metric')]

    def find(self, conditions=(), sort=None, descending=False, limit=50, offset=0, status=None):
        if not 1 <= limit <= 10000 or offset < 0:
            raise ValueError('limit must be 1..10000 and offset nonnegative')
        clauses, args = [], []
        if status:
            clauses.append('c.status=?');args.append(status)
        for metric,op,value in conditions:
            sqlop={'ge':'>=','gt':'>','le':'<=','lt':'<','eq':'='}.get(op)
            if sqlop is None or not math.isfinite(float(value)):
                raise ValueError('Expected metric, ge/gt/le/lt/eq, finite value')
            clauses.append(f'EXISTS (SELECT 1 FROM metrics m WHERE m.candidate=c.name AND m.metric=? AND m.value {sqlop} ?)')
            args.extend([metric,float(value)])
        where=' WHERE '+' AND '.join(clauses) if clauses else ''
        total=self.db.execute('SELECT count(*) FROM candidates c'+where,args).fetchone()[0]
        order='c.ordinal'
        select='NULL'
        if sort:
            select='(SELECT value FROM metrics m WHERE m.candidate=c.name AND m.metric=?)'
            order='value IS NULL, value '+('DESC' if descending else 'ASC')+', c.ordinal'
        rows=self.db.execute('SELECT c.name,c.status,c.reason,'+select+' AS value FROM candidates c'+where+' ORDER BY '+order+' LIMIT ? OFFSET ?',
                             ([sort] if sort else [])+args+[limit,offset]).fetchall()
        return dict(total_matches=total,returned=len(rows),offset=offset,
                    candidates=[dict(candidate=n,status=s,reason=r,metric=sort,value=v) for n,s,r,v in rows],
                    selection=None,comparison_scope='Native/reference clocks may differ; inspect measurement_clock before comparing phases')

    def representatives(self, metrics):
        result=[]
        for metric in metrics:
            count=self.db.execute('SELECT count(*) FROM metrics WHERE metric=?',(metric,)).fetchone()[0]
            for fraction in (0.,.25,.5,.75,1.):
                if not count:break
                row=self.db.execute('SELECT candidate,value FROM metrics WHERE metric=? ORDER BY value,candidate LIMIT 1 OFFSET ?',
                                    (metric,round((count-1)*fraction))).fetchone()
                result.append(dict(candidate=row[0],metric=metric,value=row[1],reason=f'observed quantile {fraction:g}',available=count))
        failures=self.db.execute("SELECT name,status,reason FROM candidates WHERE status!='predicted' ORDER BY ordinal LIMIT 5").fetchall()
        return dict(representatives=result,failure_examples=[dict(candidate=n,status=s,reason=r) for n,s,r in failures],
                    total_candidates=self.receipt['count'],selection=None,
                    note='Navigation examples, not winners. Every other candidate remains available through find/detail.')


def add_arguments(p):
    p.add_argument('--forecast',required=True,type=Path)
    mode=p.add_mutually_exclusive_group()
    mode.add_argument('--branch')
    mode.add_argument('--metrics',action='store_true')
    mode.add_argument('--represent',nargs='+',metavar='METRIC')
    p.add_argument('--where',action='append',nargs=3,default=[],metavar=('METRIC','OP','VALUE'))
    p.add_argument('--sort');p.add_argument('--descending',action='store_true')
    p.add_argument('--status');p.add_argument('--limit',type=int,default=50);p.add_argument('--offset',type=int,default=0)
    return p


def run(a):
    if (a.branch or a.metrics or a.represent) and (a.where or a.sort or a.status or a.offset or a.descending):
        raise ValueError('Use filters/sort with candidate listing; detail, metrics and representatives are separate modes')
    with Catalog(a.forecast) as c:
        result=c.detail(a.branch) if a.branch else c.metrics() if a.metrics else c.representatives(a.represent) if a.represent else c.find(a.where,a.sort,a.descending,a.limit,a.offset,a.status)
        print(json.dumps(result,indent=2,allow_nan=False))


def main(argv=None):
    run(add_arguments(argparse.ArgumentParser(description=__doc__)).parse_args(argv))


if __name__=='__main__':main()
