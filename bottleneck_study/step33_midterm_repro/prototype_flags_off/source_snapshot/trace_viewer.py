"""Read-only local trace browser. Standard library only; never imports torch/vLLM."""
import argparse
from collections import Counter
from contextlib import closing, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import sqlite3
import tempfile
from urllib.parse import parse_qs, urlparse

VERSION = 2
COLUMNS = ('request_id', 'sequence', 'event_id', 'event_type', 'producer_id', 'verification_pass_id',
           'origin_pass_id', 'consumer_pass_id', 'layer_id', 'expert_id', 'cache_slot_id',
           'proposal_id', 'transfer_id', 'operation_id', 'parent_operation_id', 'measurement_kind',
           'host_monotonic_ns', 'time_domain', 'wall_time_utc', 'relative_ms')
FILTERS = {'request':'request_id', 'pass':'verification_pass_id', 'origin':'origin_pass_id', 'consumer':'consumer_pass_id',
           'layer':'layer_id', 'expert':'expert_id', 'slot':'cache_slot_id', 'proposal':'proposal_id',
           'transfer':'transfer_id', 'operation':'operation_id', 'parent':'parent_operation_id',
           'type':'event_type', 'measurement':'measurement_kind', 'producer':'producer_id'}


def signature(path):
    stat = path.stat()
    return [str(path.resolve()), stat.st_size, stat.st_mtime_ns]


def summary(e):
    p = e['payload']
    parts = [str(p[k]) for k in ('transition', 'phase', 'reason', 'label', 'duration_ms',
        'host_duration_ns', 'token_ids', 'token_ids_decoded', 'sampled_tokens', 'sampled_tokens_decoded',
        'accepted_length', 'first_rejected_position', 'state', 'text') if k in p]
    if 'identity' in p:
        parts.append(str(p['identity']))
    if 'rows' in p:
        parts.append(str(p['rows']))
    if 'rankings' in p:
        parts.append(f"{len(p['rankings'])}-layer Ridge rankings: expand for all scores")
    return ' · '.join(parts)[:700]


def build_index(trace, index):
    """Build separately and publish only a complete index; source is never opened writable."""
    trace, index = Path(trace).resolve(), Path(index).resolve()
    if trace == index:
        raise ValueError('Index must differ from source trace')
    source_signature = signature(trace)
    if index.exists():
        with closing(sqlite3.connect(f'{index.as_uri()}?mode=ro', uri=True)) as db:
            meta = json.loads(db.execute('select value from metadata').fetchone()[0])
            if meta['signature'] != source_signature or meta['version'] != VERSION:
                raise ValueError('Index is stale; choose a new --index path')
        return meta
    index.parent.mkdir(parents=True, exist_ok=True)
    fd, staging = tempfile.mkstemp(prefix=index.name+'.', suffix='.partial', dir=index.parent)
    os.close(fd)
    db = sqlite3.connect(staging)
    try:
        db.execute('pragma journal_mode=OFF')
        db.execute('pragma synchronous=OFF')  # disposable staging, never published on failure
        numeric = {'sequence','layer_id','expert_id','cache_slot_id','host_monotonic_ns','relative_ms'}
        db.execute('create table events ('+','.join(c+(' REAL' if c=='relative_ms' else ' INTEGER' if c in numeric else ' TEXT') for c in COLUMNS)+', offset INTEGER, length INTEGER, summary TEXT)')
        db.execute('create table tags (sequence INTEGER, kind TEXT, value TEXT, primary key(kind,value,sequence)) without rowid')
        db.execute('create table metadata(value TEXT)')
        counts = Counter(); facets = {k:Counter() for k in FILTERS}; producers = {}; domains = set()
        boundaries = {}; previous = {}; total = 0; first_ns = None; last_ns = None
        with trace.open('rb') as stream:
            while True:
                offset = stream.tell(); line = stream.readline()
                if not line: break
                if not line.strip(): continue
                e = json.loads(line); seq = e['sequence']
                if seq != total+1: raise ValueError('Expected contiguous merged sequence')
                producer = e['producer_id']; prior = previous.get(producer)
                if prior and e['producer_sequence'] <= prior: raise ValueError('Producer order regressed')
                previous[producer] = e['producer_sequence']
                values = [e.get(c) for c in COLUMNS]+[offset,len(line),summary(e)]
                db.execute('insert into events values ('+','.join('?' for _ in values)+')',values)
                tags = set()
                # Nested routing membership is searchable without expanding full snapshots.
                for row in e['payload'].get('rows', []):
                    if row.get('position') is not None: tags.add(('position',str(row['position'])))
                    for expert in row.get('experts',[]): tags.add(('expert',str(expert)))
                if e.get('verification_position') is not None:
                    tags.add(('position',str(e['verification_position'])))
                for position in e['payload'].get('positions', []): tags.add(('position',str(position)))
                db.executemany('insert or ignore into tags values (?,?,?)',[(seq,k,v) for k,v in tags])
                counts[e['event_type']] += 1
                for key,col in FILTERS.items():
                    if e.get(col) is not None: facets[key][str(e[col])] += 1
                producers.setdefault(producer, set()).add(e['pid'])
                domains.add(e.get('time_domain') or 'unaligned:missing'); boundaries.setdefault(e['event_type'],seq)
                ns=e.get('host_monotonic_ns')
                if ns is not None:
                    first_ns=ns if first_ns is None else min(first_ns,ns);last_ns=ns if last_ns is None else max(last_ns,ns)
                total += 1
                if total % 10000 == 0: db.commit()
        for col in set(FILTERS.values()) | {'event_id','sequence','host_monotonic_ns'}:
            db.execute(f'create index idx_{col} on events ({col},sequence)')
        db.execute('create unique index unique_event_id on events(event_id)')
        gaps = ['Missing '+kind for kind in ('request.submitted','request.completed','run.metadata','run.worker_metadata') if kind not in boundaries]
        meta = dict(version=VERSION, signature=source_signature, total=total, counts=dict(counts.most_common(200)),
            facets={k:dict(v.most_common(150)) for k,v in facets.items()},
            facet_distinct={k:len(v) for k,v in facets.items()},producers={k:sorted(v) for k,v in producers.items()},
            gaps=gaps, first_ns=first_ns,last_ns=last_ns,shared_clock=len(domains)==1 and not next(iter(domains),'unaligned').startswith('unaligned'))
        if signature(trace) != source_signature: raise ValueError('Source changed during indexing')
        db.execute('insert into metadata values (?)',(json.dumps(meta),));db.commit();db.close()
        os.link(staging,index)  # fail if someone else owns the destination
        os.unlink(staging)
        return meta
    except BaseException:
        db.close()
        # Preserve failed staging for diagnosis; no incomplete canonical index.
        raise


class Store:
    def __init__(self, trace, index):
        self.trace, self.index = Path(trace).resolve(), Path(index).resolve()
        self.meta = build_index(self.trace,self.index)

    @contextmanager
    def connect(self):
        db=sqlite3.connect(f'{self.index.as_uri()}?mode=ro',uri=True)
        db.row_factory=sqlite3.Row
        try:
            yield db
        finally:
            db.close()

    def where(self, params):
        conditions=[];args=[]
        for key,col in FILTERS.items():
            value=params.get(key,'')
            if value:
                if key=='expert':
                    conditions.append('(expert_id=? or sequence in (select sequence from tags where kind="expert" and value=?))');args.extend([value,value])
                else:conditions.append(col+'=?');args.append(value)
        if params.get('position'):
            conditions.append('sequence in (select sequence from tags where kind="position" and value=?)');args.append(params['position'])
        if params.get('q'):
            conditions.append('(event_id like ? or event_type like ? or summary like ?)')
            args.extend(['%'+params['q']+'%']*3)
        for key,op in [('from','>='),('to','<=')]:
            if params.get(key):conditions.append('sequence'+op+'?');args.append(int(params[key]))
        return (' where '+' and '.join(conditions) if conditions else ''), args

    def page(self, params):
        limit=min(max(int(params.get('limit',100)),1),250)
        where,args=self.where(params)
        cursor=int(params.get('cursor',0));direction=params.get('direction','next')
        clause=(' and ' if where else ' where ')+'sequence'+('<' if direction=='previous' else '>')+'?'
        with self.connect() as db:
            rows=[dict(r) for r in db.execute('select * from events'+where+clause+' order by sequence '+('desc' if direction=='previous' else 'asc')+' limit ?',args+[cursor,limit+1])]
        more=len(rows)>limit;rows=rows[:limit]
        if direction=='previous':rows.reverse()
        for row in rows:
            row.pop('offset');row.pop('length')
        return dict(events=rows,more=more)

    def event(self, seq):
        with self.connect() as db:
            row=db.execute('select * from events where sequence=?',(seq,)).fetchone()
            if row is None: raise KeyError(seq)
            if signature(self.trace)!=self.meta['signature']:raise ValueError('Source changed; refusing stale offsets')
            with self.trace.open('rb') as stream:
                stream.seek(row['offset']);e=json.loads(stream.read(row['length']))
            # Explicit identity references only: no invented causal edges.
            links={}
            for label,col,value in [('Operation events','operation_id',e.get('operation_id')),
                ('Parent operation events','operation_id',e.get('parent_operation_id')),
                ('Children of operation','parent_operation_id',e.get('operation_id')),
                ('Proposal events','proposal_id',e.get('proposal_id')),
                ('Transfer events','transfer_id',e.get('transfer_id')),
                ('Target pass events','verification_pass_id',e.get('verification_pass_id'))]:
                if value:links[label]={'filter':next(k for k,v in FILTERS.items() if v==col),'value':value}
            refs=[]
            for dep in e.get('dependencies',[]):
                if isinstance(dep,str):
                    found=db.execute('select sequence,event_id from events where event_id=?',(dep,)).fetchone()
                    refs.append(dict(found) if found else {'unresolved':dep})
            links['Dependencies']=refs
            interpretation=None
            if e['event_type']=='tokens.decision':
                from .trace_report import decision_payload
                target=db.execute('select sequence from events where verification_pass_id=? and event_type="target.inputs" limit 1',(e.get('verification_pass_id'),)).fetchone()
                if target:
                    target_event=self.event(target[0])['event']
                    if e.get('host_monotonic_ns') is not None and target_event.get('host_monotonic_ns') is not None:
                        interpretation=decision_payload(e,{e['verification_pass_id']:target_event})
            return {'event':e,'links':links,'decision_interpretation':interpretation}

    def layers(self, params):
        filtered={k:v for k,v in params.items() if k in ('request','pass','origin','consumer')}
        where,args=self.where(filtered)
        with self.connect() as db:
            rows=db.execute('select layer_id,event_type,count(*) as n,min(sequence) as first from events'+where+' group by layer_id,event_type',args).fetchall()
        ids=sorted({r['layer_id'] for r in rows if r['layer_id'] is not None})
        result=[dict(layer=i,events=0,routes=0,transfers=0,executions=0,first=None) for i in ids]
        by_layer={r['layer']:r for r in result}
        for row in rows:
            i=row['layer_id']
            if i is None:continue
            item=by_layer[i];item['events']+=row['n'];item['first']=min(item['first'] or row['first'],row['first'])
            for key,kind in [('routes','router.rows'),('transfers','transfer.enqueue'),('executions','expert.execute.start')]:
                if row['event_type']==kind:item[key]+=row['n']
        return result


def handler(store):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parsed=urlparse(self.path);params={k:v[-1] for k,v in parse_qs(parsed.query).items()}
            try:
                if parsed.path in ('/', '/advanced'):
                    body=Path(__file__).with_name('trace_viewer.html' if parsed.path=='/advanced' else 'trace_simple.html').read_bytes();kind='text/html; charset=utf-8'
                else:
                    if parsed.path.startswith('/api/simple'):
                        from .trace_simple import dispatch
                        result=dispatch(store, parsed.path, params)
                    elif parsed.path=='/api/meta':result=store.meta
                    elif parsed.path=='/api/events':result=store.page(params)
                    elif parsed.path=='/api/event':result=store.event(int(params['sequence']))
                    elif parsed.path=='/api/layers':result=store.layers(params)
                    else:self.send_error(404);return
                    body=json.dumps(result).encode();kind='application/json'
                self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
                self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
            except (ValueError,KeyError) as error:self.send_error(400,str(error))
        def log_message(self,*args):pass
    return Handler


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--trace',type=Path,required=True);p.add_argument('--index',type=Path)
    p.add_argument('--port',type=int,default=8765);p.add_argument('--index-only',action='store_true')
    args=p.parse_args();index=args.index or args.trace.with_suffix('.viewer-v2.sqlite')
    print('Opening/building trace index (CPU only)…',flush=True)
    store=Store(args.trace,index)
    print(f"Indexed {store.meta['total']:,} events; index: {index}",flush=True)
    if not args.index_only:
        server=ThreadingHTTPServer(('127.0.0.1',args.port),handler(store))
        print(f'Viewer: http://127.0.0.1:{args.port}',flush=True)
        try:server.serve_forever()
        except KeyboardInterrupt:pass
        finally:server.server_close()


if __name__=='__main__':main()
