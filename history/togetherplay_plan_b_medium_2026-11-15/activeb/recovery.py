"""Explicit one-call recovery; keeps failed entry and its uncertain cost frozen."""
import json
from .teacher import CachedTeacher,parse_decision,digest

def recover_call(config,cache_dir,failed_key):
    teacher=CachedTeacher(config,cache_dir)
    if teacher.cache.get('recovery',failed_key) is not None:
        raise RuntimeError('This failed call already has a recorded replacement')
    with teacher.cache.connect() as db:
        row=db.execute("SELECT payload,checksum FROM entries WHERE kind='call' AND key=? AND status='failed'",(failed_key,)).fetchone()
    if row is None:raise RuntimeError('Recovery requires one existing failed call')
    import hashlib
    if hashlib.sha256(row[0].encode('utf-8')).hexdigest()!=row[1]:raise RuntimeError('Failed record checksum mismatch')
    failed=json.loads(row[0]);request=failed['request']
    if failed.get('http_status') not in (None,408,429,500,502,503,504):raise RuntimeError('Not a transient transport/status failure')
    if request['fingerprint']!=teacher.fingerprint:raise RuntimeError('Teacher protocol changed; cannot recover under another protocol')
    key,response=teacher._complete(request['messages'],request['schema'],
        {'manual_retry_of':failed_key,'original_identity':request['identity']},request['purpose'],request['attempt'])
    if response['finish_reason']!='stop':raise RuntimeError('Replacement incomplete; original failure remains frozen')
    parse_decision(response['raw'],request['schema'])
    record={'failed_call_key':failed_key,'replacement_call_key':key,
            'original_failed_entry_retained':True,'original_uncertain_reservation_retained':True,
            'reason':'Explicit single-call recovery after inspected network failure during authorized experiment',
            'new_usage':response['usage'],'request_content_hash':digest({'messages':request['messages'],'schema':request['schema']})}
    teacher.cache.put('recovery',failed_key,record)
    return record
