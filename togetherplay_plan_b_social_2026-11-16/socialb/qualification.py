"""Metadata-only official-category JOIN; reuses existing frozen simulated labels."""
from collections import Counter
import sqlite3
from activeb.common import read_json,read_jsonl,write_json,write_jsonl,file_hash

def build(project,provider='openai'):
    from .pipeline import datasets
    splits=datasets(project,provider)
    official=read_json(project/'audits/official_mode_checks.json')
    contexts=read_jsonl(project/'data/contexts.jsonl');games={str(c['g']) for c in contexts}
    if games-set(official):raise ValueError('Audit every study game before freezing official-mode cohort')
    target=project/'runs'/f'{provider}_verified';out=target/'datasets'
    contract={'source_dataset_hashes':read_json(project/'runs'/provider/'datasets/manifest.json'),
      'official_categories_hash':file_hash(project/'audits/official_mode_checks.json'),
      'rule':'Official available categories must include both Single-player (2) and Multi-player (1) or Co-op (9); preserve complete blocks and original splits; never filter by responses or predictions.',
      'source_provider':provider,'new_llm_calls':0}
    write_json(target/'cohort_contract.json',contract,True)
    if (out/'manifest.json').exists():
        datasets(project,f'{provider}_verified');return read_json(target/'cohort_summary.json')
    blocks={r['block_id']:(r['g'],r['split']) for rs in splits for r in rs}
    db=sqlite3.connect(target/'qualification.sqlite3')
    db.executescript('DROP TABLE IF EXISTS official_modes; DROP TABLE IF EXISTS candidate_blocks; CREATE TABLE official_modes(game_id INTEGER PRIMARY KEY,status TEXT,single_player INTEGER,multiplayer INTEGER); CREATE TABLE candidate_blocks(block_id TEXT PRIMARY KEY,game_id INTEGER,split TEXT); CREATE INDEX block_game ON candidate_blocks(game_id);')
    db.executemany('INSERT INTO official_modes VALUES (?,?,?,?)',[(int(g),r['status'],int(r.get('single_player',False)),int(r.get('multiplayer',False))) for g,r in official.items()])
    db.executemany('INSERT INTO candidate_blocks VALUES (?,?,?)',[(bid,g,s) for bid,(g,s) in blocks.items()])
    sql="SELECT b.block_id FROM candidate_blocks b JOIN official_modes m ON b.game_id=m.game_id WHERE m.status='available' AND m.single_player=1 AND m.multiplayer=1 ORDER BY b.block_id"
    accepted={r[0] for r in db.execute(sql)};db.commit();db.close()
    stats={}
    for split,rows in zip(['train','validation','test'],splits):
        kept=[r for r in rows if r['block_id'] in accepted]
        if not kept or any(n!=3 for n in Counter(r['block_id'] for r in kept).values()):raise ValueError('Empty or incomplete paired split')
        write_jsonl(out/f'{split}.jsonl',kept,True)
        stats[split]={'rows':len(kept),'blocks':len({r['block_id'] for r in kept}),'focal_users':len({r['u'] for r in kept})}
    summary={'source_rows':sum(map(len,splits)),'retained_rows':sum(s['rows'] for s in stats.values()),'split_counts':stats,
      'checked_games':len(games),'dual_mode_games':sum(r['status']=='available' and r.get('single_player') and r.get('multiplayer') for r in official.values()),
      'official_statuses':dict(Counter(r['status'] for r in official.values())),
      'sql':sql,'new_llm_calls':0,'excluded_blocks':len(blocks)-len(accepted),
      'interpretation':'Official categories improve mode eligibility, but do not certify every game supports exactly two players or the hypothetical difficulty/role vocabulary.'}
    write_json(target/'cohort_summary.json',summary,True)
    write_json(out/'manifest.json',{s:file_hash(out/f'{s}.jsonl') for s in ['train','validation','test']},True)
    return summary
