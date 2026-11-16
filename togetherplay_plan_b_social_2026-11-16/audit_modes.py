"""Public Steam category audit for held-out games; no user data or API keys sent."""
import json,time,urllib.request,urllib.error,argparse
from pathlib import Path
from activeb.common import read_jsonl,read_json,write_json

ROOT=Path(__file__).resolve().parent

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--all-games',action='store_true');parser.add_argument('--retry-failed',action='store_true');args=parser.parse_args()
    cs=read_jsonl(ROOT/'data/contexts.jsonl')
    games={c['g']:c['game'] for c in cs if args.all_games or c['split']=='test' or c['game']['name']=='Outlast'}
    target=ROOT/'audits/official_mode_checks.json'
    records=read_json(target) if target.exists() else {}
    for g,game in sorted(games.items()):
        if str(g) in records and not (args.retry_failed and records[str(g)]['status']=='request_failed'):continue
        appid=game['source_game_id']
        if not appid.isdigit():raise ValueError('Expected numeric public Steam app ID')
        url=f'https://store.steampowered.com/api/appdetails?appids={appid}&filters=categories&l=english'
        row={'game':game['name'],'source_game_id':appid,'source_url':url,'retrieved_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'selection':'All study games, independent of outcomes.' if args.all_games else 'All held-out games, plus the pilot metadata discrepancy; independent of outcomes.'}
        if str(g) in records:
            old=records[str(g)];row['previous_attempts']=old.get('previous_attempts',[])+[{k:old.get(k) for k in ['status','retrieved_utc','http_status']}]
        try:
            with urllib.request.urlopen(url,timeout=15) as response:data=json.load(response)[appid]
            if data.get('success') and 'categories' in data.get('data',{}):
                cats=data['data']['categories'];ids={int(x['id']) for x in cats}
                row.update(status='available',categories=cats,single_player=2 in ids,multiplayer=bool(ids&{1,9}))
            else:row.update(status='unavailable')
        except urllib.error.HTTPError as exc:row.update(status='request_failed',http_status=exc.code)
        except (urllib.error.URLError,TimeoutError,OSError,ValueError,KeyError):row.update(status='request_failed')
        records[str(g)]=row;write_json(target,records)
        time.sleep(1.)
    from collections import Counter
    print(json.dumps({'checked_games':len(records),'status':dict(Counter(r['status'] for r in records.values())),
      'single_and_multi':sum(r.get('single_player',False) and r.get('multiplayer',False) for r in records.values())},ensure_ascii=False))

if __name__=='__main__':main()
