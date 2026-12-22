"""Exploratory (section 17): rescore phase 0's saved answers with the six API imports put right. CPU only."""
import ast,json,sys
sys.path.insert(0,'.')  # run from the repository root
from nme.cross_api import *
from nme.hybrid_bugfix import RealPytestVerifier
from nme.hybrid_repo_api import verify_repo_api_solution
T={t.task_id:t for t in make_cross_api_tasks()}
IMP=ast.parse("from nme.idle_sleep import AdapterStore, SleepEpisode, append_episode, make_patch_diff, new_episode_id, read_episodes").body
V=RealPytestVerifier(timeout=15.0,hash_seeds=(0,1,2))
def fix(code):
    try: tree=ast.parse(code)
    except SyntaxError: return None
    fut=[n for n in tree.body if isinstance(n,ast.ImportFrom) and n.module=='__future__']
    rest=[n for n in tree.body if n not in fut and not(isinstance(n,ast.ImportFrom) and (n.level or (n.module or '').startswith('nme')))]
    tree.body=fut+IMP+rest
    return ast.unparse(tree)
d=json.load(open('results/repo_api_v06/cross_api/phase0.json')); out={}
for a,v in d['arms'].items():
    r={}
    for x in v['rows']:
        t=T[x['task_id']]; c=fix(x['code'])
        res=verify_repo_api_solution(c,t,verifier=V) if c else None
        r[t.function_name]=res.tests_passed if res else None
    out[a]={'checks':sum(min(z or 0,4) for z in r.values()),'solved':sum(z==4 for z in r.values()),'by_task':r}
    print(a,out[a], v['member_recall']['episode_log'],v['member_recall']['adapter_store'])
json.dump(out,open('results/repo_api_v06/cross_api/import_repair.json','w'),indent=1)
