import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2');os.environ.setdefault('OMP_NUM_THREADS','2')
import torch,json,numpy as np,scipy.sparse as sp
from common import *
from train_transfer import inputs,make_model,predict

torch.set_num_threads(2);torch.set_num_interop_threads(1)
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--kind',choices=['mf','lightgcn','xsimgcl','dimcl']);args=ap.parse_args()
freeze=json.loads((ROOT/'results/frozen_before_test.json').read_text());kind=args.kind or freeze['pretest_residual_backbone_choice'];ci=json.loads((ROOT/f'results/selections/{kind}.json').read_text())['selected_config'];tag=f'{kind}_s17_c{ci}';mode='dm_reference_residual'
teacher=dict(np.load(ROOT/f'results/teachers/{tag}/embeddings.npz'));ck=torch.load(ROOT/f'results/transfers/{tag}__{mode}/checkpoint.pt',weights_only=True,map_location='cpu');m=make_model(ck['condition_dim'],ck['cfg']);m.load_state_dict(ck['state']);c,_,ref=inputs(mode,'test',teacher);v=predict(m,mode,c,ref,2017);previous=np.load(ROOT/f'results/evaluation/{tag}__{mode}__test_vectors.npy');delta=float(np.abs(v-previous).max());assert delta==0
truth=sp.load_npz(ROOT/'data/test_interactions.npz').tocsr();users=np.load(ROOT/'data/test_users.npy');met=evaluate_vectors(teacher['user'],v,truth,users,save=ROOT/'results/replay_temp.npz');r=dict(np.load(ROOT/'results/replay_temp.npz'));original=dict(np.load(ROOT/f'results/evaluation/{tag}__{mode}__test.npz'));assert np.array_equal(r['top'],original['top']);(ROOT/'results/replay_temp.npz').unlink()
dump(ROOT/('results/portable_replay_'+kind+'.json' if args.kind else 'results/portable_replay.json'),{'replayed_tag':tag,'method':mode,'max_vector_difference':delta,'rankings_equal_users':len(users),'metrics':met,'cwd':os.getcwd()});print(tag,len(users),delta)
