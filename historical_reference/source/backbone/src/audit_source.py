import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import zipfile,io,json,numpy as np,scipy.sparse as sp
from common import *
import argparse
ap=argparse.ArgumentParser();ap.add_argument('--source-zip',default=str(ROOT.parent/'Steam_PIA_VAE_Experiments_2026-10-26.zip'));args=ap.parse_args()
zpath=Path(args.source_zip).expanduser().resolve()
if not zpath.exists():raise SystemExit('Original source ZIP required for this optional source audit; inference replay does not need it.')
with zipfile.ZipFile(zpath) as z:
 ids=np.load(io.BytesIO(z.read('pia_project/cache/seed42/items.npy')),allow_pickle=False)
 x=sp.load_npz(io.BytesIO(z.read('pia_project/cache/seed42/train.npz'))).tocsr()
assert x.has_canonical_format and (x.data==1).all();mapping={int(v):i for i,v in enumerate(ids)};checks={}
for split in ['warm','val','test']:
 selected=np.load(ROOT/f'data/{split}_item_ids.npy');cols=[mapping[int(v)] for v in selected];src=x[:,cols].tocsr();now=sp.load_npz(ROOT/f'data/{split}_interactions.npz').tocsr();assert (src-now).nnz==0
 assert (np.asarray(src.sum(0)).ravel()>=50).all();checks[split]={'n_items':len(selected),'positive_edges':now.nnz,'exactly_matches_original_source':True,'support_ge50':True}
gt=sp.load_npz(ROOT/'data/graph_train.npz');wv=sp.load_npz(ROOT/'data/warm_validation.npz');wt=sp.load_npz(ROOT/'data/warm_test.npz');warm=sp.load_npz(ROOT/'data/warm_interactions.npz');assert (gt+wv+wt-warm).nnz==0
record={'source_path':zpath.name,'source_sha256':sha(zpath),'source_shape':list(x.shape),'source_nnz':x.nnz,'source_binary_and_canonical':True,'per_split':checks,'warm_train_val_test_union_exact':True,'nonzero_training_users':int((np.diff(gt.indptr)>0).sum()),'no_previous_teacher_weights_used':True}
dump(ROOT/'results/original_source_audit.json',record);print(json.dumps(record,indent=2))
