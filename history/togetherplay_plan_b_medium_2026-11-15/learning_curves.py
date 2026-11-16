"""Post-hoc CUDA evaluation of frozen acquisition checkpoints; no new labels/fits.

Only run after all strategies have finished. Results never feed back to acquisition.
"""
from pathlib import Path
import run
from activeb.common import read_json,write_json
from activeb.pipeline import load_dataset,metrics,strip_labels
from activeb.student import load_student,predict_student

root=Path(__file__).resolve().parent
study=read_json(root/'configs/study.json')
strategies=('active_agent','active_score','random')
if not all((root/'runs'/f'openai_{s}'/'results/summary.json').exists() for s in strategies):
    raise RuntimeError('Learning curves require all acquisition and final evaluations complete')
out=[]
for strategy in strategies:
    folder=root/'runs'/f'openai_{strategy}'
    ds,manifest=load_dataset(folder)
    for i in range(study['experiment']['rounds']):
        stage=folder/'acquisition'/f'round_{i:02d}'
        m=load_student(stage/'ptabm','cuda',False)
        if m.provenance['device']!='cuda' or m.provenance['seed']!=17:raise RuntimeError('Device/seed mismatch')
        pred,timing=predict_student(m,[strip_labels(r) for r in ds['test']],repeats=1)
        scores=metrics(ds['test'],pred,'cuda',True)
        blocks=study['experiment']['initial_blocks']+i*study['experiment']['blocks_per_round']
        out.append({'strategy':strategy,'training_blocks':blocks,'training_action_rows':blocks*12,
                    'metrics':scores,'timing':timing,'checkpoint':str(stage.relative_to(root)/'ptabm'),
                    'evaluation_scope':'post-hoc fixed test only; never used by acquisition'})
        del m
    final=read_json(folder/'results/ptabm/metrics.json')
    out.append({'strategy':strategy,'training_blocks':len(manifest['selected_train_blocks']),
                'training_action_rows':len(ds['train']),'metrics':final,'checkpoint':str(folder.relative_to(root)/'models/ptabm'),
                'evaluation_scope':'post-hoc final fixed test'})
write_json(root/'reports/learning_curves.json',out)
print('Saved 12 frozen-checkpoint learning-curve points; CUDA, seed17; API calls=0; new fits=0.')
