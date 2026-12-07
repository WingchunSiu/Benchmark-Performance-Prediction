"""Reconstruct aggregate method labels; keep the frozen evaluator output intact."""
from pathlib import Path
import hashlib,json,re
import numpy as np
HERE=Path(__file__).resolve().parent
read=lambda n:json.loads((HERE/n).read_text())
def write(n,v):(HERE/n).write_text(json.dumps(v,indent=2,allow_nan=False)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
r=read('evaluate.json');before=sha(HERE/'evaluate.json');groups={}
for name in r['per_run']:
    # Match an actual seed identifier, not names such as __score or __support_rate.
    label=re.sub(r'__s\d+(?=__|$)','',name)
    groups.setdefault(label,[]).append(name)
methods={}
for label,names in groups.items():
    families=sorted(r['per_run'][names[0]]['families'])
    per=[float(np.mean([r['per_run'][n]['families'][fam]['ae_pp'] for fam in families])) for n in names]
    methods[label]={'primary_mae_pp':float(np.mean(per)),'runs':len(names),'per_run_primary_mae_pp':per,
                    'families':{fam:{k:float(np.mean([r['per_run'][n]['families'][fam][k] for n in names])) for k in ['actual_percent','predicted_percent','ae_pp','bias_pp','nll','brier','auroc']} for fam in families}}
for label in [f'{b}__{m}__{rule}' for b in ['half','full'] for m in ['logistic','mlp','moe'] for rule in ['score','nll']]:
    assert abs(methods[label]['primary_mae_pp']-r['methods'][label]['primary_mae_pp'])<1e-10
    assert methods[label]['runs']==3
for label in ['half__support_rate','full__support_rate','reference__support_rate','reference__separate3_score','reference__separate3_nll']:
    assert label in methods and methods[label]['runs']==1
r['methods']=methods;r['summary']['primary_mae_pp']={k:v['primary_mae_pp'] for k,v in methods.items()}
r['reporting_note']='Canonical labels reconstructed from per_run aggregate records; frozen evaluate.json retained. All12 LR/MLP/MoE primary/secondary means and registered paired contrasts unchanged.'
write('evaluate_report.json',r)
write('reporting_amendment.json',{'date':'2026-12-01','reason':'Frozen evaluator used __s substring as seed detector, also matching __support_rate and __separate3. This affected labels/grouping of constant and independent-head references, not primary LR/MLP/MoE groups or registered paired comparisons.',
    'scope':'Aggregate reporting only; no train/dev/query changes, no fitting/selection/prediction changes, no official score changes.',
    'original_sha256':before,'corrected_sha256':sha(HERE/'evaluate_report.json'),
    'checks':{'all12_main_selection_means_unchanged':True,'all_constant_and_reference_labels_separate':True,
              'all_individual_run_metrics_unchanged':r['per_run']==read('evaluate.json')['per_run'],
              'registered_paired_contrasts_unchanged':r['paired']==read('evaluate.json')['paired']}})
print('Canonical aggregate labels verified; primary comparisons unchanged.')
