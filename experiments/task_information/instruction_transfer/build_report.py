"""Figures and a single experiment record, using aggregate exports only."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

R=Path(__file__).resolve().parent
E=json.loads((R/'evaluate.json').read_text())['benchmarks']
V=json.loads((R/'verify.json').read_text())
G=json.loads((R/'generate.json').read_text())
L=json.loads((R/'predict.json').read_text())
C=json.loads((R/'protocol.json').read_text())
assert V['all_passed']
OUT=R/'figures';OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':['Arial','Helvetica','DejaVu Sans'],'font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':1,
                     'legend.frameon':False,'pdf.fonttype':42,'svg.fonttype':'none','savefig.dpi':300})
BLUE='#0F4D92';RED='#B64342';GRAY='#767676'
def save(fig,name):
    for ext in ['png','pdf','svg']:
        fig.savefig(OUT/f'{name}.{ext}',bbox_inches='tight',facecolor='white')
    plt.close(fig)

keys=[('ifeval','strict'),('ifeval','loose'),('ifbench','strict'),('ifbench','loose')]
labels=['IFEval\nstrict','IFEval\nloose','IFBench\nstrict','IFBench\nloose']
fig,axes=plt.subplots(1,2,figsize=(10,4))
ax=axes[0];xx=np.arange(4)
for offset,name,color,hatch in [(-.16,'actual',RED,''),(.16,'prediction',BLUE,'//')]:
    yy=[100*E[b][m]['methods']['frozen_pooled_linear_2100']['actual_score' if name=='actual' else 'predicted_score'] for b,m in keys]
    bars=ax.bar(xx+offset,yy,.28,color=color,edgecolor='#272727',linewidth=.6,hatch=hatch,
                label='Official score' if name=='actual' else 'Frozen-head forecast')
    ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
baseline=100*E['ifeval']['strict']['methods']['source_training_constant']['predicted_score']
ax.axhline(baseline,color=GRAY,ls='--',lw=1.2,label=f'Source training rate ({baseline:.1f}%)')
ax.set(xticks=xx,xticklabels=labels,ylim=(0,105),ylabel='Score (%)',title='a  Forecast and observed full-benchmark score')
handles,legend_labels=ax.get_legend_handles_labels()
ax=axes[1]
for i,(b,mode) in enumerate(keys):
    v=E[b][mode];lo,hi=v['nll_delta_95ci'];delta=v['nll_delta_vs_source_constant']
    ax.hlines(i,lo,hi,color=BLUE,lw=2);ax.plot(delta,i,'o',color=BLUE,ms=6)
ax.axvline(0,color=GRAY,ls='--',lw=1)
ax.set(yticks=range(4),yticklabels=[s.replace('\n',' ') for s in labels],
       xlabel='Head NLL − source-constant NLL\nNegative favors the frozen head',
       title='b  Paired question-bootstrap 95% intervals')
ax.invert_yaxis();ax.grid(axis='x',alpha=.12)
fig.suptitle('Transfer from MMLU-Pro correctness to instruction following',fontsize=13)
fig.legend(handles,legend_labels,loc='lower center',ncol=3,fontsize=8)
fig.tight_layout(pad=1.3,rect=(0,.06,1,1));save(fig,'transfer_overview')

fig,axes=plt.subplots(1,2,figsize=(8.5,4),sharex=True,sharey=True)
for b,ax in zip(['ifeval','ifbench'],axes):
    for mode,color,marker in [('strict',BLUE,'o'),('loose',RED,'s')]:
        bins=E[b][mode]['reliability']
        ax.plot([v['predicted'] for v in bins],[v['actual'] for v in bins],color=color,lw=1,alpha=.6)
        ax.scatter([v['predicted'] for v in bins],[v['actual'] for v in bins],
                   s=[12+v['n']*.3 for v in bins],marker=marker,color=color,label=mode.capitalize())
    ax.plot([0,1],[0,1],ls='--',color=GRAY,lw=1,label='Perfect calibration')
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability in bin',title=b.replace('ifeval','IFEval').replace('ifbench','IFBench'))
    ax.grid(alpha=.12)
axes[0].set_ylabel('Observed prompt pass rate in bin');axes[1].legend(fontsize=8,loc='upper left')
fig.suptitle('Calibration of the unchanged source head; marker area reflects bin count',fontsize=11)
fig.tight_layout(pad=1.3);save(fig,'transfer_calibration')

lines=['# Frozen predictor transfer to instruction following','',
       'Completed: 2026-11-18. The existing 2,100-label Qwen3-1.7B pooled linear head is frozen. '
       'It was trained on official MMLU-Pro math, chemistry and engineering outcomes. '
       'This experiment evaluates all 541 IFEval and 300 IFBench single-turn questions.','',
       '## Results','',
       '| Benchmark / label | Official score | Head forecast | Absolute error (pp) | Head NLL | Source-rate NLL | Constant-0.5 NLL | AUROC |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
for b,mode in keys:
    v=E[b][mode];h=v['methods']['frozen_pooled_linear_2100'];base=v['methods']['source_training_constant']
    half=v['methods']['constant_0.5']
    lines.append(f"| {b} / {mode} | {100*h['actual_score']:.2f}% | {100*h['predicted_score']:.2f}% | {h['score_error_pp']:.2f} | {h['nll']:.4f} | {base['nll']:.4f} | {half['nll']:.4f} | {h['auroc']:.3f} |")
lines+=['','The same probability forecast is compared with two different official labels. '
        'Strict prompt-level pass is the registered primary target. IFBench reports loose prompt accuracy in its paper; '
        'both official modes and instruction-level scores are preserved in [evaluate.json](evaluate.json).','',
        'The frozen source head overestimates both benchmarks. Strict AUROC is 0.516 on IFEval and 0.523 on IFBench, '
        'close to random ranking. IFEval strict mean-score error improves over the source-rate constant, '
        'while its NLL is slightly worse than the fixed 0.5 forecast. IFBench score error and NLL are substantially worse '
        'than both fixed constants. The previously trained MMLU-Pro head has weak direct transfer to these instruction-following outcomes.','',
        '## Uncertainty','',
        'NLL differences below use 2,000 paired question bootstrap samples, conditional on the frozen head, '
        'target solver and declared generation policy. The full-benchmark scores above are the actual observed scores; '
        'the intervals describe variation under question resampling, not uncertainty about which score was observed.','']
for b,mode in keys:
    v=E[b][mode];lo,hi=v['nll_delta_95ci']
    lines.append(f"- {b} {mode}: head minus source-constant NLL {v['nll_delta_vs_source_constant']:+.4f}, 95% interval [{lo:+.4f}, {hi:+.4f}].")
lines+=['','## Protocol and reproduction','',
        'The original author prompts and strict/loose verifiers are used without edits. '
        'The pinned Qwen chat template renders one original user message with no system message and thinking disabled. '
        'Greedy generation uses at most 4,096 new tokens and an 8,192-token context. '
        'The IFBench author README specifies temperature zero; its current generation configuration defaults to 4,096 tokens. '
        'The IFEval author release has no universal token limit; this run declares and fixes the same model-specific limit. '
        'Source MMLU-Pro used raw five-shot prompts and a different token budget: this experiment tests their joint transfer '
        'with the change of behavior, rather than isolating each shift.','',
        'Before target scoring, the wrapper was corrected to preserve the author strict-then-loose call order on the same input objects. '
        'This lets the unchanged strict verifier remove null keyword arguments before the unchanged loose verifier consumes them. '
        'The original registered source and the exact one-line orchestration correction are recorded on the remote volume; '
        'the prompts, frozen predictions, head and generated responses were preserved.','',
        f"Prediction was locked before any target answer was generated. Eight independent source-vector controls have minimum cosine {L['control']['min_cosine']:.6f} "
        f"and maximum logit difference {L['control']['max_abs_logit_difference']:.6f}. All {len(V['checks'])} verification checks pass.",'',
        '| Benchmark | Generated tokens | Responses reaching token limit |','|---|---:|---:|']
for b,v in G['summary'].items():lines.append(f"| {b} | {v['generated_tokens']} | {v['truncated']} / {v['questions']} |")
lines+=['',f"Generation elapsed time: {G['seconds']:.1f} seconds on one A100-80GB. No head training or target calibration.",'',
        '```sh','modal run --detach experiments/task_information/instruction_transfer/remote.py',
        'python3 experiments/task_information/instruction_transfer/build_report.py','```','',
        f"Raw records, original source, features, logits, weights and responses stay on Modal volume `cs467-public-outcomes-20261023`, run `{C['run']}`. "
        'Local files hold only code, pinned configuration, aggregate metrics and figures. See [protocol.json](protocol.json).','',
        '## Figures','',
        '![Score forecasts and paired loss comparison](figures/transfer_overview.png)','',
        '![Probability calibration](figures/transfer_calibration.png)','']
(R/'README.md').write_text('\n'.join(lines))
print(json.dumps({'report':str(R/'README.md'),'figure_stems':['transfer_overview','transfer_calibration']}))
