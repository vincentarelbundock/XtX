"""Reduce warm repetitions within a process before matching builds."""
import csv
import sys
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import median, fmean

D = Path(__file__).resolve().parent / 'results'
if __name__ == '__main__' and len(sys.argv) == 2:
    D = Path(sys.argv[1])
KEY = 'case split seed layout n p groups signed skew sha256 lang storage threads resolved blas op'.split()


def read(name):
    with (D/(name+'.tsv')).open() as f:
        yield from csv.DictReader(f, delimiter='\t')


def save(name, rows):
    with (D/(name+'.tsv')).open('w') as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter='\t', lineterminator='\n')
        w.writeheader()
        for row in rows:
            w.writerow({k: f'{v:.8g}' if isinstance(v, float) else v for k,v in row.items()})


def group(rows, fields):
    by = defaultdict(list)
    for r in rows:
        by[tuple(r[k] for k in fields)].append(r)
    return by


def pairs(names):
    for key, data in group([r for name in names for r in read(name)], KEY).items():
        row = dict(zip(KEY,key))
        blocks = group(data, ['build','order'])
        assert len(blocks) == (4 if names[0] in ('pairs','repeat','wide') else 2)
        for build in ('base','candidate'):
            reps = [z for (b,i),z in blocks.items() if b == build]
            assert len(reps)*2 == len(blocks)
            for z in reps:
                assert [int(r['rep']) for r in z] == list(range(len(z))) and len(z)>1
            for metric in ('ms','cpu_ms'):
                row[build+'_'+metric] = median(median(float(r[metric]) for r in z[1:]) for z in reps)
            row[build+'_cold'] = median(float(z[0]['ms']) for z in reps)
            row[build+'_kib'] = max(int(r['peak_kib']) for z in reps for r in z)
        row['max_error'] = max(float(r['max_error']) for r in data)
        row['saved_ms'] = row['base_ms'] - row['candidate_ms']
        row['speedup'] = row['base_ms']/row['candidate_ms']
        yield row


def ratio(rows):
    return sum(r['base_ms'] for r in rows)/sum(r['candidate_ms'] for r in rows)


def logmean(rows):
    return math.exp(fmean(math.log(r['speedup']) for r in rows))


def summary(tests):
    rows = []
    for (lang,t,op), data in sorted(group(tests, ['lang','threads','op']).items()):
        # Resample the input/process blocks. Keep ABBA or BAAB together.
        rng = random.Random(404)
        boots = sorted(ratio(rng.choices(data,k=len(data))) for i in range(4000))
        rows.append(dict(lang=lang,threads=t,op=op,inputs=len(data),base_ms=sum(r['base_ms'] for r in data),
                         candidate_ms=sum(r['candidate_ms'] for r in data),ratio=ratio(data),
                         lo=boots[99],hi=boots[3899],geomean=logmean(data),
                         median_saved_ms=median(r['saved_ms'] for r in data),
                         worst_ms=min(r['saved_ms'] for r in data),
                         base_cpu_ms=sum(r['base_cpu_ms'] for r in data),
                         candidate_cpu_ms=sum(r['candidate_cpu_ms'] for r in data)))
    return rows


def fits():
    # Match the median total of each arm. The component boundaries are the
    # medians of cumulative timestamps, so their differences add to that total.
    rows = []
    for filename, arm, setting in [('fits-base-full','base',None),('blas-base-4','base',1),
                                   ('blas-candidate-4','candidate',1)]:
        data = [r for r in read(filename) if int(r['iteration'])>0]
        for (n,f,t,method),z in group(data,['n','factors','threads','method']).items():
            design = median(float(r['design_ms']) for r in z)
            ready = median(float(r['design_ms']) + float(r['setup_ms']) for r in z)
            total = median(float(r['total_ms']) for r in z)
            rows.append(dict(run=arm,build='main' if method=='block' else arm, n=int(n),
                             factors=int(f),threads=int(t),blas=setting or int(t),
                             trials=len(z),design=design,setup=ready-design,solver=total-ready,total=total,
                             cpu=median(float(r['cpu_ms']) for r in z),peak=max(int(r['peak_rss_kib']) for r in z)))
    save('fit-summary',rows)
    return [r for r in rows if r['run']=='candidate']


def figures(records):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    def pick(split, lang, t, op, **attrs):
        result, = [r for r in records if r['split']==split and r['lang']==lang and r['layout']=='continuous'
                   and r['threads']==str(t) and r['blas']=='1' and r['op']==op
                   and all(r[k]==str(v) for k,v in attrs.items())]
        return result
    fig, axes = plt.subplots(2,2,figsize=(9,6.5),layout='constrained')
    for (top,lower),lang in zip(axes.T,['R','Python']):
        for build, label, c in [('base','Baseline','#62697c'),('candidate','Revised','#00745c')]:
            xs = [1,2,3,4,8]
            ys = [pick('scale',lang,t,'group')[build+'_ms'] for t in xs]
            top.plot(xs,ys,'o-',color=c,label=label)
        top.set_xticks(xs)
        if lang == 'Python':
            top.set_yscale('log')
            top.set_yticks([1,2,5,10,20,50],labels=['1','2','5','10','20','50'])
            top.minorticks_off()
        else:
            top.set_ylim(bottom=0)
        top.set_title(lang+' grouped sum, 65,537 × 64',loc='left')
        top.set_xlabel('XtX workers requested')
        top.set_ylabel('Milliseconds (log scale)' if lang=='Python' else 'Milliseconds')
        top.legend(frameon=False)
        for p,c in [(16,'#825102'),(128,'#215fa7')]:
            for i,n in enumerate([2048,100000,1000000]):
                r = pick('pilot',lang,4,'group',p=p,n=n)
                v = r['saved_ms']
                lower.bar(i+(-.19 if p==16 else .19),v,width=.36,color=c,label=f'{p} columns' if not i else None)
        lower.set_xticks(range(3),['2,048','100,000','1 million'])
        lower.set_xlabel('Rows')
        lower.set_ylabel('Milliseconds saved')
        lower.set_title(lang+' grouped sum, four workers',loc='left')
        lower.legend(frameon=False)
        for ax in [top,lower]:
            ax.spines[['right','top']].set_visible(False)
            ax.grid(axis='y',alpha=.18)
    fig.savefig(D/'groups.png',dpi=160)
    plt.close(fig)
    fit = fits()
    fig, panels = plt.subplots(1,2,figsize=(9,3.4),layout='constrained')
    for ax,n in zip(panels,[200000,5000000]):
        rows = sorted([r for r in fit if r['n']==n],key=lambda r:(r['factors'],r['build']!='main'))
        left = [0.]*4
        for metric,c in [('design','#c68229'),('setup','#624994'),('solver','#0a7667')]:
            ax.barh(range(4),[r[metric] for r in rows],left=left,label=metric.capitalize(),color=c,height=.66)
            left = [l+r[metric] for l,r in zip(left,rows)]
        for i,total in enumerate(left):
            ax.text(total*1.015,i,f'{total:.1f}',va='center',fontsize=9)
        ax.set_xlim(0,max(left)*1.21)
        ax.set_title(f'{n:,} rows',loc='left')
        ax.set_yticks(range(4), ['Main, 1 factor','Prepared, 1 factor','Main, 2 factors','Prepared, 2 factors'])
        ax.invert_yaxis()
        ax.set_xlabel('Milliseconds through convergence')
        ax.spines[['right','top','left']].set_visible(False)
        ax.tick_params(axis='y',length=0)
    panels[0].legend(ncol=3,loc='lower left',bbox_to_anchor=(0.,1.12),frameon=False)
    fig.savefig(D/'fits.png',dpi=160)
    plt.close(fig)


if __name__ == '__main__':
    records = []
    for names, count in [(['pairs'],96),(['held'],180),(['pilot','replay'],360),
                         (['scale','scaling'],270),(['shape','shapes'],140)]:
        data = list(pairs(names))
        assert len(data)==count, (names,len(data))
        records.extend(data)
        if names==['pairs']:
            save('focus-summary',summary(data))
        for (lang,), block in group(data,['lang']).items():
            print(names[0],lang,'equal calls',round(ratio(block),3),'geomean',round(logmean(block),3),
                  'worst ms',round(min(r['saved_ms'] for r in block),3))
    if (D/'repeat.tsv').exists():
        repeats = list(pairs(['repeat']))
        assert len(repeats) == 120
        save('repeat-summary',repeats)
    if (D/'wide.tsv').exists():
        wide = list(pairs(['wide']))
        assert len(wide) == 20
        save('wide-summary',wide)
    save('comparisons',records)
    figures(records)
