"""Reproducible teaching examples for Qualia Mira edition 3.

Python 3.10+, standard library. All constructed examples are functional models,
not tests of consciousness. Chapter 31 reads a separately attributed real-data
feature table and reports a limited exploratory association analysis.
"""
from __future__ import annotations
import argparse,csv,json,math,random,statistics,hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parent

def update(p,positive,reliability=.75,retention=.8):
    prior=.5+retention*(p-.5)
    like=reliability if positive else 1-reliability
    total=prior*like+(1-prior)*(1-like)
    if total<=0:raise ValueError('Observation impossible under model')
    return prior*like/total

def source_history():
    rows=[('A',1),('B',0),('A',1),('B',1)]
    common=.5;separate={};out=[]
    for source,obs in rows:
        common=update(common,obs)
        separate[source]=update(separate.get(source,.5),obs)
        out.append({'source':source,'observation':obs,'M0':update(.5,obs),'M1':common,'M2':separate[source],'M1I':separate[source]})
    return out

def workspace():
    inputs=[(0,0),(1,0),(0,1),(1,1),(1,0),(None,1),(None,0),(None,1),(None,0),(None,1)]
    results={}
    for name,rec,broadcast in [('full',True,True),('no_return',False,True),('no_broadcast',True,False),('neither',False,False)]:
        trace=[]
        for local,context in inputs:
            initial=0 if local is None else local
            final=context if local is None and rec else initial
            memory=final if broadcast else 0
            truth=context if local is None else local
            trace.append(dict(local=local,context=context,initial=initial,final=final,memory=memory,target=truth))
        results[name]={'recognition_correct':sum(r['final']==r['target'] for r in trace),'memory_correct':sum(r['memory']==r['target'] for r in trace),'n':len(trace),'trace':trace}
    results['direct_access']={'recognition_correct':10,'memory_correct':10,'n':10}
    return {'kind':'constructed_functional_example','modes':results}

def world_action():
    posterior_right=(.6*.8)/(.6*.8+.4*.2)
    posterior_left=(.6*.2)/(.6*.2+.4*.8)
    return {'kind':'constructed_functional_example','posterior_right_signal':posterior_right,'posterior_left_signal':posterior_left,
            'commands':[{'target':target,'direct_mapping':direct,'command':target if direct else 1-target} for target in [0,1] for direct in [True,False]]}

def habituation():
    h={'A':0.,'B':0.};resource=1.;trace=[]
    for step,stimulus in enumerate(['A']*5+['B']+[None]*5+['A']):
        if stimulus is None:
            h={k:.8*v for k,v in h.items()};resource+=.2*(1-resource)
            trace.append({'step':step+1,'stimulus':None,'specific_response':None,'resource_response':None})
        else:
            response=1-h[stimulus]
            trace.append({'step':step+1,'stimulus':stimulus,'specific_response':response,'resource_response':resource})
            h[stimulus]+=.2*(1-h[stimulus]);resource*=.8
    return {'kind':'constructed_functional_example','trace':trace}

def sigmoid(x):return 1/(1+math.exp(-x))

def mutual_step(p=.5,q=.5,x=0.,h=0.,b=1.,d=1.,intervention=None):
    if intervention:
        if intervention[0]=='p':p=intervention[1]
        elif intervention[0]=='q':q=intervention[1]
        else:raise ValueError('Unknown intervention')
    next_p=sigmoid(x+b*(2*q-1));next_q=sigmoid(h+d*(2*p-1))
    return {'p':next_p,'q':next_q,'query':1-abs(2*next_p-1)>.75}

def mutual():
    out={}
    for name,b,d in [('mutual',1.,1.),('source_to_feature_only',1.,0.),('feature_to_source_only',0.,1.),('uncoupled',0.,0.)]:
        out[name]={label:mutual_step(b=b,d=d,intervention=target) for label,target in [('baseline',None),('do_q_08',('q',.8)),('do_p_08',('p',.8))]}
    return {'kind':'constructed_causal_organization_example','scope':'No phenomenal inference follows from this matrix alone.','modes':out}

def generate(model,seed,n=120,n_sources=2,reliability=.75,retention=.8):
    rng=random.Random(seed);hidden={};rows=[]
    for t in range(n):
        source=str(t%n_sources)
        key='global' if model=='M1' else source
        if model=='M0':state=rng.randrange(2)
        elif key not in hidden:state=rng.randrange(2)
        else:state=hidden[key] if rng.random()<(1+retention)/2 else 1-hidden[key]
        hidden[key]=state
        obs=state if rng.random()<reliability else 1-state
        rows.append({'source':source,'observation':obs})
    return rows

def score(model,rows,reliability=.75,retention=.8,trace=False):
    beliefs={};errors=[];predictions=[]
    for row in rows:
        key='global' if model=='M1' else row['source']
        old=.5 if model=='M0' else beliefs.get(key,.5)
        prior=.5+retention*(old-.5)
        forecast=reliability*prior+(1-reliability)*(1-prior)
        # Forecast is saved before the current observation is used.
        predictions.append(forecast)
        outcome=int(row['observation']);errors.append((forecast-outcome)**2)
        beliefs[key]=update(old,outcome,reliability,retention)
    result={'brier':statistics.fmean(errors)}
    if trace:result.update(predictions=predictions,errors=errors)
    return result

def recovery():
    matrix={m:{n:0 for n in ['M0','M1','M2','tie']} for m in ['M0','M1','M2']}
    all_series=[]
    for gi,generator in enumerate(['M0','M1','M2']):
        for run in range(30):
            rows=generate(generator,10000+gi*1000+run)
            scores={m:score(m,rows)['brier'] for m in ['M0','M1','M2']}
            best=min(scores.values());winners=[m for m,v in scores.items() if abs(v-best)<1e-12]
            winner=winners[0] if len(winners)==1 else 'tie';matrix[generator][winner]+=1
            all_series.append({'generator':generator,'run':run,'scores':scores,'selected':winner})
    parameter_rows=generate('M2',27001,n=1200)
    grid=[]
    for retention in [i/10 for i in range(11)]:
        for reliability in [.55+i*.05 for i in range(9)]:
            grid.append({'retention':round(retention,2),'reliability':round(reliability,2),'brier':score('M2',parameter_rows,reliability,retention)['brier']})
    grid.sort(key=lambda r:r['brier'])
    one=generate('M2',28001,n_sources=1)
    return {'kind':'constructed_model_recovery','n_per_generator':30,'events_per_series':120,'matrix':matrix,'series':all_series,
            'parameter_generator':{'retention':.8,'reliability':.75,'n':1200,'seed':27001},'parameter_grid_best':grid[:10],
            'one_source_control':{'M1':score('M1',one)['brier'],'M2':score('M2',one)['brier']}}

def percentile(values,q):
    values=sorted(values);position=(len(values)-1)*q;low=int(position);high=min(low+1,len(values)-1)
    return values[low]+(values[high]-values[low])*(position-low)

def protocol():
    one=[];two=[]
    for seed in range(1,201):
        sources=1 if seed<=100 else 2
        rows=generate('M2',seed,n=120,n_sources=sources)
        difference=score('M1',rows)['brier']-score('M2',rows)['brier']
        (one if sources==1 else two).append(difference)
    rng=random.Random(34001)
    boot=[statistics.fmean(rng.choices(two,k=len(two))) for _ in range(4000)]
    return {'kind':'constructed_protocol_run','planned_series':200,'events':120,'one_source_differences':one,'two_source_differences':two,
            'mean_paired_difference':statistics.fmean(two),'percentile_interval_95':[percentile(boot,.025),percentile(boot,.975)],
            'illustrative_relevance_threshold':.01,'bootstrap_unit':'whole independent paired sequence','bootstrap_seed':34001,
            'scope':'The interval describes this generator and procedure, not a population of human experiences.'}

def solve(a,b):
    a=[row[:]+[v] for row,v in zip(a,b)];n=len(b)
    for j in range(n):
        pivot=max(range(j,n),key=lambda i:abs(a[i][j]));a[j],a[pivot]=a[pivot],a[j]
        if abs(a[j][j])<1e-14:raise ValueError('Singular regression')
        scale=a[j][j];a[j]=[v/scale for v in a[j]]
        for i in range(n):
            if i!=j:
                scale=a[i][j];a[i]=[x-scale*y for x,y in zip(a[i],a[j])]
    return [row[-1] for row in a]

def fit_predict(train,test,columns):
    means=[statistics.fmean(row[col] for row in train) for col in columns]
    scales=[math.sqrt(statistics.fmean((row[col]-m)**2 for row in train)) or 1. for col,m in zip(columns,means)]
    def design(row):return [1.]+[(row[col]-m)/s for col,m,s in zip(columns,means,scales)]
    x=[design(row) for row in train];y=[row['target'] for row in train];p=len(columns)+1
    gram=[[sum(row[i]*row[j] for row in x)+(1e-6 if i==j and i>0 else 0.) for j in range(p)] for i in range(p)]
    rhs=[sum(row[i]*target for row,target in zip(x,y)) for i in range(p)]
    coefficients=solve(gram,rhs)
    return [sum(a*b for a,b in zip(design(row),coefficients)) for row in test]

def bio_analysis(csv_path=None):
    path=Path(csv_path) if csv_path else ROOT/'bio_features.csv'
    with path.open(encoding='utf-8-sig',newline='') as f:raw=list(csv.DictReader(f))
    rows=[]
    for item in raw:
        if item['eligible'].lower()!='true':continue
        rows.append({'experiment':item['experiment'],'organoid':item['organoid'],'batch':item['batch'],
                     'rate':math.log1p(float(item['mean_firing_rate_hz'])),'sttc':float(item['mean_absolute_sttc15']),'target':float(item['median_rl_top_decile'])})
    results={}
    for group in ['organoid','batch']:
        modes={name:[] for name in ['rate','rate_plus_sttc']};folds=[]
        for value in sorted({row[group] for row in rows}):
            train=[row for row in rows if row[group]!=value];test=[row for row in rows if row[group]==value]
            assert not ({r[group] for r in train}&{r[group] for r in test})
            record={'held_out':value,'n_train':len(train),'n_test':len(test),'scores':{}}
            for name,columns in [('rate',['rate']),('rate_plus_sttc',['rate','sttc'])]:
                predictions=fit_predict(train,test,columns)
                errors=[(p-r['target'])**2 for p,r in zip(predictions,test)]
                record['scores'][name]=statistics.fmean(errors);modes[name].extend(errors)
            folds.append(record)
        results[group]={'n_groups':len(folds),'folds':folds,'models':{name:{'mean_group_mse':statistics.fmean(f['scores'][name] for f in folds),'pooled_row_mse':statistics.fmean(errors)} for name,errors in modes.items()}}
    return {'kind':'real_data_exploratory_teaching_analysis','n_total_rows':len(raw),'n_eligible_rows':len(rows),'feature_file_sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'target':'median top_decile among finite rl runs within an experiment','ridge':1e-6,
            'primary_summary':'equal weight per held-out group; scaling fitted on training data only','validation':results,
            'scope':'Association in the provided feature table; no causal, prospective, consciousness or population claim.'}

def self_test():
    w=workspace()['modes']
    assert [(w[k]['recognition_correct'],w[k]['memory_correct']) for k in ['full','no_return','no_broadcast','neither']]==[(10,10),(7,7),(10,4),(7,4)]
    history=source_history();assert abs(history[-1]['M1']-127/148)<1e-12 and history[-1]['M2']==.5625
    h=habituation()['trace'];assert abs(h[5]['resource_response']-.32768)<1e-12 and h[5]['specific_response']==1.
    for sources in [1,2]:
        rows=generate('M2',123,n_sources=sources);assert rows==generate('M2',123,n_sources=sources)
        a=score('M2',rows,trace=True);assert a['predictions'][0]==.5
        corrupted=[dict(row,hidden_truth=1-row['observation']) for row in rows]
        assert a==score('M2',corrupted,trace=True)
        if sources==1:assert score('M1',rows)==score('M2',rows)
    m=mutual()['modes'];assert abs(m['mutual']['do_q_08']['p']-.6456563062257954)<1e-12
    assert m['feature_to_source_only']['do_q_08']['p']==.5
    assert m['source_to_feature_only']['do_p_08']['q']==.5
    assert all(abs(a-b)<1e-12 for a,b in zip(solve([[2.,0.],[0.,4.]],[6.,20.]),[3.,5.]))
    if (ROOT/'bio_features.csv').exists():
        result=bio_analysis();assert result['n_total_rows']==38 and result['n_eligible_rows']==29
    print('Проверки пройдены: разделение функций, история, порядок прогноза, скрытые метки, взаимные вмешательства, группировка данных.')

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--chapter',type=int,choices=[13,15,22,25,26,31,33,34])
    parser.add_argument('--json',type=Path)
    parser.add_argument('--self-test',action='store_true')
    args=parser.parse_args()
    if args.self_test:self_test();return
    if args.chapter is None:parser.error('Choose --chapter or --self-test')
    functions={13:workspace,15:world_action,22:habituation,25:source_history,26:mutual,31:bio_analysis,33:recovery,34:protocol}
    result=functions[args.chapter]()
    target=args.json or Path(f'chapter{args.chapter}_result.json')
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Глава {args.chapter}: сохранено {target.resolve()}')
    if args.chapter==31:
        for group,item in result['validation'].items():print(group,{name:round(value['mean_group_mse'],4) for name,value in item['models'].items()})
    elif args.chapter==33:print(json.dumps(result['matrix'],ensure_ascii=False))
    elif args.chapter==34:print(result['mean_paired_difference'],result['percentile_interval_95'])

if __name__=='__main__':main()
