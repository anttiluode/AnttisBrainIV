"""Recompute all summary numbers from per-pair files with the standard library."""
import json, random
from statistics import mean
from pathlib import Path
base=Path(__file__).parent

def probe_table():
    data=json.loads((base/'scores.json').read_text())
    for i in data['layers']:
        rows=[r['scores'][str(i)] for r in data['runs']]
        print('Block',i,'      list      transfer    list-pair   transfer-pair')
        for k in rows[0]:
            nums=[100*mean(mean(r[k][metric][fmt]) for r in rows)
                  for metric in ['accuracy','paired'] for fmt in [0,1]]
            print(f'{k:<16}',*(f'{n:8.2f}' for n in nums))

def interval(diff):
    rng=random.Random(222)
    by_pair=[mean(diff[k:k+4]) for k in range(0,len(diff),4)]
    values=sorted(mean(rng.choices(by_pair,k=len(by_pair))) for _ in range(5000))
    return values[125],values[4874]

def causal_table():
    for k,table in json.loads((base/'causal.json').read_text())['scores'].items():
        print(k,'      raw%   paired%  signed logit  change    95% pair bootstrap')
        def signed(z):return [v*(-1 if i%2 else 1) for i,v in enumerate(z)]
        for label,z in table.items():
            raw=mean(x>0 for x in signed(z))
            paired=mean(signed(z)[i]+signed(z)[i^3]>0 for i in range(len(z)))
            diff=[x-y for x,y in zip(signed(z),signed(table['base']))]
            lo,hi=interval(diff)
            print(f'{label:<16} {100*raw:6.2f} {100*paired:6.2f} {mean(signed(z)):8.4f} {mean(diff):+8.4f} [{lo:+.4f}, {hi:+.4f}]')
if __name__=='__main__':
    probe_table()
    causal_table()

def calibration_table():
    data=json.loads((base/'calibration.json').read_text())
    print('Block 22      original   recalibrated    by split')
    for k in next(iter(data.values()))['scores']:
        rates=[]
        for run in data.values():
            scores=run['scores'][k]
            rates.append([100*mean((v-b)*(1-2*(i%2))>0 for i,v in enumerate(scores[32:]))
                          for b in (0,mean(scores[:32]))])
        print(f'{k:<16}',*(f'{mean(r):7.2f}' for r in zip(*rates)),rates)
if __name__=='__main__':calibration_table()
