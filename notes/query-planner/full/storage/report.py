import pandas as pd
x = pd.read_csv('base.csv').merge(pd.read_csv('test.csv'), on=['kind','n','p','t','w'],suffixes=['_a','_b'],validate='1:1')
print(len(x),'comparisons, different bytes', (x.digest_a!=x.digest_b).sum())
x['ratio']=x.median_ms_b/x.median_ms_a
x['base']=x.bytes_a/2**20
x['test']=x.bytes_b/2**20
print(x.groupby(['kind','t'])['ratio'].median())
print(x.query("kind!='factor' and w==1")[['kind','n','p','t','base','test','median_ms_a','median_ms_b','ratio']].round(3).to_string(index=False))
