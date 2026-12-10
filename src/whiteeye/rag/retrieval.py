"""심사 도우미 RAG의 검색기. 단어 검색(BM25), 임베딩 검색, 둘을 합친 하이브리드(RRF).
모든 검색기는 search(질문, k) -> [(조각 id, 점수), ...] 한 가지 형태다. 질문의 정답·모범 답안은 입력에 넣지 않는다.
"""
import json,math,re
from collections import Counter
from pathlib import Path
D=Path(__file__).resolve().parents[3]/'data/processed/rag'

def load(f):return [json.loads(s) for s in (D/f).read_text('utf8').splitlines() if s.strip()]

# 형태소 분석: 내용어(명사·동사·형용사 어근·외국어·숫자)만 남긴다
_kiwi=None
KEEP=('NN','NR','NP','VV','VA','XR','SL','SN','SH','MAG')
def tokenize(text,keep=KEEP):
    global _kiwi
    if _kiwi is None:
        from kiwipiepy import Kiwi
        _kiwi=Kiwi()
    return [t.form for t in _kiwi.tokenize(text) if t.tag.startswith(keep)]

class BM25:
    name='bm25'
    def __init__(self,chunks,k1=1.2,b=0.75,keep=KEEP):
        self.ids=[c['id'] for c in chunks];self.k1,self.b,self.keep=k1,b,keep
        self.docs=[Counter(tokenize(c['text'],keep)) for c in chunks]
        self.len=[sum(d.values()) for d in self.docs];self.avg=sum(self.len)/len(self.len)
        df=Counter(w for d in self.docs for w in d);N=len(self.docs)
        self.idf={w:math.log(1+(N-n+.5)/(n+.5)) for w,n in df.items()}
    def scores(self,q):
        qt=tokenize(q,self.keep);out=[]
        for d,l in zip(self.docs,self.len):
            s=0.
            for w in qt:
                f=d.get(w,0)
                if f:s+=self.idf[w]*f*(self.k1+1)/(f+self.k1*(1-self.b+self.b*l/self.avg))
            out.append(s)
        return out
    def search(self,q,k=10):
        s=self.scores(q);o=sorted(range(len(s)),key=lambda i:-s[i])[:k]
        return [(self.ids[i],s[i]) for i in o]

class Embed:
    """sentence-transformers 모델. e5 계열은 query:/passage: 접두어를 붙인다."""
    def __init__(self,chunks,model,prefix=('',''),revision=None):
        from sentence_transformers import SentenceTransformer
        self.name='emb:'+model.split('/')[-1];self.ids=[c['id'] for c in chunks];self.prefix=prefix
        self.m=SentenceTransformer(model,device='cpu',revision=revision)
        self.E=self.m.encode([prefix[1]+c['text'] for c in chunks],normalize_embeddings=True,batch_size=16,show_progress_bar=False)
    def search(self,q,k=10):
        v=self.m.encode([self.prefix[0]+q],normalize_embeddings=True)[0];s=self.E@v
        o=s.argsort()[::-1][:k];return [(self.ids[i],float(s[i])) for i in o]

class RRF:
    """순위만 합친다: 점수 = Σ 1/(c + 순위). 점수 단위가 다른 검색기를 섞을 때 쓴다."""
    def __init__(self,parts,c=60,depth=50):
        self.parts,self.c,self.depth=parts,c,depth;self.name='rrf('+'+'.join(p.name for p in parts)+')'
    def search(self,q,k=10):
        s=Counter()
        for p in self.parts:
            for r,(i,_) in enumerate(p.search(q,self.depth),1):s[i]+=1/(self.c+r)
        return s.most_common(k)

def evaluate(searcher,questions,ks=(1,3,5),depth=20):
    """정답이 여러 개면 하나만 찾아도 적중. MRR은 첫 정답의 순위로 계산(depth 밖이면 0)."""
    rows=[]
    for q in questions:
        got=[i for i,_ in searcher.search(q['question'],depth)]
        rank=next((r for r,i in enumerate(got,1) if i in q['gold']),None)
        rows.append(dict(id=q['id'],split=q['split'],rank=rank,top=got[:5],gold=q['gold']))
    n=len(rows);m={f'R@{k}':sum(1 for r in rows if r['rank'] and r['rank']<=k)/n for k in ks}
    m['MRR']=sum(1/r['rank'] for r in rows if r['rank'])/n;m['n']=n
    return m,rows
