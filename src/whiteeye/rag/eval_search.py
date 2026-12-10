"""검색 방식별 Recall@1/3/5·MRR을 재고 질문별 결과를 남긴다.
사용: python src/whiteeye/rag/eval_search.py            → dev 질문으로 평가 (설정 고르기용)
      python src/whiteeye/rag/eval_search.py --final    → final 질문으로 평가. 방식·설정을 고정한 뒤 한 번만 쓴다
결과: experiments/rag/search_<dev|final>.md, search_<dev|final>.jsonl
"""
import sys,json,hashlib,datetime
from pathlib import Path
from retrieval import load,BM25,Embed,RRF,evaluate,D
R=Path(__file__).resolve().parents[3]/'experiments/rag';R.mkdir(parents=True,exist_ok=True)
SPLIT='final' if '--final' in sys.argv else 'dev'
h=lambda f:hashlib.sha256((D/f).read_bytes()).hexdigest()[:12]
L=load('laws.jsonl');Q=[q for q in load('test_questions.jsonl') if q['split']==SPLIT]
# 고정 설정 (dev에서 고름, 바꾸면 이유를 결과 파일에 남긴다)
bm=BM25(L,k1=1.2,b=0.75)
bge=Embed(L,'BAAI/bge-m3',revision='5617a9f61b028005a4858fdac845db406aefb181')
e5=Embed(L,'intfloat/multilingual-e5-base',prefix=('query: ','passage: '),revision='d128750597153bb5987e10b1c3493a34e5a4502a')
M=[bm,bge,e5,RRF([bm,bge],c=60,depth=50),RRF([bm,e5],c=60,depth=50)]  # 설정 기록: experiments/rag/search_config.md
res={};rows=[]
for s in M:
    m,r=evaluate(s,Q);res[s.name]=m
    rows+=[dict(method=s.name,**x) for x in r]
name=lambda i:next(f"{x['law']} {x['article']}" for x in L if x['id']==i)
md=[f'# 검색 평가 ({SPLIT} 질문 {len(Q)}개)','',
f'- 날짜 {datetime.date.today()}, laws-{h("laws.jsonl")}, questions-{h("test_questions.jsonl")}',
'- **적중 정의: 정답 조각 중 하나라도 상위 k개 안에 있으면 적중.** MRR은 첫 정답 조각의 순위로 계산(20위 밖이면 0). 질문의 정답·모범 답안은 검색 입력에 넣지 않음',
'- 설정은 `search_config.md`에 고정. dev와 final은 정답 조각 5개를 함께 쓴다. final 결과는 처음 보는 질문 문장에 대한 성능이며, 처음 보는 조항에 대한 성능은 아니다',
f'- 질문 1개 = {1/len(Q):.1%}p. 질문 수가 적어 1~2개 차이는 단정하지 않는다','',
'| 방식 | R@1 (적중) | R@3 (적중) | R@5 (적중) | MRR |','|---|---:|---:|---:|---:|']
md+=[f"| {k} | {v['R@1']:.2f} ({round(v['R@1']*v['n'])}) | {v['R@3']:.2f} ({round(v['R@3']*v['n'])}) | {v['R@5']:.2f} ({round(v['R@5']*v['n'])}) | {v['MRR']:.3f} |" for k,v in res.items()]
md+=['','## 질문별 첫 정답 순위 (- = 20위 밖)','','| 질문 | '+' | '.join(res)+' |','|---|'+'---:|'*len(res)]
for q in Q:
    md.append(f"| {q['id']} {q['question'][:30]} | "+' | '.join(str(next(r['rank'] for r in rows if r['method']==k and r['id']==q['id']) or '-') for k in res)+' |')
md+=['','## 상위 5개 안에서 모든 방식이 놓친 질문','']
for q in Q:
    if all((next(r['rank'] for r in rows if r['method']==k and r['id']==q['id']) or 99)>5 for k in res):
        top=next(r['top'] for r in rows if r['method']==M[3].name and r['id']==q['id'])
        md.append(f"- {q['id']} {q['question']} / 정답 {', '.join(map(name,q['gold']))} / {M[3].name} 1위 {name(top[0])}")
(R/f'search_{SPLIT}.md').write_text('\n'.join(md)+'\n','utf8')
(R/f'search_{SPLIT}.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n','utf8')
print('\n'.join(md[:len(res)+8]))
