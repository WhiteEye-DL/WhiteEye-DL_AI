"""S01 LLM 단독(검색 없음)을 채점한다.
LLM은 조각 id를 모르므로 (법령코드, 조) 단위로 답하게 했다. 그래서 조 단위로 채점하고,
같은 기준으로 비교하려고 검색 방식의 결과(search_<split>.jsonl 상위 5개)도 조 단위로 다시 센다.
조가 여러 조각으로 나뉜 경우(192개 중 22개) 조 단위 채점이 조각 단위보다 조금 후하다.
사용: python src/whiteeye/rag/eval_llm_only.py [--final]
입력: experiments/rag/s01_<split>_raw.json (하위 에이전트 출력), s01_<split>_meta.json (generator 기록)
결과: experiments/rag/s01_<split>.md, s01_<split>.jsonl
"""
import sys,json
from pathlib import Path
from retrieval import load
R=Path(__file__).resolve().parents[3]/'experiments/rag'
SPLIT='final' if '--final' in sys.argv else 'dev'
L={x['id']:x for x in load('laws.jsonl')};Q=[q for q in load('test_questions.jsonl') if q['split']==SPLIT]
art=lambda i:(i.split('-')[0],L[i]['article'])
raw=json.loads((R/f's01_{SPLIT}_raw.json').read_text('utf8'));meta=json.loads((R/f's01_{SPLIT}_meta.json').read_text('utf8'))
known={art(i) for i in L}
def score(lists):
    """lists: {질문 id: [(법령코드, 조), ...]} → 지표와 질문별 순위"""
    rows=[]
    for q in Q:
        gold={art(g) for g in q['gold']};got=[]
        for a in map(tuple,lists.get(q['id'],[])):
            if a not in got:got.append(a)
        rank=next((r for r,a in enumerate(got[:5],1) if a in gold),None)
        rows.append(dict(id=q['id'],rank=rank,got=[list(a) for a in got[:5]],unknown=[list(a) for a in got[:5] if a not in known]))
    n=len(rows);m={f'R@{k}':sum(1 for r in rows if r['rank'] and r['rank']<=k) for k in(1,3,5)}
    m['MRR@5']=sum(1/r['rank'] for r in rows if r['rank'])/n;m['n']=n;return m,rows
res={};allrows={}
res['S01 LLM 단독'],allrows['S01']=score(raw)
S=[json.loads(s) for s in (R/f'search_{SPLIT}.jsonl').read_text('utf8').splitlines() if s.strip()]
for meth in dict.fromkeys(r['method'] for r in S):
    res[meth],_=score({r['id']:[art(i) for i in r['top']] for r in S if r['method']==meth})
u=sum(len(r['unknown']) for r in allrows['S01']);tot=sum(len(r['got']) for r in allrows['S01'])
md=[f'# S01 LLM 단독 vs 검색 ({SPLIT} 질문 {len(Q)}개, 조 단위 채점)','',
f"- generator: {json.dumps(meta,ensure_ascii=False)}",
'- LLM에는 질문과 법령 4개의 이름만 주고 조문은 주지 않았다. 하위 에이전트 결과는 개발 시험용이며 서비스 LLM 성능이 아니다',
'- **적중 정의(조 단위): 정답 조각이 속한 조 중 하나라도 상위 k개 안에 있으면 적중.** 검색 방식도 상위 5개 조각을 조 단위로 바꿔 같은 기준으로 셌다',
'- dev와 final은 정답 조각 5개를 함께 쓴다. final 결과는 처음 보는 질문 문장에 대한 성능이며, 처음 보는 조항에 대한 성능은 아니다',
f'- LLM이 낸 조항 {tot}개 중 지식베이스에 없는 조항(없는 조·삭제·카지노 조항 등) {u}개','',
'| 방식 | R@1 | R@3 | R@5 | MRR@5 |','|---|---:|---:|---:|---:|']
md+=[f"| {k} | {v['R@1']}/{v['n']} | {v['R@3']}/{v['n']} | {v['R@5']}/{v['n']} | {v['MRR@5']:.3f} |" for k,v in res.items()]
md+=['','## S01 질문별','','| 질문 | 순위 | LLM이 낸 조항 | 정답 조 |','|---|---:|---|---|']
for q,r in zip(Q,allrows['S01']):
    md.append(f"| {q['id']} | {r['rank'] or '-'} | {', '.join(f'{a} {b}' for a,b in r['got'])} | {', '.join(sorted({' '.join(art(g)) for g in q['gold']}))} |")
(R/f's01_{SPLIT}.md').write_text('\n'.join(md)+'\n','utf8')
(R/f's01_{SPLIT}.jsonl').write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in allrows['S01'])+'\n','utf8')
print('\n'.join(md[:len(res)+8]))
