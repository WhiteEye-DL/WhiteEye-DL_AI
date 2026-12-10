"""보조 지표 all-gold@5: 정답 조각이 2개 이상인 질문에서 정답을 모두 상위 5개 안에 찾았는지 센다.
주 지표(R@k)는 정답 하나만 찾아도 적중이라, 두 조항을 함께 인용해야 하는 생성 단계의 상한을 보려고 따로 잰다.
검색을 다시 돌리지 않고 eval_search.py가 남긴 search_<split>.jsonl(질문별 상위 5개)만 읽는다.
사용: python src/whiteeye/rag/eval_all_gold.py
결과: experiments/rag/all_gold.md
"""
import json
from pathlib import Path
R=Path(__file__).resolve().parents[3]/'experiments/rag'
md=['# 보조 지표 all-gold@5 (정답 조각 2개 이상인 질문)','',
'- 정답 조각을 **모두** 상위 5개 안에 찾으면 적중. 주 지표 R@5(하나만 찾아도 적중)와 함께 본다',
'- `search_<split>.jsonl`의 상위 5개로 계산(검색 재실행 없음). 질문이 dev 2개 · final 4개뿐이라 비율로 일반화하지 않는다','']
for split in('dev','final'):
    rows=[json.loads(s) for s in (R/f'search_{split}.jsonl').read_text('utf8').splitlines() if s.strip()]
    multi=sorted({r['id'] for r in rows if len(r['gold'])>1})
    meths=list(dict.fromkeys(r['method'] for r in rows))
    md+=[f'## {split} (해당 질문 {len(multi)}개: {", ".join(multi) or "없음"})','']
    if not multi:md+=['해당 질문 없음','']; continue
    md+=['| 방식 | all-gold@5 | R@5(하나라도) | '+' | '.join(multi)+' |','|---|---:|---:|'+'---|'*len(multi)]
    for m in meths:
        sub={r['id']:r for r in rows if r['method']==m and r['id'] in multi}
        cell=lambda r:f"{sum(g in r['top'] for g in r['gold'])}/{len(r['gold'])}"
        allg=sum(all(g in r['top'] for g in r['gold']) for r in sub.values())
        anyg=sum(any(g in r['top'] for g in r['gold']) for r in sub.values())
        md.append(f"| {m} | {allg}/{len(multi)} | {anyg}/{len(multi)} | "+' | '.join(cell(sub[q]) for q in multi)+' |')
    md.append('')
md.append('칸의 a/b = 정답 조각 b개 중 상위 5개 안에 찾은 수')
(R/'all_gold.md').write_text('\n'.join(md)+'\n','utf8');print('\n'.join(md))
