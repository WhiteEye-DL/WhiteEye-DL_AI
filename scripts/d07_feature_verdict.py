"""d07_feature_check.json → 44개 특성 판정표(Markdown). 판정 기준은 표 아래 '판정 규칙'에 적는다."""
import json
import sys

KEEP, FIX, DROP, CHECK = "유지 권장", "계산 방식 수정 필요", "중복 또는 제거 검토", "추가 검증 필요"


def verdict(n, f):
    if n.endswith("_count_prior") and not n.startswith("pair") and not n.startswith("reverse"):
        return DROP, "점검 범위(9/1~6)에서는 `_count_10080m`과 같은 값(Spearman 1.0). 정의상 같은 구간은 9/7까지이고 9/8부터는 7일 창이 실제 고정 창이 되어 값이 달라짐 → 학습에서는 중복이나 Val 9/8에서 갈라지므로 남길 열을 다시 정함(재생성 전 코드 기준 판정, 데이터 재생성 후 재확인 필요)"
    if n.endswith("_count_10080m"):
        return FIX, "9/7까지는 창 시작이 데이터 시작(9/1) 앞이라 누적과 같아 9/2→9/6 평균이 계속 커짐(9/2 행은 하루치뿐). 9/8부터는 실제 7일 고정 창이 되어 학습과 분포가 달라질 수 있음 → 관측 일수로 나누거나 24h 창만 사용(재생성 전 코드 기준 판정, 데이터 재생성 후 재확인 필요)"
    if n in ("dst_out_count_60m", "src_in_count_60m"):
        return DROP, f"0 비율 {f['zero_share_train_pct']}%, 단변량 신호 거의 없음"
    if n.endswith("_count_60m") or n.endswith("_count_1440m"):
        return KEEP, "고정 창이라 날짜에 따른 누적 효과 없음(날짜별 거래량 차이에 따른 변동만 있음)"
    if n.endswith("_gap_minutes"):
        return FIX, "이력이 없으면 0 → '방금 거래함'과 같은 쪽으로 들어감. 실제 양성은 간격이 긴 쪽. 이력 없음은 큰 값(관측 길이)으로 채우고 유무 열과 함께"
    if n.endswith("_has_history") and n != "pair_has_history":
        return CHECK, "9/2에만 0이 많고 9/5 이후 거의 1(관측 첫날 효과). Val에서는 거의 상수 → 간격 수정 뒤 필요성 확인"
    if n.endswith("unique_counterparties_prior"):
        return FIX, "누적 값이라 날짜에 따라 커짐. 같은 창(24h·7일 정규화) 기준으로 계산 권장"
    if n.endswith("same_currency_24h_count"):
        return DROP, "같은 방향 `_count_1440m`과 상관 0.98 이상(통화가 섞인 거래가 드묾)"
    if n.endswith("same_currency_24h_mean"):
        return DROP, "같은 열의 합계와 상관 0.91~0.997. 합계와 개수가 있으면 중복"
    if n.endswith("same_currency_24h_sum"):
        return FIX, "통화 원래 단위 합계를 한 열로 표준화 → 엔·루피와 달러 크기가 섞임. USD 환산 금액(공통 패키지 `amount_*_usd`)으로 합산"
    if n == "pair_has_history":
        return KEEP, "가장 강한 신호(학습 양성 97.7%가 처음 거래하는 계좌 쌍). 단 9/2는 이력이 짧아 첫 거래로 보이는 비율이 높음"
    if n == "pair_count_prior":
        return CHECK, "신호는 강하나 누적 값이라 9/2→9/6 +1.57 SD 이동. 7일 창 등으로 바꿔 비교"
    if n == "pair_gap_minutes":
        return FIX, "간격 열과 같은 문제(이력 없음 = 0)"
    if n == "reverse_pair_count_prior":
        return CHECK, "0 비율 97.9%, 단변량 신호 약함. 순환(CYCLE) 패턴용으로 후속 실험에서 확인"
    return CHECK, ""


def main():
    R = json.load(open(sys.argv[1], encoding="utf-8"))
    rows, counts = [], {}
    for f in R["features"]:
        v, why = verdict(f["name"], f)
        counts[v] = counts.get(v, 0) + 1
        d = f["mean_log1p_by_day"]
        rows.append(f"| {f['group']} | `{f['name']}` | {f['zero_share_train_pct']} | {f['auc_abs']} ({f['auc_dir']}) | "
                    f"{f['median_raw_pos']:g} / {f['median_raw_neg']:g} | {d['1']} → {d['5']} ({f['day5_minus_day1_in_train_sd']:+}) | **{v}** | {why} |")
    out = ["# D07 추가 특성 44개 판정표", "",
           f"계산: 전종문 `d07_features.py` 원본을 그대로 import 해 공통 Parquet(day 0~5)으로 다시 계산. 학습 = 9/2~5 (1,651,911건, 양성 1,677). Val·Test 미사용.", "",
           "판정 수: " + " · ".join(f"{k} {v}" for k, v in counts.items()), "",
           "| 묶음 | 특성 | 학습 0 비율(%) | 단변량 AUC(방향) | 원값 중앙값 양성/음성 | 날짜별 평균 log1p 9/2→9/6 (학습 SD 단위 이동) | 판정 | 이유 |",
           "|---|---|---:|---|---|---|---|---|", *rows, "",
           "## 판정 규칙", "",
           "- 단변량 AUC는 한 열만 보고 순서를 매겼을 때의 값(0.5 = 신호 없음). 상호작용 효과는 반영하지 못하므로 '제거'는 중복(상관 ≥ 0.9)이나 거의 상수인 경우에만 권장했다.",
           "- 날짜 이동은 9/2와 9/6 평균 차이를 학습 표준편차로 나눈 값. 고정 창이 아닌 누적 열은 데이터가 9/1부터 시작해 뒤 날짜일수록 이력이 길어지므로 Val(9/7~8)에서 학습보다 더 큰 값이 나온다.",
           "- 상관이 높은 쌍(|Spearman| ≥ 0.9, 표본: 학습 양성 1,677 + 음성 100,000). `*_count_prior` ~ `*_count_10080m` 1.0은 9/7까지만 성립(9/8부터 다름):", "",
           *[f"  - `{p['a']}` ~ `{p['b']}`: {p['spearman']}" for p in R["high_corr_pairs_abs_ge_0.9"]], ""]
    open(sys.argv[2], "w", encoding="utf-8").write("\n".join(out))
    print(counts)


if __name__ == "__main__":
    main()
