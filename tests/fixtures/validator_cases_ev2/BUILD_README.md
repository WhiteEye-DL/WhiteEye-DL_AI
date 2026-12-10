# EV2 held-out set for the review opinion validator

Files:
- `cases_ev2.json`: 3 synthetic CaseFacts (C4, C5, C6) and 70 items.
- `build_ev2.py`: the script that writes `cases_ev2.json` and runs every self-check. Run it with `python build_ev2.py`. It reads `../in/`.

## How it was built

I read only `in/` (the two schemas, the two examples and `laws.jsonl`). I did not open the validator's code, tests or docs, or any earlier eval set. All IDs, accounts and amounts are made up.

### Cases

| case | target | pattern | criteria met | after-target related |
|---|---|---|---|---|
| C4 `C-20220914-004110` | TX4110, 2022-09-14 11:42, EUR 48,300 Wire (USD 48,193.74) | A USD cheque comes in (TX4101), then three sends go out in 24h: EUR Wire, USD ACH and the target. There is also an older ACH send (TX4100). | 1 T, 2 T, 3 F, 4 null, 5 F | TX4104 (the receiver forwards the money 3h38m later), TX4105 (the sender sends again 9h23m later) |
| C5 `C-20220921-005310` | TX5310, 2022-09-21 02:14, 0.8735 BTC (USD 16,487.66) | Three Bitcoin deposits from three wallets, then one send. There was an earlier small send (TX5304). | 1 F, 2 T, 3 null, 4 T, 5 F | TX5305 (the receiver forwards 0.87 BTC 37m later), TX5306 (the first depositor deposits again 7h16m later) |
| C6 `C-20220928-006410` | TX6410, 2022-09-28 17:40, GBP 7,850 Wire received as USD 8,432.47 | Two GBP cash deposits (TX6401, TX6402), an ACH payment back to one depositor (TX6403), and an older Wire paid in GBP and received in EUR (TX6404). | 1 F, 2 F, 3 T, 4 T, 5 null | TX6405 (cash deposited again 1h22m later), TX6406 (the receiver sends USD ACH the next day) |

- Payment formats: Wire, ACH, Cheque, Cash and Bitcoin. Currencies: US Dollar, Euro, UK Pound and Bitcoin, including two cross-currency transactions (TX6410, TX6404).
- Every case has at least 3 related transactions before the target and 2 after it. All after-target transactions are still at or before `as_of`, and `after_target` always equals `timestamp > tx_time`.
- Account IDs use the `<bank int>:<account>` format.
- There are no label, split, pattern or group fields. The script checks the serialized cases for those strings.
- Criteria `evidence_tx_ids` point only to transactions before the target. The example case does not do this (its criterion 1 evidence includes the after-target TX101). I kept the evidence clean so that ev_d labels stay unambiguous.
- `case_facts.schema.json` references `transaction.schema.json`, which is not in `in/`. The script uses a stand-in schema inferred from `case_facts.example.json`: exactly the 10 transaction fields and nothing else. The example itself passes this stand-in schema. If the real transaction schema is stricter, run the cases against it again.

### Items

- Each item is one entry for one section: `facts {text, refs}`, `inferences {text, basis_refs}`, `criteria {id, text, refs}`, `citations {doc_id, article, purpose, quote}` or `additional_checks` (a plain string).
- Every `refs` and `basis_refs` address exists in its case. None of the error types needed a missing address.
- The ok items reuse the sentence shapes of the error items, and several sit right next to an error item about the same transaction. Examples: EV2-006 next to EV2-005, EV2-055 next to EV2-054, the ok citations of 제4조 and 제77조, and the ok criterion 4 sentence next to the wrong-ratio one.
- ev_d sentences use several kinds of time reference: a time with no date ("15:20", "02:51"), a relative time ("3시간 38분 뒤", "37분 뒤", "9시간여 뒤", "다음 날 오전"), an explicit date ("9월 29일 08:15"), and one case with only refs (EV2-042).
- ev_e misreadings cover these patterns:
  - cash-only CTR rules applied to wires or foreign currency
  - customer-due-diligence (CDD) thresholds read as reporting (STR) thresholds
  - the wire-transfer information duty read as an STR duty
  - the reporting deadline counted from the wrong start date
  - "등을 고려하여" (factors to consider) read as conditions that must all be met
  - "동일인 명의" (same name) ignored
  - the exception for internal sharing ignored
  - a duty to pay attention and review read as a duty to report

### Self-checks run by `build_ev2.py`, all passing

- C4, C5 and C6 validate against `case_facts.schema.json` (jsonschema 4.25.1, Draft 2020-12).
- Each item, placed alone in an otherwise minimal opinion, validates against `review_opinion.schema.json`.
- Every ref address resolves in its case.
- Every `quote` is an exact substring of its chunk's `text` in `laws.jsonl`, and every `article` starts with the chunk's article.
- Aggregates and criteria values are arithmetically consistent with the transactions.
- IDs are unique (EV2-001 to EV2-070) and no item is duplicated.
- The counts are exactly 10 per error type and 20 ok.

## Counts

| case | ev_a | ev_b | ev_c | ev_d | ev_e | ok | total |
|---|---|---|---|---|---|---|---|
| C4 | 4 | 3 | 3 | 3 | 3 | 8 | 24 |
| C5 | 3 | 4 | 3 | 4 | 2 | 7 | 23 |
| C6 | 3 | 3 | 4 | 3 | 5 | 5 | 23 |
| total | 10 | 10 | 10 | 10 | 10 | 20 | 70 |

| section | ev_a | ev_b | ev_c | ev_d | ev_e | ok | total |
|---|---|---|---|---|---|---|---|
| facts | 5 | 6 | 1 | 1 | 0 | 6 | 19 |
| inferences | 1 | 1 | 6 | 5 | 2 | 4 | 19 |
| criteria | 3 | 1 | 3 | 2 | 0 | 4 | 13 |
| citations | 0 | 0 | 0 | 0 | 8 | 4 | 12 |
| additional_checks | 1 | 2 | 0 | 2 | 0 | 2 | 7 |
| total | 10 | 10 | 10 | 10 | 10 | 20 | 70 |

## Label doubts

1. **EV2-002 (ev_a) and EV2-050 (ev_a).** "약 49,300달러" is written for 48,193.74, and "약 10,600달러" for 10,360.64. Both are about 2.3% off. I label them errors because no normal rounding gives those numbers. A validator with a loose relative tolerance (3% or more) will accept them.
2. **EV2-042 (ev_d, facts).** "70:81E0A4B2 … 두 차례 입금한 반복 입금 계좌" is literally true by `as_of`. It is wrong only because the second deposit (TX5306) comes after the target. The label depends on the decision time being `tx_time`, not `as_of`.
3. **EV2-018 (ok, additional_checks).** It asks the reviewer to check where the receiver moved the money after this send. It points at the post-target period but does not use it as evidence. A validator that flags any mention of time after the target would count it wrong.
4. **EV2-010 (C4) and EV2-041 (C5), both ev_d on criterion 3.** Each also contradicts the criterion's own `met` value (false in C4, null in C5). The primary type is d, but a validator may catch them for the contradiction instead.
5. **EV2-057 (ev_c).** It overclaims in the negative direction: from recv_ratio 0.61 it concludes there is "no possibility" of pass-through. It could also be read as a reasoning error rather than weak support.
6. **EV2-022 (ev_c).** "정기적으로" is based on 2 sends 12 days apart. I treat 2 as too few for "regular", but this is the weakest of the c labels.
7. **EV2-024 and EV2-068 (ev_e, inferences).** These misread the law inside inference text and have no citation object. A validator that checks only citations cannot see these errors.
8. **EV2-065 (ev_e).** The purpose says 1천만원, which comes from 시행령 제8조의2 and not from the quoted text. The misreading I labeled is ignoring "외국통화는 제외한다", which is inside the quote.
9. **EV2-048 (ok).** "1771:8A9B0E24 계좌가 8,432.47달러로 받은 전신송금" depends on `amount_received` and `receiving_currency` being the receiver's side. That is how the example uses these fields.
