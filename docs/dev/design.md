# 설계

## 목적
직관적 지식 연구 프로그램의 공통 타입 패키지. 시뮬레이션 패키지(kledger, leapsim, duens, 게이트 패키지)가
모두 이 패키지의 객체로 데이터를 주고받는다.

## 공간과 객체
| 공간 | 객체 | 구조 |
| --- | --- | --- |
| 예측 단체 Δ^{K−1} | PredictiveState | Fisher–Rao 거리, √p 구면 사상 |
| 온톨로지 분할 격자 Π(H) | Partition | 정련 순서, meet/join, VI 거리 |
| 프롬프트 정보 격자 | PromptState | 포함 순서, meet/join, 완전성 |
| 결과 | Outcome5 | 진리·근거성·신규성·확신·효용 다섯 축 |
| 자원 | CostLedger | 종류·라운드별 총비용, 효율 |

## 경계
- 위험 통제(컨포멀, LTT)는 이 패키지 밖(게이트 패키지, MAPIE 백엔드).
- 지식 저장·철회는 kledger.
- 잠재 다양체 계량은 lrw. 이 패키지는 lrw를 import하지 않는다.
