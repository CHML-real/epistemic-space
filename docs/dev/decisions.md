# 결정 기록

형식: 날짜 — 결정 — 이유

- 2026-12-12 — 배포명 epistemic-space, import 이름 epispace — PyPI에 eps가 이미 있음.
- 2026-12-12 — 필수 의존성은 numpy만 — Fisher–Rao·VI가 닫힌식이라 외부 패키지가 필요 없음. geomstats 2.8은 numpy 2.5에서 import 실패(numpy.trapz 삭제).
- 2026-12-12 — VI는 자체 구현, clusim은 테스트 교차검증용 선택 의존성 — 의존성 최소화. 값은 clusim과 상대오차 1e-6 이내로 일치 확인.
- 2026-12-12 — Partition 라벨은 첫 등장 순서로 정규화 — 같은 분할이 같은 객체로 비교되게 하고, 묶음 번호에 따라 결과가 바뀌지 않게 함. leapsim E6에서 번호 순서 의존 결함을 발견해 "이득 최대 묶음 분할"로 수정.
- 2026-12-12 — meet/join을 정확한 격자 연산으로 구현 — 4원자 분할 15개 전부에서 최대하계·최소상계임을 테스트로 확인.
- 2026-12-12 — 라이선스 MIT — tbg·ecp·sna·flowdiv와 맞춤.
- 2026-12-12 — 레포 CHML-real/epistemic-space, 처음엔 비공개 — flowdiv와 같은 절차.
