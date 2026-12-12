# 공식

- Fisher–Rao: d_FR(p,q) = 2·arccos(Σ√(p_y q_y)), 범위 [0, π]. √p는 단위구면 위의 점.
- Hellinger: H(p,q) = √(1 − BC(p,q)), BC = Σ√(p_y q_y).
- 도약 연산자: T_τ(p) = p^{1/τ} / Z. τ가 커질수록 엔트로피가 줄지 않는다.
- VI(a,b) = H(a) + H(b) − 2·I(a;b), nats. clusim은 bits(÷ ln 2).
- NMI = I / √(H(a)H(b)).
- 프롬프트 완전성: C = (H(Y) − H(Y|x_obs)) / (H(Y) − H(Y|c_full)), [0,1]로 자름. 분모가 0이면 1.
- 효율 = 검증된 신규 지식 / 총비용. 순효율 = (검증된 신규 − 벌점 × 거짓 수용) / 총비용.
