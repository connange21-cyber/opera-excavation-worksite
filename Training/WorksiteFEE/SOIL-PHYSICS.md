# FEE 지반 파괴와 버킷 반력

FEE 환경의 1~3단계는 단단한 평면에서 주행·회전하며 관절 토크와 날 하중을 관측한다. 굴착·성토(4A·4B)에서는 날이 지나가는 위치의 흙 깊이와 강도로 **파괴에 필요한 수평 절삭력**을 계산한다. **버킷 전체 지반 수직반력**은 별도 접촉 센서로 읽는다. 두 값 모두 N 단위지만, 방향과 측정 대상이 다르므로 땅을 누를 때의 힘을 확인하려면 수직반력을 봐야 한다. [Isaac 환경](../../Experiments/WorksiteFEE/world.py) · [Unity 지반](../../Assets/Scripts/Worksite/WorksiteFeeSoil.cs)

## 어떤 값을 바꾸나

| 변수 | 기본값 | 의미 |
|---|---:|---|
| `blade_width_m` | 0.70 m | FEE 계산에 쓰는 전체 날 폭 |
| `rake_deg`, `interface_friction_deg` | 65°, 12° | 수평 지면에 대한 대표 날 각도 α, 날과 흙 사이 마찰각 δ |
| `density_kg_m3`, `gravity_m_s2`, `surcharge_pa` | 1,600 kg/m³, 9.81 m/s², 0 Pa | 흙 밀도 ρ, FEE 중력 가속도 g, 지표 상재압 q |
| `cohesion_pa`, `friction_deg` | 아래 프로필 참조 | 점착력 c(Pa), 흙 내부마찰각 φ(°). Unity 수동 입력의 c 단위는 kPa |
| `tangential_stiffness_n_m` | 200,000 N/m | 날 진행 방향 탄성 전단 강성 kₜ |
| `normal_stiffness_n_m` | 60,000 N/m | 날 수직 지지 강성 kₙ, 평지 접촉하중을 눌림 깊이로 환산할 때도 사용 |
| `normal_damping_ns_m`, `max_indent_force_n` | 400 N·s/m, 45,000 N | Isaac의 모형 수직 지지력에 적용하는 감쇠와 상한. 버킷 전체가 강체 바닥에서 받는 수직반력은 이 상한을 초과할 수 있음 |

Isaac 4A·4B의 기본 학습 프로필은 **c = 0 Pa, φ = 0°**이다. 흙더미 높이는 에피소드별로 0.70~1.40 m 범위에서 추첨한다. 높이 범위의 두 값을 같게 두면 고정된다. 공통 설정에는 비교 실험용 `loose`(500~2,000 Pa, 22~30°), `firm`(45,000~80,000 Pa, 32~39°)이 있다. 시드와 재료 회차로 프로필과 c, φ를 재현할 수 있다. 사용한 설정은 실행 폴더의 `fee-settings.json`에 저장된다. Unity는 같은 프로필로 재료를 추첨할 수 있으며, Isaac의 무작위 흙더미 높이는 Isaac 학습용 설정이다. [학습 프로필](soil-training.json) · [공통 설정](../../Assets/Resources/WorksiteFEE/settings.json) · [설정 병합과 추첨](../../Experiments/WorksiteFEE/fee_model.py)

## 1. FEE로 파괴에 필요한 힘 계산

두 엔진은 넓은 날이 수평으로 전진하는 2차원 파괴 쐐기를 가정한다. 날 부착력은 0이고, 대표 날 각도는 설정값을 사용한다. 한 지점에서 날 위의 흙 깊이를 d(m), 날 폭을 b(m)라고 하면 다음과 같다.

$$
R = b\left(\rho g d^2 N_\gamma + c d N_c + q d N_q\right),\qquad
F_{\mathrm{cut}} = R\sin(\alpha+\delta).
$$

`R`은 파괴 시 합력(N), `F_cut`은 그 수평 저항 크기(N)다. 코드는 후보 미끄럼면 각 β를 1°부터 89°까지 1° 간격으로 검사한다. 아래 식에서 분모 D가 양수인 후보 중 Nγ가 가장 작은 β를 선택하여 같은 β의 Nc, Nq를 쓴다.

$$
\begin{aligned}
D &= \cos(\alpha+\delta) + \sin(\alpha+\delta)\cot(\beta+\varphi),\\
N_\gamma &= \frac{\cot\alpha + \cot\beta}{2D},\quad
N_c = \frac{1+\cot\beta\,\cot(\beta+\varphi)}{D},\quad N_q=2N_\gamma .
\end{aligned}
$$

예를 들어 날 전체가 **0.20 m** 깊이에 있고 폭·밀도·각도가 기본값이면 다음과 같다. 재료 회차 0, 시드 42로 각 프로필을 지정해 저장소의 스칼라 식에서 계산했다. 0/0 지반에서도 흙의 자중 항 ρgd²Nγ가 남는다. [Isaac FEE 계산](../../Experiments/WorksiteFEE/fee_model.py) · [Unity의 같은 쐐기 계수와 수평 한계](../../Assets/Scripts/Worksite/WorksiteFeeSoil.cs)

| 프로필 | c (kPa) | φ | 파괴 합력 R | 필요 수평력 F_cut |
|---|---:|---:|---:|---:|
| 학습 기본 | 0 | 0° | 226 N | 221 N |
| loose | 1.879 | 22.599° | 1,088 N | 1,060 N |
| firm | 77.178 | 32.524° | 28,291 N | 27,565 N |

## 2. 날 이동을 파괴와 버킷 하중으로 연결

**Isaac.** 기본 보정을 켜면 날 폭을 5개 구간으로 나눠 각각의 깊이에서 저항을 계산하고 더한다. 한쪽 이빨만 흙에 잠기면 그 폭만 기여한다. 전 스텝의 탄성 변위에 실제 전후 진행량 Δs를 더해 시도 전단력 `T_trial = kₜ(u_prev + Δs)`을 구한다. 날이 흙 안에서 계속 움직이고, 그 진행 방향으로 전단력이 증가해 `|T_trial| > F_cut`이 되면 파괴 후보가 된다. 실제로 날에 가하는 전단력은 FEE 한계로 제한한다. 코드에서는 다음 물리 스텝에 날 끝 위치에 이 힘을 가한다. [날 저항과 적용 위치](../../Experiments/WorksiteFEE/rig.py) · [물리 스텝 순서](../../Experiments/WorksiteFEE/world.py)

Isaac의 흙더미에서 별도로 계산하는 지지 성분은 `N = clamp(kₙ·평균깊이 − cₙ·날의 수직속도, 0, 45,000 N)`이다. 위쪽을 양수로 두면 날에 가하는 수직 모델 힘은 `N − |T_mobilized|·cot(α+δ)`이다. 기본 평지 보정에서는 이빨에 실제 강체 바닥 하중이 걸리면 눌림 깊이를 `min(0.10 m, max(바닥의 날 수직력, 0) / kₙ)`으로 추정한다. 이때 모델 수직력은 0으로 두고 강체 접촉이 지지하도록 하며, 수평으로도 바닥이 이미 전달한 만큼 빼고 가한다. [Isaac 평지 보정](../../Experiments/WorksiteFEE/rig.py)

**Unity.** Terrain과 날 사이의 접촉점, 충격량, 앞쪽 지표 높이로 유효 깊이를 구한다. 지표면 추정치와 수직하중으로 추정한 눌림 중 큰 값을 사용한다. 날 전후 방향 실제 접촉저항에 필요한 전단력을 보충한 뒤 `AvailableN ≥ RequiredN > 0`이면 파괴 체적을 누적한다. Terrain에 걸려 실제 이송 거리가 짧을 때 양쪽 엔진 모두 회전축과 날 사이의 벡터로 목표각 변화의 절삭 방향 이동량을 추정하고 해당 관절에서 읽은 토크로 제한한다. 한 자리를 계속 누르고 있어도 같은 눌림 거리를 반복해서 파낸 것으로 누적하지 않는다. [Unity의 DrivenSweep와 ReadContact](../../Assets/Scripts/Worksite/WorksiteFeeSoil.cs) · [Isaac의 평지 체적 누적](../../Experiments/WorksiteFEE/physical_soil.py)

## 3. 반력 표시와 정책 관측

| 항목 | Isaac | Unity |
|---|---|---|
| 버킷 전체의 직접 지반 수직반력(N) | 날·뒷판·측판과 강체 바닥 사이의 접촉쌍에서 수직력과 마찰력을 벡터로 합해 월드 위쪽에 투영 | Terrain 쪽에서 실제 버킷 콜라이더별 충격량을 모아 버킷에 작용하는 방향으로 정렬한 뒤 `ΣJ_up / Δt` |
| 날에 걸리는 힘(N), 관측 162~164 | 날 링크에 대해 `F_ext = m(a_COM − g) − F_parent`. 고정관절 센서의 부모 힘을 월드축으로 변환해 뺀다. 지반 모델과 실제 접촉이 이 링크에 가한 외력을 함께 관측 | 날의 적재 구역에서 지형·흙 입자와의 실제 접촉 충격량 `ΣJ / Δt`. 추가 전단 모델 힘은 수동 화면에서 별도 표시 |
| 관절 토크(N·m), 관측 158~161 | PhysX의 관절축 투영 힘 `get_dof_projected_joint_forces()` | 각 회전관절의 `ArticulationBody.driveForce[0]` |

정책은 토크를 붐/암/버킷/상부 스윙 순으로 100,000 / 25,000 / 50,000 / 3,200,000 N·m로 나눈다. 날 힘은 차체 기준 전방/좌측/상방으로 회전시켜 각 축을 100,000 N으로 나눈다. 두 묶음 모두 [−1, 1]로 제한한다. 버킷 전체 수직반력은 시연·검증용 값이다. 관측에는 날에 걸린 3축 힘이 들어간다. [Isaac 날·관절 센서](../../Experiments/WorksiteFEE/rig.py) · [Isaac 버킷 전체 센서](../../Experiments/WorksiteFEE/bucket_load.py) · [Unity 버킷 전체 센서](../../Assets/Scripts/Worksite/WorksiteBucketLoadSensor.cs) · [Unity 관측](../../Assets/Scripts/Worksite/WorksiteFeeSoil.cs)

## 4. 파괴된 흙이 실제 적재량이 되기까지

두 엔진은 반지름 0.10 m인 구 한 개의 체적(4πr³/3 ≈ **4.19 L**)이 모이면 지형을 그만큼 낮추고 강체 입자를 만든다. 기본 밀도에서 한 개의 질량은 약 **6.70 kg**이다. Isaac은 쓸 수 있는 입자 슬롯과 버킷 입구 주변 방출 공간을 확인한다. 입자가 버킷에서 튕겨 나오거나 흘러내릴 수 있으므로 `yield` 횟수, 방출 입자 수, 최종 버킷 적재량은 각각 다른 측정값이다. Unity는 날의 유효 접촉 구역에서 파괴 체적을 모으고 지형 높이 변경에 성공한 후 버킷 쪽으로 들여 놓은 위치에 입자를 생성한다. [Isaac의 입자 생성·적재](../../Experiments/WorksiteFEE/physical_soil.py) · [Unity의 입자 생성·지형 변경](../../Assets/Scripts/SoilParticleSettings.cs)

Isaac은 버킷 좌표계 안에 있는 입자로 적재량을 계산한다. 버킷 밖에서 표면에 닿고 속도 0.15 m/s 미만을 0.5초 유지한 입자는 실제 위치의 격자에 합친다. 올라온 흙더미는 국소 경사와 마찰로 입자를 지지한다. B 웅덩이에서는 격자 토량이 변해도 그 아래의 강체 바닥판이 남는다. Unity에서는 Terrain 높이 자체를 바꾼다. 같은 시드와 동작으로 비교할 때에는 첫 접촉 시각, 실제 절삭량, 인양 후 잔류량, 수직반력을 각각 기록해야 엔진 차이를 해석할 수 있다. 이 설정의 재료값은 실장비·시험토와의 교정 전 가정값이다. [Isaac 입자 지지력](../../Experiments/WorksiteFEE/grain_support.py) · [Isaac 적재·안착 판정](../../Experiments/WorksiteFEE/physical_soil.py)

## 재현 방법

1. 프로젝트 루트에서 설치된 Isaac Python으로 `.\UserSettings\IsaacPivot\venv\Scripts\python.exe -m unittest Experiments.WorksiteFEE.test_fee_model`을 실행한다. 5개 테스트가 수직 평판의 해석해, 재료별 파괴력, 같은 시드 재현, 5개 날 구간의 합산과 일괄 계산 결과를 확인한다. [테스트 코드](../../Experiments/WorksiteFEE/test_fee_model.py)
2. 물리 검증 노트북의 센서·지반 비교 셀은 공중의 날에 알려진 기준 하중을 가해 센서와 대조한다. 이어 같은 조작으로 `loose`와 `firm`의 파괴 스텝과 실제 분리 체적을 비교한다. 평지 보정 셀은 c = 0, φ = 0에서 보정 전후를, 시드 42 입자 추적 셀은 들었을 때 남은 입자와 기울인 뒤 빠진 입자를 기록한다. 결과는 `UserSettings/WorksiteFEE/verification/` 아래에 저장된다. [물리 검증 노트북](FEE_물리검증.ipynb) · [힘 센서 검증 기준](../../Experiments/WorksiteFEE/verify.py)
3. Unity는 **Tools → OperaSim → Worksite PPO → FEE 굴착 수동 테스트**에서 같은 맵 시드와 재료를 선택한다. 화면의 **절삭 방향**(가용력/필요력), **버킷 전체 · 지반 수직반력**, 붐 목표각·실제각을 함께 본다. 자동 평지·흙더미 검증의 배치 엔트리 포인트는 `WorksiteFeeChecks.RunGroundCuts`이다. [수동 비교 절차](README.md) · [Unity 검증 코드](../../Assets/Editor/Verification/WorksiteFeeChecks.cs)
