# FEE 지반 파괴와 버킷 반력

FEE 환경의 1~3단계는 단단한 평면에서 주행·회전하며 관절 토크와 날 하중을 관측한다. 굴착·성토(4A·4B)에서는 날이 지나가는 위치의 흙 깊이와 강도로 **파괴에 필요한 수평 절삭력**을 계산한다. **버킷 전체 지반 수직반력**은 별도 접촉 센서로 읽는다. 두 값 모두 N 단위지만, 방향과 측정 대상이 다르므로 땅을 누를 때의 힘을 확인하려면 수직반력을 봐야 한다. [Isaac 환경](../../Experiments/WorksiteFEE/world.py) · [Unity 지반](../../Assets/Scripts/Worksite/WorksiteFeeSoil.cs)

## 어떤 값을 바꾸나

| 변수 | 기본값 | 의미 |
|---|---:|---|
| `blade_width_m` | 0.70 m | FEE 계산에 쓰는 전체 날 폭 |
| α | 접촉마다 계산 | 진행 방향의 수직 단면에서 현재 날 작업면과 수평선이 이루는 각 |
| `rake_deg` | 65° | 스칼라 공식과 고정 자세 비교 실험에서 쓰는 기준각 |
| `interface_friction_rad_range` | [0.2, 0.4] rad | 매 재료 회차 시작 시 균등 추출하는 날–흙 마찰각 δ. 두 끝값을 같게 두면 고정 |
| `interface_friction_deg` | 12° | 범위가 없는 이전 설정이나 재료를 지정하지 않은 기준식의 고정 δ |
| `failure_angle_model` | `vt_6_11` | 파괴각 β 근사식. 이전 실행의 설정 사본에 이 항목이 없으면 재생 시 기존 `minimum_ng` 방식 사용 |
| `failure_angle_reference` | `horizontal` | α와 β의 기준면. `surface` 또는 이 항목이 없는 실행 사본으로 재생하면 당시의 국소 지표 기준 사용 |
| `unit_weight_kn_m3_range` | 학습 16~22 kN/m³ | 단위중량 γ. 해당 판의 흙 밀도 ρ(kg/m³) = 1,000 × γ(kN/m³) / g |
| `density_kg_m3`, `gravity_m_s2`, `surcharge_pa` | 1,600 kg/m³, 9.81 m/s², 0 Pa | 단위중량 범위가 없는 설정의 기준 밀도, 중력 가속도 g, 지표 상재압 q |
| `cohesion_pa`, `friction_deg` | 학습 0~60,000 Pa, 15~45° | 점착력 c, 내부마찰각 φ. Isaac·Unity 시연 입력의 c 단위는 kPa |
| `tangential_stiffness_n_m` | 200,000 N/m | 날 진행 방향 탄성 전단 강성 kₜ |
| `normal_stiffness_n_m` | 60,000 N/m | 날 수직 지지 강성 kₙ, 평지 접촉하중을 눌림 깊이로 환산할 때도 사용 |
| `normal_damping_ns_m`, `max_indent_force_n` | 400 N·s/m, 45,000 N | Isaac의 모형 수직 지지력에 적용하는 감쇠와 상한. 버킷 전체가 강체 바닥에서 받는 수직반력은 이 상한을 초과할 수 있음 |

Isaac 4A·4B와 Unity 4A-5는 각 환경의 에피소드 시작 시 γ·c·φ를 표의 세 범위에서 독립적으로 균등 추출하고 해당 판 동안 유지한다. Isaac 학습에서는 흙더미 높이도 에피소드별로 0.70~1.40 m에서 추첨한다. 시연할 때는 γ(kN/m³)·c(kPa)·φ(°)를 직접 입력한다. 초기 입력값은 각각 19, 30, 30이다. 실행에 사용한 설정은 `fee-settings.json`에 저장된다. `loose`와 `firm`은 물리 검증용 비교 프로필이다. [학습 프로필](soil-training.json) · [공통 설정](../../Assets/Resources/WorksiteFEE/settings.json) · [설정 병합과 추첨](../../Experiments/WorksiteFEE/fee_model.py)

## 1. FEE로 파괴에 필요한 힘 계산

두 엔진 모두 날이 절삭할 때마다 실제 이빨 작업면을 현재 버킷 자세로 변환한다. 날 진행 방향을 포함하는 수직 단면에서, 그 작업면과 **월드 수평선** 사이의 예각을 α로 쓴다. 같은 단면의 지표 경사 σ는 오르막에서 양수, 내리막에서 음수다. 같은 자세와 물성에서는 지표 경사가 변해도 파괴계수가 일정하다. 절삭 깊이와 토량에는 실제 지형 높이를 사용하며, 날 부착력은 0이다. 날 위의 수직 흙 깊이를 d(m), 날 폭을 b(m)라고 하면 다음과 같다.

$$
R = b\left(\rho g d^2 N_\gamma + c d N_c + q d N_q\right),\qquad
F_{\mathrm{cut}} = R\,h,\qquad h=|t_z|\cos\delta-t_x\sin\delta.
$$

`R`은 파괴 시 합력(N), `F_cut`은 진행을 거스르는 월드 수평 성분(N)이다. `(tₓ,t_z)`는 날끝에서 뒤꿈치로 향하는 작업면을 절삭 단면에 투영한 단위벡터다. x축은 실제 수평 진행 방향, z축은 월드 위쪽이다. 날에 작용하는 합력 방향은 진행을 거스르는 날 법선과 뒤꿈치 방향의 마찰 성분으로 구한다. 따라서 수직 날의 수평 투영 계수는 지표 경사와 관계없이 cos δ다. 유효한 단면과 양의 수평 저항이 있을 때 파괴를 판정한다.

두 엔진은 같은 시드·재료 회차에서 같은 δ를 뽑는다. 추첨은 흙더미 높이, c, φ와 별도이며, δ는 한 회차 동안 일정하다. 설정 범위의 단위는 rad이며 아래 계산식의 각도 표기는 모두 도(°)다.

접촉할 때마다 실제 날의 수평 기준 각 α와 재료의 δ, φ로 수평 기준 파괴각 β를 계산한다.

$$
\beta = 90^\circ - \tfrac12(\alpha+\delta+\varphi).
$$

원문에서 날–지표 각은 β, 파괴각은 ρ다. 여기서는 프로젝트 기호로 옮겼다. 수평 기준에서는 β 자체로 전방 파괴면의 성립을 판단한다. 0° < β < 약 90°이고 아래 분모 D가 양수인 절삭 단면이 힘 판정으로 넘어간다. 계산에 쓰는 날 각도의 하한은 1°다. 국소 지표 기준으로 보관된 예전 설정은 α를 지표 접선에서 재고 전방 판정에 β+σ를 사용한다. [Virginia Tech, Calculation Methodology, §6.4.2 식 (6-11), PDF 41쪽](https://vtechworks.lib.vt.edu/bitstream/handle/10919/29801/_112_Ch6_CalculationMethodology.pdf#page=41)

$$
\begin{aligned}
D &= \cos(\alpha+\delta) + \sin(\alpha+\delta)\cot(\beta+\varphi),\\
N_\gamma &= \frac{\cot\alpha + \cot\beta}{2D},\quad
N_c = \frac{1+\cot\beta\,\cot(\beta+\varphi)}{D},\quad N_q=2N_\gamma .
\end{aligned}
$$

아래 비교 시험은 평지에서 날과 지표가 65°, 날 전체 깊이 0.20 m, 단위중량 15.696 kN/m³(ρ = 1,600 kg/m³)인 고정 조건이다. 재료 회차 0, 시드 42로 각 프로필을 지정해 저장소의 스칼라 식에서 계산했다. c = 0, φ = 0°에서도 흙의 자중 항 ρgd²Nγ가 남는다. [Isaac FEE 계산](../../Experiments/WorksiteFEE/fee_model.py) · [Unity의 같은 쐐기 계수와 수평 한계](../../Assets/Scripts/Worksite/WorksiteFeeSoil.cs)

| 프로필 | c (kPa) | φ | δ (rad) | β | 파괴 합력 R | 필요 수평력 F_cut |
|---|---:|---:|---:|---:|---:|---:|
| 고정 0/0 검증 | 0 | 0° | 0.224559 | 51.07° | 280 N | 274 N |
| loose | 1.879 | 22.599° | 0.224559 | 39.77° | 1,101 N | 1,077 N |
| firm | 77.178 | 32.524° | 0.224559 | 34.80° | 28,640 N | 28,000 N |

날 자세와 지표 경사를 따로 점검하는 기준 시험은 c = 2 kPa, φ = 25°, δ = 12°, 폭 0.70 m, 깊이 0.20 m, ρ = 1,600 kg/m³, q = 0 Pa를 쓴다. 날끝에서 뒤꿈치로 갈수록 진행 방향의 뒤쪽으로 올라가는 날을 가정한다.

| 날 작업면의 수평 기준 기울기 | 진행 방향 지표 경사 σ | 수평 기준 각 α | β | Nγ | Nc | Nq | 필요 수평력 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 35° | 0° | 35° | 54° | 1.307 | 1.385 | 2.614 | 704 N |
| 55° | 0° | 55° | 44° | 1.166 | 1.878 | 2.333 | 956 N |
| 75° | 0° | 75° | 34° | 1.342 | 2.898 | 2.683 | 1,399 N |
| 55° | +20° | 55° | 44° | 1.166 | 1.878 | 2.333 | 956 N |
| 55° | −20° | 55° | 44° | 1.166 | 1.878 | 2.333 | 956 N |

## 2. 날 이동을 파괴와 버킷 하중으로 연결

**Isaac.** 기본 보정을 켜면 날 폭을 5개 구간으로 나눠 각 구간의 실제 격자 깊이로 저항을 계산하고 더한다. 한쪽 이빨만 흙에 잠기면 그 폭만 기여한다. 전 스텝의 탄성 변위에 실제 전후 진행량 Δs를 더해 시도 전단력 `T_trial = kₜ(u_prev + Δs)`을 구한다. 날이 흙 안에서 계속 움직이고, 그 진행 방향으로 전단력이 증가해 `|T_trial| > F_cut`이 되면 파괴 후보가 된다. 수평 기준에서는 현재 날 앞의 토량을 실제 25 cm 지표 셀과 파괴면으로 잘라 계산한다. 날에 가하는 전단력은 FEE 한계로 제한하고 다음 물리 스텝에 날 끝에 적용한다. [날 저항과 적용 위치](../../Experiments/WorksiteFEE/rig.py) · [실제 토량 계산](../../Experiments/WorksiteFEE/physical_soil.py)

Isaac의 흙더미에서 별도로 계산하는 지지 성분은 `N = clamp(kₙ·평균깊이 − cₙ·날의 수직속도, 0, 45,000 N)`이다. 각 날 구간의 쐐기 반력은 위쪽 단위 성분 `sign(t_z)·tₓ·cos δ + t_z·sin δ`를 가지며 실제 동원된 전단력에 맞춰 지지 성분에 더한다. 여기서 정확히 수평인 작업면에는 sign(0) = +1을 쓴다. 기본 평지 보정에서는 이빨에 실제 강체 바닥 하중이 걸리면 눌림 깊이를 `min(0.10 m, max(바닥의 날 수직력, 0) / kₙ)`으로 추정한다. 이때 모델 수직력은 0으로 두고 강체 접촉이 지지하도록 하며, 수평으로도 바닥이 이미 전달한 만큼 빼고 가한다. [Isaac 평지 보정](../../Experiments/WorksiteFEE/rig.py)

**Unity.** 날과 Terrain 사이의 접촉 충격량, 진행 방향의 지표 높이, 수직하중으로 추정한 눌림에서 절삭 깊이를 구한다. 날이 절삭 방향으로 움직이거나 하중을 받으며 진입을 시도하고, 가용 수평력이 FEE 필요력에 도달하면 그 방향으로 지형을 깎는다. 날이 막혔을 때는 명령한 관절각 변화에서 진입 거리를 추정하고 실측 관절 토크로 가용력을 제한한다. [Unity 접촉과 절삭력 판정](../../Assets/Scripts/Worksite/WorksiteFeeSoil.cs)

두 엔진의 수평 기준에서는 날에서 수평거리 `s`만큼 앞선 지점의 파괴면 높이가 `날의 유효 높이 + s × tan(β)`다. 그 위치의 실제 지표가 파괴면보다 높은 곳에서만 절삭할 두께가 생긴다. 평지에서는 깊이 `d`에 대한 전방 거리가 `d / tan(β)`이고, 흙더미에서는 실제 높이에 따라 달라진다. Unity는 이어진 지형을 확인해 중간에 파괴면 위의 흙이 끊긴 곳을 건너뛰며, 전방 거리의 상한은 지면에 투영한 날 폭(기본 0.70 m)이다. 깊이를 주로 접촉하중에서 추정한 경우에는 날 앞 지표를 확인한 범위(기본 최대 0.20 m)까지만 적용한다. [Unity 지형 변형](../../Assets/Scripts/Worksite/WorksiteFeeTerrain.cs) · [Isaac 지표 격자](../../Experiments/WorksiteFEE/physical_soil.py)

가파른 흙더미에서는 전방 파괴 영역의 폭이 지형의 세부 격자 간격보다 작을 수 있다. Unity는 이렇게 좁은 절삭에서 파괴 영역이 실제로 차지하는 면적과 두께를 적분하고, 깎인 면을 보관해 같은 자리를 반복해서 깎을 때의 중복 토량을 막는다.

## 3. 반력 표시와 정책 관측

Unity 수동 시연에서 **날–지표 각도 α**, **진행 방향 지표 경사**, Nγ·Nc·Nq 및 β를 확인할 수 있다. Unity는 측정 각도를 표시한다. Isaac 창의 **FEE bucket load**에는 첫 번째 굴착기에서 현재 유효한 절삭 깊이가 가장 큰 날 구간의 계산용 각도(최소 1°)와 계수가 나온다. 두 엔진은 각자의 이빨 형상에 맞춰 작업면을 정의한다. Unity ZX120의 날끝과 뒤꿈치를 잇는 면은 버킷 좌표계의 장축 기준 약 38°이고, Isaac 충돌 이빨은 같은 부위에 30°로 설치되어 있다. 두 엔진의 계수를 대조할 때에는 관절 목표각과 함께 실제 측정된 α와 σ도 기록한다.

| 항목 | Isaac | Unity |
|---|---|---|
| 버킷 전체의 직접 지반 수직반력(N) | 날·뒷판·측판과 강체 바닥 사이의 접촉쌍에서 수직력과 마찰력을 벡터로 합해 월드 위쪽에 투영 | Terrain 쪽에서 실제 버킷 콜라이더별 충격량을 모아 버킷에 작용하는 방향으로 정렬한 뒤 `ΣJ_up / Δt` |
| 날에 걸리는 힘(N), 관측 162~164 | 날 링크에 대해 `F_ext = m(a_COM − g) − F_parent`. 고정관절 센서의 부모 힘을 월드축으로 변환해 뺀다. 지반 모델과 실제 접촉이 이 링크에 가한 외력을 함께 관측 | 날의 적재 구역에서 지형·흙 입자와의 실제 접촉 충격량 `ΣJ / Δt`. 추가 전단 모델 힘은 수동 화면에서 별도 표시 |
| 관절 토크(N·m), 관측 158~161 | PhysX의 관절축 투영 힘 `get_dof_projected_joint_forces()` | 각 회전관절의 `ArticulationBody.driveForce[0]` |

정책은 토크를 붐/암/버킷/상부 스윙 순으로 100,000 / 25,000 / 50,000 / 3,200,000 N·m로 나눈다. 날 힘은 차체 기준 전방/좌측/상방으로 회전시켜 각 축을 100,000 N으로 나눈다. 두 묶음 모두 [−1, 1]로 제한한다. 버킷 전체 수직반력은 시연·검증용 값이다. 관측에는 날에 걸린 3축 힘이 들어간다. [Isaac 날·관절 센서](../../Experiments/WorksiteFEE/rig.py) · [Isaac 버킷 전체 센서](../../Experiments/WorksiteFEE/bucket_load.py) · [Unity 버킷 전체 센서](../../Assets/Scripts/Worksite/WorksiteBucketLoadSensor.cs) · [Unity 관측](../../Assets/Scripts/Worksite/WorksiteFeeSoil.cs)

## 4. 파괴된 흙이 실제 적재량이 되기까지

Isaac은 반지름 0.10 m인 구 한 개의 체적(약 **4.19 L**)이 모이면 입자 슬롯과 버킷 입구 주변의 방출 공간을 확인해 강체 입자를 만든다. Unity FEE는 높이맵에 실제로 반영된 제거 체적을 입자로 바꾼다. 입자의 질량은 분리된 체적과 흙 밀도의 곱이다. A 안팎의 굴착량은 깎인 지형 셀의 위치로 기록하며, 현재 적재량은 버킷 안에 있는 입자의 체적으로 계산한다. 따라서 지형에서 분리된 양과 들어 올린 뒤 버킷에 남은 양은 따로 비교할 수 있다. [Isaac의 입자 생성·적재](../../Experiments/WorksiteFEE/physical_soil.py) · [Unity의 입자 생성·지형 변경](../../Assets/Scripts/SoilParticleSettings.cs)

Isaac은 버킷 좌표계 안에 있는 입자로 적재량을 계산한다. 버킷 밖에서 표면에 닿고 속도 0.15 m/s 미만을 0.5초 유지한 입자는 실제 위치의 격자에 합친다. 올라온 흙더미는 국소 경사와 마찰로 입자를 지지한다. B 웅덩이에서는 격자 토량이 변해도 그 아래의 강체 바닥판이 남는다. Unity에서는 Terrain 높이 자체를 바꾼다. 같은 시드와 동작으로 비교할 때에는 첫 접촉 시각, 실제 절삭량, 인양 후 잔류량, 수직반력을 각각 기록해야 엔진 차이를 해석할 수 있다. 이 설정의 재료값은 실장비·시험토와의 교정 전 가정값이다. [Isaac 입자 지지력](../../Experiments/WorksiteFEE/grain_support.py) · [Isaac 적재·안착 판정](../../Experiments/WorksiteFEE/physical_soil.py)

## 재현 방법

1. 프로젝트 루트에서 설치된 Isaac Python으로 `.\UserSettings\IsaacPivot\venv\Scripts\python.exe -m unittest Experiments.WorksiteFEE.test_fee_model`을 실행한다. 같은 시드의 δ 재현, 식 (6-11)의 β, 재료별 파괴력, 전방 파괴면이 성립하지 않는 경사, 날 구간별 힘의 합을 확인한다. Isaac 학습 결과의 `episodes.csv`에서 `unit_weight_kn_m3`, `cohesion_pa`, `phi_deg`, `delta_rad`로 각 판에 쓴 재료를 확인한다. 시연에 점착력을 입력할 때는 CSV 값을 1,000으로 나누어 kPa로 바꾼다. [테스트 코드](../../Experiments/WorksiteFEE/test_fee_model.py)
2. 물리 검증 노트북의 센서·지반 비교 셀은 공중의 날에 알려진 기준 하중을 가해 센서와 대조한다. 이어 같은 조작으로 `loose`와 `firm`의 파괴 스텝과 실제 분리 체적을 비교한다. 평지 보정 셀은 c = 0, φ = 0에서 보정 전후를, 시드 42 입자 추적 셀은 들었을 때 남은 입자와 기울인 뒤 빠진 입자를 기록한다. 결과는 `UserSettings/WorksiteFEE/verification/` 아래에 저장된다. [물리 검증 노트북](FEE_물리검증.ipynb) · [힘 센서 검증 기준](../../Experiments/WorksiteFEE/verify.py)
3. Unity 수동 시연은 **Tools → OperaSim → Worksite PPO → FEE 굴착 수동 테스트**에서 연다. 맵 시드와 단위중량·점착력·내부마찰각을 입력하고 절삭 방향의 가용력·필요력, 버킷 전체 수직반력, 붐 목표각·실제각을 확인한다. [수동 비교 절차](README.md)
4. Unity 배치 검증의 `WorksiteFeeChecks.RunGroundCuts`는 날 앞뒤의 지형 단면, 파괴면 재통과 시 중복 제거, 지형·입자·재퇴적 토량, 정지 하중과 평지 굴착을 검사한다. `WorksiteFeeStrokeChecks.Run`은 시드 42의 실제 굴삭기에서 붐을 계속 누르는 경우와 잠깐 하중을 푼 뒤 암을 당기는 경우를 각각 재현한다. 콘솔의 `FEE_RIG_STROKE`에서 접촉 중 정체 시간, 관입 깊이, 인양 후 적재량을 비교할 수 있다. [지형 검증](../../Assets/Editor/Verification/WorksiteFeeChecks.cs) · [동일 조작 비교](../../Assets/Editor/Verification/WorksiteFeeStrokeChecks.cs)
