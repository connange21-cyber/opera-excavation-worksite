# 굴착기 제원과 지반 절삭력 계산

2026년 11월 30일 기준 `ExcavationWorksite`의 빈 굴착기 질량은 **42.101 t**, 수평 지반에서의 자중은 **413.01 kN**이다. 붐 구동기의 토크 한도는 **346 kN·m**다. 지반을 파는 데 필요한 힘은 매 접촉에서 날 자세, 흙 깊이와 강도를 넣어 별도로 계산한다. 아래 수치는 프로젝트에서 수정한 ZX120 시뮬레이션 모델의 값이다. [Unity 씬](../../Assets/Scenes/ExcavationWorksite.unity#L351) · [장비 프리팹](../../Assets/Prefab/zx120.prefab)

## 1. 부품별 질량과 장비 치수

| 부품 | Unity 질량 (kg) | Isaac에서 대응하는 부품 |
|---|---:|---|
| 루트 차체 `zx120` | 15,000 | 하부 차체에 통합 |
| 하부 프레임 `base_link` | 18,816 | 하부 차체에 통합 |
| **하부 소계** | **33,816** | `base` 33,498 + 바퀴 6×50 + 바퀴 지지대 6×3 |
| 상부 회전체 `body_link` | 6,514 | `upper` |
| 붐 `boom_link` | 992 | `boom` |
| 암 `arm_link` | 392 | `arm` |
| 버킷 본체·안쪽·끝 링크 | 386 + 1 + 0.001 | `bucket`과 뒷판·날·측판 합계 387.001 |
| **중력이 작용하는 부품 합계** | **42,101.001** | **42,101.001** |

Unity의 루트와 하부 프레임은 서로 다른 물리 바디이며 고정 조인트로 연결된다. Unity의 바퀴당 50 kg은 `WheelCollider` 설정이다. Isaac에서는 지지 바퀴가 별도 강체이므로 그 질량을 하부 소계에 포함했다. Unity에는 중력을 끈 실린더·로드 보조 링크 약 0.12 kg이 더 있다. 충돌 형상, 관성 텐서와 바퀴 지지는 Isaac에서 근사한다. [루트 차체](../../Assets/Prefab/zx120.prefab#L4213) · [하부 프레임](../../Assets/Prefab/zx120.prefab#L15926) · [Isaac 차체 구성](../../Experiments/IsaacPivot/asset_model.py)

Isaac의 붐 축에서 암 축까지는 **4.60 m**, 암 축에서 버킷 축까지는 **2.519 m**, 버킷 축에서 기준 날끝까지는 **1.230 m**다. 지지 바퀴는 좌우 각 3개이며 반지름은 0.25 m, 맨 앞·뒤 바퀴축 간격은 3.0 m, 좌우 바퀴 중심 간격은 2.0 m다. 지반 해석에는 폭 0.70 m의 날을 쓰며 Isaac의 흙더미 접촉은 가로 방향 다섯 구간으로 나눠 계산한다. [링크와 날 형상](../../Experiments/IsaacPivot/asset_model.py) · [날끝과 바퀴 제어](../../Experiments/IsaacPivot/physics.py) · [접촉 구간](../../Experiments/WorksiteFEE/world.py)

## 2. 관절의 각도와 최대 구동 토크

| 회전 관절 | 각도 범위 | 토크 한도 (N·m) | 구동 강성 (N·m/rad) | 구동 감쇠 (N·m·s/rad) |
|---|---:|---:|---:|---:|
| 붐 | −70° ~ +44° | 346,000 | 1,000,000 | 750,000 |
| 암 | +30° ~ +152° | 241,000 | 2,000,000 | 2,000,000 |
| 버킷 | −33° ~ +143° | 95,600 | 1,000,000 | 1,000,000 |
| 상부 스윙 | 자유 회전 | 3,200,000 | 2,000,000 (정지 유지) | 2,000,000 |

Unity에서는 **프리팹 → 해당 링크 → Articulation Body → X Drive**에서 수정한다. Isaac은 학습·시연 프로세스를 시작할 때 저장된 프리팹을 읽는다. 붐·암·버킷의 목표각 변경 속도는 32°/s, 상부 스윙 속도 명령은 7°/s다. 스윙 입력 중에는 위치 유지 강성을 0으로 둔다. 하부 궤도 제자리 회전 보조는 별도 제어로, 목표 15°/s와 보조 토크 한도 75,000 N·m를 쓴다. [Unity 관절 제어](../../Assets/Scripts/BucketPivotArea.cs) · [Isaac 프리팹 입력](../../Experiments/IsaacPivot/unity_machine.py) · [하부 회전 설정](../../Assets/Resources/WorksiteFEE/settings.json)

**토크 한도에서 날에 걸리는 힘을 바로 읽을 수는 없다.** 한 관절에 방향이 알려진 단일 힘이 작용하면 그 힘의 축 모멘트는 $|\tau|=F\,r_\perp$다. $r_\perp$는 회전축에서 힘의 작용선까지의 수직거리다. 실제 굴착 중에는 붐·암·버킷의 자세와 날 접촉점이 달라지고, 자중·관성·다른 접촉도 관절 토크에 기여한다. 구동기가 낸 토크, 파괴에 필요한 계산 저항, 접촉 센서가 읽은 반력을 구분해 기록한다. 기존 정책 관측의 토크 분모는 붐·암·버킷·스윙 순서로 100,000 / 25,000 / 50,000 / 3,200,000 N·m이며 정규화 후 ±1에서 포화된다. [Unity 관측값](../../Assets/Scripts/Worksite/WorksiteFeeSoil.cs) · [Isaac 하중 센서](../../Experiments/WorksiteFEE/rig.py)

## 3. FEE로 구하는 절삭 저항

국소 지표를 평면으로 근사하고 날 앞에 파괴 쐐기를 가정한다. 쐐기가 파괴되기 시작할 때 필요한 합력 $R$과, 날의 진행을 거스르는 수평 성분 $F_H$는 다음과 같다.

$$
R=b\big(\gamma d^2N_\gamma+cdN_c+qdN_q\big),\qquad
F_H=hR,\qquad h=|t_z|\cos\delta-t_x\sin\delta .
$$

| 기호 | 뜻 | 단위와 설정 |
|---|---|---|
| $b$, $d$ | 날의 유효 폭, 날 위의 절삭 깊이 | m. 전체 폭 0.70 m, 깊이는 접촉마다 계산 |
| $\gamma$ | 흙의 단위중량 | 기본 학습 범위 16~22 kN/m³. FEE에는 N/m³로 환산해 넣고, 입자 밀도는 $\rho=\gamma/g$로 구한다. |
| $c$, $\varphi$ | 흙의 점착력, 내부마찰각 | 기본 학습 범위 0~60 kPa, 15~45°. FEE 계산의 점착력 단위는 Pa다. |
| $q$ | 지표에 추가로 걸린 등분포 상재압 | Pa. 기본 0 |
| $\delta$ | 날과 흙 사이의 마찰각 | 재료 회차마다 균등분포 0.2~0.4 rad에서 한 번 추출 (약 11.46~22.92°) |
| $\alpha$, $\beta$ | 날 작업면과 국소 지표가 이루는 각, 파괴면과 국소 지표가 이루는 각 | °. $\alpha$는 진행 방향 단면에서 측정하고 $\beta$는 아래 식으로 계산 |
| $(t_x,t_z)$ | 날끝에서 뒤꿈치로 향하는 작업면 단위벡터의 단면 좌표 | 무차원. $x$는 월드 수평 진행 방향, $z$는 위쪽 |

Isaac 4A·4B와 Unity 4A-5는 각 환경의 새 에피소드마다 단위중량·점착력·내부마찰각을 독립적으로 균등 추출한다. 시연은 직접 입력한 세 값을 사용한다. [시연 입력 및 학습 기록](README.md) · [학습 범위](soil-training.json)

새 학습에서 파괴각은 다음 근사식으로 구한다. 원문 식 (6-11)의 파괴각 $\rho$를 프로젝트의 $\beta$로, 원문의 날–지표 각 $\beta$를 프로젝트의 $\alpha$로 옮겼다. 모든 각도를 같은 단위로 맞춘다. 지표 경사는 실제 $\alpha$와 파괴면이 날 앞의 지표까지 도달하는지 판단할 때 사용한다. [Virginia Tech, Chapter 6, 식 (6-11), 인쇄 147쪽](https://vtechworks.lib.vt.edu/bitstream/handle/10919/29801/_112_Ch6_CalculationMethodology.pdf#page=41)

$$
\beta=90^\circ-\frac{\alpha+\delta+\varphi}{2},\qquad
D=\cos(\alpha+\delta)+\sin(\alpha+\delta)\cot(\beta+\varphi).
$$

$$
N_\gamma=\frac{\cot\alpha+\cot\beta}{2D},\qquad
N_c=\frac{1+\cot\beta\,\cot(\beta+\varphi)}{D},\qquad N_q=2N_\gamma .
$$

세 계수는 각각 흙의 자중·점착력·상재압이 절삭 저항에 기여하는 정도를 나타내는 무차원 값이다. 이 식은 버킷을 당겨 흙을 분리하는 과정에 적용한다. Unity는 날 접촉에서 얻은 수평 하중과 보충 전단력으로 파괴 문턱을 판정하고, 날이 진행한 곳에서 파괴면에 따라 지형을 제거한다. Isaac은 날 구간별 힘을 수평으로 투영해 합산하고 전단 변위에서 계산한 힘과 비교한다. 버킷 전체의 수직 지반반력은 별도 센서로 기록한다. [Unity 계산](../../Assets/Scripts/Worksite/WorksiteFeeSoil.cs) · [Isaac 계산](../../Experiments/WorksiteFEE/fee_model.py) · [접촉 판정과 반력](SOIL-PHYSICS.md)

## 4. 계산 예시와 런타임 검증

평지에서 날의 뒤꿈치가 날끝의 뒤쪽·위쪽에 있고, 폭 0.70 m, 깊이 0.20 m, $\alpha=65°$, $\delta=0.30$ rad, $q=0$, $\gamma=15.696$ kN/m³로 고정해 현재 Isaac 수식 함수를 실행한 값이다. $c=0$, $\varphi=0°$에서도 흙의 자중 항이 남는다. [수식 함수](../../Experiments/WorksiteFEE/fee_model.py) · [학습 토질 설정](soil-training.json)

| 흙 조건 | 파괴각 β | 파괴 합력 $R$ | 필요한 수평 절삭력 $F_H$ |
|---|---:|---:|---:|
| $c=0$ kPa, $\varphi=0°$ | 48.906° | 294.1 N | 291.4 N |
| $c=10$ kPa, $\varphi=30°$ | 33.906° | 4,587.7 N | 4,545.1 N |

차량 쪽은 RTX 4070 SUPER에서 Isaac PhysX 환경 한 개를 생성해 **하부 33,816.000 kg, 전체 42,101.001 kg, 붐·암·버킷·스윙 토크 한도 346,000 / 241,000 / 95,600 / 3,200,000 N·m**가 로드됐음을 확인했다. 같은 검사에서 PhysX에 적용된 세 관절의 각도 범위, 네 관절의 강성·감쇠를 프리팹과 대조하고 붐 명령으로 시뮬레이션 0.1초를 진행했다. 프로젝트용 Isaac Python으로 `python -m Experiments.IsaacPivot.check_unity_machine`을 실행하면 재검증할 수 있다. 위 표의 힘은 주어진 조건을 수식에 넣은 예측값이며, 실장비 대조에는 같은 깊이·날 자세에서 측정한 절삭력과 파괴 범위가 필요하다. [GPU 검증 코드](../../Experiments/IsaacPivot/check_unity_machine.py)

| 실제 시뮬레이션 시험 | 결과 |
|---|---|
| Unity 기준 자세, α=55°, φ=25°, δ=12° | β=44°, 필요한 수평 절삭력 955.93 N |
| Unity 31° 시험 경사, 수평 외력 8,000 N | 약한 흙 5.11 L 분리, 단단한 흙 0.00 L 분리 |
| Isaac 고정 조건 검증, 시드 42, 흙더미, γ=15.696 kN/m³, c=0 Pa, φ=0°, δ=0.22456 rad | 8.38 L 분리, 인양 후 4.19 L 적재. 날의 수평 파괴 한계 최댓값 123.20 N, 버킷 전체와 강체 바닥 간 수직반력 최댓값 128.11 kN |

Unity 시험은 같은 외력에서 재료에 따라 파괴 여부가 달라지는지 확인한다. Isaac 시험은 실제 구동 중 유효 접촉 81개에서 기록한 β를 식 (6-11)로 다시 계산해 비교했다. 최대 차이는 0.0000032°였다. 표 마지막 행의 두 힘은 각각 **날로 흙을 자르는 데 필요한 수평력**과 **버킷 전체를 바닥이 위로 지지한 힘**이다. [Unity 절삭 시험](../../Assets/Editor/Verification/WorksiteFeeChecks.cs) · [Isaac 절삭 시험](../../Experiments/WorksiteFEE/check_flat_cut.py)
