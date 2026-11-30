# OperaSim 굴착 작업장 · ver5 FEE 파괴각 실험

Isaac Lab에서 ZX120 굴삭기의 주행·회전·굴착·성토 정책을 GPU 병렬 PPO로 학습하고, 같은 `policy.bin`을 Unity 작업장에서 재생하는 프로젝트입니다. 현재 학습 진입점은 [WorksiteFEE의 1~5번 노트북](Training/WorksiteFEE/README.md)입니다.

| 확인할 내용 | 문서 |
|---|---|
| 현재 차량 질량과 구동 토크 한도는 얼마이며 어떤 흙에서 얼마의 절삭력이 필요한가 | [차량 제원·구동 토크·FEE 공식과 변수·검증 결과](Training/WorksiteFEE/VEHICLE-AND-FEE.ko.md) |
| 단계마다 어떤 행동에 가점·감점이 있고 언제 끝나는가 | [11개 세부 단계의 보상식과 성공 판정](Training/WorksiteFEE/REWARDS.md) |
| 정책이 무엇을 보고 어떤 행동을 선택하며 언제 갱신되는가 | [PPO 학습, 관측 165개, 행동 번호와 체크포인트](Training/WorksiteFEE/POLICY.md) |
| 날이 흙을 밀면 언제 지반이 파괴되고 반력은 어떻게 구하는가 | [FEE 절삭 저항, 접촉 반력, 관절 토크와 단위](Training/WorksiteFEE/SOIL-PHYSICS.md) |
| 학습된 정책을 바로 돌려 보거나 다른 단계에서 재사용하려면 | [시연용 체크포인트 3개와 사용법](Training/WorksiteFEE/Examples/README.md) |
| Isaac에서 배운 굴착 정책을 Unity 물리로 추가 학습하려면 | [Unity FEE 4A-5 이어학습 노트북](Training/WorksiteFEE/4/Unity_FEE_4A-5_이어학습.ipynb) |

## 다른 Windows PC에서 실행하기

1. PowerShell에서 아래 명령으로 이번 실험 브랜치를 받습니다.

   ```powershell
   git clone --branch ver5-fee-vt611 --single-branch https://github.com/connange21-cyber/opera-excavation-worksite.git
   cd opera-excavation-worksite
   ```

2. **Isaac 학습**에는 NVIDIA GPU와 Python 3.11이 필요합니다. 프로젝트 루트에서 아래 설치 스크립트를 실행하면 Isaac Sim 5.1.0, Isaac Lab 2.3.2, CUDA용 PyTorch 2.7.0을 프로젝트 가상환경에 설치합니다. VS Code나 Jupyter에서 원하는 번호의 노트북을 열고 설정 셀과 실행 셀을 순서대로 실행합니다. [초기 설치 스크립트](Experiments/IsaacPivot/Setup-IsaacPivot.ps1) · [방향 정렬 노트북](Training/WorksiteFEE/2/Isaac_FEE_피벗.ipynb)

   ```powershell
   .\Experiments\IsaacPivot\Setup-IsaacPivot.ps1
   ```

3. **Unity 시연**은 Unity Hub에서 받은 프로젝트 폴더를 **6000.6.9f1**로 열고 **Tools → OperaSim → Worksite PPO → Preview policies**를 선택합니다. **FEE 지반 · 165개 관측**을 켜고 단계와 정책 파일을 선택한 뒤 **시연 시작**을 누릅니다. 직접 조작하려면 **맵만 보기 · 수동 조작**을 선택합니다. [작업장 씬](Assets/Scenes/ExcavationWorksite.unity) · [지반을 바꿔 가며 수동으로 비교하는 방법](Training/WorksiteFEE/README.md)

방향 정렬 `2-1`은 하부 차체의 목표 방향 오차가 시작 시점보다 얼마나 줄거나 늘었는지에 따라 점수를 줍니다. 목표 방향 ±0.5° 안에서 시뮬레이션 시간으로 연속 2초를 채우면 성공합니다. 굴착과 성토에서는 점착력·내부마찰각·흙더미 높이를 조절할 수 있습니다. [Isaac 학습 지반](Training/WorksiteFEE/soil-training.json) · [Unity 수동 시험과 FEE 공통 상수](Assets/Resources/WorksiteFEE/settings.json)

이전 158개 관측 정책과 Unity PPO·APPO 노트북의 실행 방법은 [ver4 학습 안내](Worksite-PPO.md)에 있습니다. 원본 프로젝트는 [PWRI OperaSim-PhysX](https://github.com/pwri-opera/OperaSim-PhysX)이며 기준 커밋은 `79fea2a6563d65c92454db74f6f81b55f2c3f0ff`입니다. [라이선스](LICENSE)
