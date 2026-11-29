# OperaSim 굴착 작업장 · ver4

Unity Hub에서 프로젝트 폴더를 열고 Unity **6000.6.9f1**로 `Assets/Scenes/ExcavationWorksite.unity`를 실행합니다.

- 맵에는 ZX120, 절토부 A, 성토부 B가 있습니다. 기본 설정에서는 Play마다 절토·성토 위치를 샘플링합니다. `ExcavationWorksite`의 `Layout Seed`에 0이 아닌 값을 넣으면 배치를 재현할 수 있습니다.
- 관측 벡터는 158개입니다. 주행 8개, 피벗 회전 30개, 굴착 24개, 절토 격자 48개, 성토 격자 48개입니다. 각 4×4 격자의 셀에는 차체 기준 좌우·앞뒤 위치와 기준면까지 남은 토량이 들어갑니다.
- 행동 인터페이스는 `ExcavationWorksite.SetCommand(driveAction, jointAction)`입니다. 주행은 제동·전진·후진입니다. 관절은 대기와 붐·암·버킷·스윙의 양방향 명령입니다. 스윙은 목표 각속도로 제어합니다.
- 수동 조작은 ↑/↓로 전진·후진, ←/→로 스윙, Q/A로 붐, W/S로 암, E/D로 버킷을 움직입니다. 지면 우클릭으로 이동 목표를 옮길 수 있습니다.
- 저장된 ZX120 프리팹의 루트 질량은 3,000 kg입니다. 붐·암·버킷의 X Drive 토크 상한은 각각 100,000·25,000·50,000 N·m입니다.

`ExcavationWorksite`는 통합 PPO 학습 전의 수동 조작 기준 씬입니다. 관측 구현은 `Assets/Scripts/ExcavationWorksite.cs`, 구동 명령은 `Assets/Scripts/BucketPivotArea.cs`에 있습니다.

학습에서는 `drive·pivot·scoop·dump`가 각각 0.2초마다 같은 158개 관측으로 궤도·관절 조합 27개 중 하나를 결정합니다. 이동 상위 정책은 1초마다 하위 정책을 선택합니다. Unity의 **Tools > OperaSim > Worksite PPO > Preview policies**에서 단계와 시드를 골라 **맵만 보기 · 수동 조작**으로 먼저 확인할 수 있습니다.

ver4에서 2단계는 APPO로 학습합니다. 버킷 뒷면으로 지면을 짚고 하부 차체를 목표 방향으로 돌린 뒤 착지하는 순서입니다.

- [2-1 버킷 뒷면 접촉](Training/pivot/2-1_APPO_버킷_뒷면_접촉.ipynb)은 새 가중치로 시작합니다.
- [2-2 방향 회전](Training/pivot/2-2_APPO_테스트.ipynb)에서 **Run All**을 누르면 함께 제공하는 17,288회차 정책에서 1,000판을 더 학습합니다. 직접 학습한 2-1 정책을 이어 쓰려면 설정 셀에서 `RESUME_FROM = "previous"`로 바꿉니다.
- [2-3 착지·정지](Training/pivot/2-3_APPO_착지_정지.ipynb)는 가장 최근에 완료한 2-2 학습의 정책과 옵티마이저 상태를 이어받습니다. 단계 간 이어학습은 Unity에서 확인했고, 착지 성공률은 별도 평가가 필요합니다.

전체 과정을 처음부터 진행할 때는 [1-1 접근 노트북](Training/drive/1-1_접근.ipynb)을 엽니다. 13개 단계의 노트북, 보상 코드, 평가 및 시연 방법은 [학습 안내](Worksite-PPO.md#원하는-번호로-학습하기)에 있습니다.

이 프로젝트는 [PWRI OperaSim-PhysX](https://github.com/pwri-opera/OperaSim-PhysX)에서 시작했습니다. upstream 기준 커밋은 `79fea2a6563d65c92454db74f6f81b55f2c3f0ff`입니다. 라이선스는 `LICENSE`를 참고하세요.
