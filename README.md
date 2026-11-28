# OperaSim 굴착 작업장 초기 설정

Unity Hub에서 프로젝트 폴더를 열고 Unity **6000.6.9f1**로 `Assets/Scenes/ExcavationWorksite.unity`를 실행합니다.

- 맵에는 ZX120, 절토부 A, 성토부 B가 있습니다. 기본 설정에서는 Play마다 절토·성토 위치를 샘플링합니다. `ExcavationWorksite`의 `Layout Seed`에 0이 아닌 값을 넣으면 배치를 재현할 수 있습니다.
- 관측 벡터는 158개입니다. 주행 8개, 피벗 회전 30개, 굴착 24개, 절토 격자 48개, 성토 격자 48개입니다. 각 4×4 격자의 셀에는 차체 기준 좌우·앞뒤 위치와 기준면까지 남은 토량이 들어갑니다.
- 행동 인터페이스는 `ExcavationWorksite.SetCommand(driveAction, jointAction)`입니다. 주행은 제동·전진·후진입니다. 관절은 대기와 붐·암·버킷·스윙의 양방향 명령입니다. 스윙은 목표 각속도로 제어합니다.
- 수동 조작은 ↑/↓로 전진·후진, ←/→로 스윙, Q/A로 붐, W/S로 암, E/D로 버킷을 움직입니다. 지면 우클릭으로 이동 목표를 옮길 수 있습니다.
- 저장된 ZX120 프리팹의 루트 질량은 3,000 kg입니다. 붐·암·버킷의 X Drive 토크 상한은 각각 100,000·25,000·50,000 N·m입니다.

`ExcavationWorksite`는 통합 PPO 학습 전의 수동 조작 기준 씬입니다. 관측 구현은 `Assets/Scripts/ExcavationWorksite.cs`, 구동 명령은 `Assets/Scripts/BucketPivotArea.cs`에 있습니다.

처음 학습할 때는 [1-1 접근 노트북](Training/drive/1-1_접근.ipynb)을 엽니다. 이후에는 `Training/drive`, `pivot`, `move`, `scoop`, `dump`에서 원하는 번호의 노트북을 실행합니다. 각 번호의 노트북과 보상 코드, 80% 통과 기준, 체크포인트 재개 방법은 [단계별 학습 목록](Worksite-PPO.md#원하는-번호로-학습하기)에 정리했습니다.

이 프로젝트는 [PWRI OperaSim-PhysX](https://github.com/pwri-opera/OperaSim-PhysX)에서 시작했습니다. upstream 기준 커밋은 `79fea2a6563d65c92454db74f6f81b55f2c3f0ff`입니다. 라이선스는 `LICENSE`를 참고하세요.
