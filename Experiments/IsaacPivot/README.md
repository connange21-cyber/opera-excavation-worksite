# Isaac과 Unity에서 Worksite 1~4단계 정책 사용하기

기존 환경이 설치된 PC에서는 [1~3단계 공용 노트북](../../Training/Isaac_Worksite_1-3.ipynb)을 연다. `MODE = "preview"`와 원하는 `STEP`을 설정한 뒤 두 코드 셀을 실행하면 파일 선택 창에서 Unity Worksite v3 정책을 열 수 있다. 시연은 Unity의 정책 재생과 같이 가장 높은 확률의 행동을 선택한다. `PREVIEW_ROUNDS`와 `PREVIEW_SPEED`로 판수와 배속을 지정한다.

| STEP | 시연할 동작 | 필요한 정책 |
| --- | --- | --- |
| 1-1, 1-2 | 하부 차체 정면·후면 5~8 m에 놓인 A에 접근, 접근 후 정차 | drive |
| 2-1, 2-2, 2-3 | 버킷 뒷면 접촉, 뒷면 지지 회전, 착지 후 정지 | pivot |
| 3-1 | 1초마다 전문가를 선택해 A 근처에 정차 | move와 학습 당시의 drive·pivot |

주행·이동 시연에서 초록 사각형은 A의 2.9 m × 2.9 m 영역이다. 정차 거리는 영역의 가장자리까지 잰다. 피벗 시연의 초록 원은 목표 방향을 표시한다. 2-2와 2-3의 `PIVOT_GOAL`은 Unity 시연 창의 목표 설정과 맞춘다. `unity`는 기본 PPO, `native`는 APPO의 원래 목표각 분포, `medium`은 좌우 12~65°이다.

`MODE = "train"`이면 Isaac Lab의 GPU 물리와 PyTorch PPO로 학습한다. `POLICY`에 같은 단계 계열의 체크포인트를 지정하면 actor·critic과 누적 회차를 이어받으며, 비워 두면 새 정책을 만든다. 3-1의 경우 두 하위 정책을 고정하고 move 정책만 학습한다. Unity에서 **Tools → OperaSim → Worksite PPO → Preview policies**를 열고 같은 단계와 파일을 선택하면 된다. 입력은 세 계열 모두 158개이며 출력은 drive·pivot 27개, move 2개다. 파일의 단계 식별자도 검사한다. 구형 Worksite v1의 3행동 drive 정책은 현재 Worksite v3와 관측 의미 및 행동 구성이 다르다.

학습 결과는 2-2의 경우 `UserSettings/IsaacPivot/runs/`, 나머지는 `UserSettings/IsaacWorksite/runs/<STEP>/` 아래에 저장된다. `policy.bin`이 최신 정책이며 회차별 체크포인트는 `checkpoints/episode-N/policy.bin`이다. 3-1 실행 폴더의 `children/drive/policy.bin`과 `children/pivot/policy.bin`에는 해당 학습에 실제 사용한 하위 정책이 들어 있다. 다른 PC에 3-1 결과를 보낼 때 이 폴더도 함께 복사한다. Isaac에서는 상위 파일을 고르면 같은 실행 폴더의 두 하위 파일을 찾아 사용한다. Unity 시연 창에서는 세 파일을 각각 지정한다.

## 2-2 회전·정차 보상 테스트

[회전·정차 테스트 노트북](../../Training/Isaac_2-2_회전정차_테스트.ipynb)에서 학습하거나 같은 규칙으로 정책을 시연할 수 있다. 하부 차체가 목표 방향의 ±0.5° 안에 들어와 연속 2초 동안 정차하면 +1점과 함께 성공으로 종료한다. 주행 브레이크가 적용되고 수평 속도가 0.10 m/s 이하, 하부 차체의 수직축 회전속도가 3°/s 이하일 때 정차 시간을 센다. 하나라도 벗어나면 시간을 다시 센다. 버킷 날이 지면에 닿은 시간에는 시뮬레이션 1초당 0.1점을 차감한다.

터미널에서는 2-2 학습 또는 시연 명령에 `--simple-turn-test`를 붙인다. Unity에서는 **Preview policies → pivot → 2-2 turn → 2-2 단순 보상 테스트**를 켠 후 같은 pivot 정책을 선택한다. 테스트 학습 결과는 `UserSettings/IsaacWorksite/runs/2-2-simple-turn/<실행 ID>/`에 저장한다. `episodes.csv`의 `teeth_contact_s`는 판 전체의 날 접촉 시간이고 `turn_stop_s`는 종료 직전 연속 정차 시간이다. 회차 보상은 `success - 0.1 × teeth_contact_s`로 확인할 수 있다.

## 4단계 굴착과 성토

학습 기록은 `UserSettings/IsaacWorksite/runs/<STEP>/<실행 폴더>/`의 `episodes.csv`에, 최신 가중치는 같은 폴더의 `policy.bin`에 저장된다. `SHOW_TRAINING = True`로 설정하면 학습 중에 첫 번째 환경의 절토부, 성토부, 버킷 적재 상태를 볼 수 있다.

[4A 굴착 노트북](../../Training/Isaac_4A_굴착.ipynb)은 정렬·절토·적재·인양·유지의 다섯 단계를, [4B 성토 노트북](../../Training/Isaac_4B_성토.ipynb)은 전달량·목표량 성토의 두 단계를 실행한다. `MODE = "train"`에서 `STEP`을 고르고, 같은 계열의 직전 가중치를 쓸 때는 `POLICY`에 그 파일을 지정한다. `MODE = "preview"`는 정책의 가장 높은 확률 행동으로 시연한다.

4B에서는 `SCOOP_POLICY`에 4A-5 준비 굴착 정책을 지정한다. 이 정책이 실제로 적재·인양에 성공한 환경에서만 성토 정책의 행동 수집이 시작된다. 준비 실패는 `episodes.csv`의 `end`에 `setup_timeout` 또는 `setup_unstable`로 기록한다. 준비에 쓴 가중치는 실행 폴더의 `children/scoop/policy.bin`에 보관한다. Unity 시연은 Worksite PPO의 **Preview policies**에서 동일한 단계와 `scoop` 또는 `dump` 파일을 선택하고, 4B에는 같은 준비 굴착 파일을 함께 지정한다.

4단계의 토량은 PhysX로 움직인 버킷과 지표 높이 격자를 이용한 근사값이다. 잘린 토량과 A 출처를 추적하고 버킷에서 빠진 흙은 배출 위치의 지표에 반영한다. 차체와 버킷을 지지하는 물리 바닥은 평면이며 흙의 관입 저항, 비행 중인 개별 입자, 토질별 파괴는 이 모델의 범위 밖이다. Unity로 정책을 옮길 때에는 해당 씬에서 성공률을 따로 평가한다.

## 새 PC에 설치하거나 기존 2-2 노트북 사용하기

1. VS Code에서 이 프로젝트를 열고 [2-2 Isaac Lab PPO 노트북](../../Training/pivot/2-2_IsaacLab_PPO.ipynb)의 설정 셀과 설치 셀을 실행한다. Python 3.11 기반의 프로젝트 전용 환경을 `UserSettings/IsaacPivot/venv`에 설치한다. Windows 긴 경로가 비활성화된 PC에서는 설치 프로그램이 같은 가상환경을 가리키는 짧은 경로를 만들고 노트북이 이를 사용한다. 기존에 같은 버전의 Isaac을 설치한 컴퓨터에서는 노트북의 `CUSTOM_PYTHON`에 그 환경의 Python 실행 파일을 지정할 수 있다.
2. 학습 셀에서 NVIDIA 약관을 읽고 동의하면 입력창에 `Yes`를 입력한다. 설정 셀에서 `ACCEPT_NVIDIA_EULA = True`로 미리 동의하고 셀을 다시 실행해도 된다. 노트북은 동의값을 이번 Isaac 프로세스에 전달한다. [NVIDIA 이용약관](https://docs.omniverse.nvidia.com/platform/latest/common/NVIDIA_Omniverse_License_Agreement.html) · [NVIDIA 최초 실행 절차](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/install_python.html)
3. 학습 셀을 실행한다. 기본값은 병렬 환경 2개, 추가 1,000판, 판당 60초, 시드 42, 목표 회전각 양방향 12–65°(`medium`)다. 첫 실행에서 환경 하나로 1판만 시험하려면 설정 셀에서 `ENVS, EPISODES = 1, 1`로 바꾼다. RTX 4070 SUPER의 VRAM은 12 GB이고 Isaac Sim 5.1의 공식 최소 사양은 16 GB다. 환경 하나도 시작되지 않거나 GPU 메모리가 부족할 경우 해당 사양을 충족하는 PC에서 같은 노트북을 실행할 수 있다. [NVIDIA 하드웨어 요구 사양](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)

기존에 학습한 **Worksite v3 pivot** 정책을 출발점으로 쓰려면 `RESUME_FROM = Path(r"C:\...\policy.bin")`로 지정한다. 관측 158개, 행동 27개인 정책의 actor·critic 가중치와 누적 회차를 읽는다. 가령 137,000회 정책에서 1,000판을 추가하면 마지막 체크포인트는 138,000회다. Adam의 내부 상태와 난수열은 새 실행에서 초기화된다. `RESUME_FROM = None`이면 새 가중치로 시작한다.

## Isaac에서 학습 장면 보기

노트북 설정 셀에서 `SHOW_ISAAC_WINDOW = True`로 바꾸고 설정 셀과 학습 셀을 차례로 실행한다. Isaac Sim 창이 열리면 첫 번째 병렬 환경의 굴삭기와 버킷 움직임을 볼 수 있다. 기본값 `False`는 화면 렌더링을 생략해 학습 처리량을 우선한다.

각 에피소드가 시작되면 카메라가 차체의 옆면을 향한다. 바닥의 초록 원은 이번 회전 목표 방향을 정하는 지점이다. 화면의 차체와 버킷은 학습에 사용하는 충돌 형상이다. Windows에서 처음 창을 열 때는 그래픽 셰이더를 준비하는 동안 장면 표시가 늦어질 수 있다.

창 표시 여부는 학습 프로세스를 시작할 때 정한다. 이미 창 없이 학습 중인 실행의 움직임을 보려면 저장된 `policy.bin`을 `RESUME_FROM`에 지정하고 창을 켠 실행에서 이어간다.

## 한 판의 실행 배속

노트북 설정 셀에서 `TIME_SCALE = 100.0`으로 두면 실제 1초에 시뮬레이션을 최대 100초까지 진행한다. 물리는 시뮬레이션 시간 기준 0.02초마다 계산하고 정책은 0.2초마다 행동을 선택한다. 실제 도달하는 배속은 두 계산과 화면 갱신에 걸리는 시간에 따라 달라진다. 완료 로그에서 시뮬레이션 경과 시간과 실제 경과 시간의 비율을 확인할 수 있다. 예를 들어 시뮬레이션 60초가 실제 20초 걸리면 3배속이다.

배속을 지정한 실행에서는 창을 켜도 화면을 실제 시간 기준 초당 최대 약 10회 갱신한다. `TIME_SCALE = 1.0`이면 실시간 속도로 동작을 살펴볼 수 있고, `None`이면 기존 실행 방식을 사용한다. 창을 꺼도 같은 배속 설정을 쓸 수 있다. 터미널에서는 학습 명령에 `--time-scale 100`을 추가한다.

## 결과와 Unity 재생

실행 폴더는 `UserSettings/IsaacPivot/runs/<실행 ID>/`이다.

| 파일 | 내용 |
| --- | --- |
| `settings.json` | 출발 체크포인트, 목표각, 학습 설정 |
| `episodes.csv` | 각 판의 보상, 성공 여부, 종료 사유, 초기 목표각, 마지막 방향 오차, 버킷 지지로 달성한 회전각 |
| `policy.bin` | 가장 최근에 저장한 Unity 시연용 정책 |
| `checkpoints/episode-N/policy.bin` | 누적 N회 저장 시점의 정책 |

기본 저장 간격은 전체 굴삭기 합산 100판이며 마지막 회차에도 저장한다. 예를 들어 `ENVS = 512`이고 추가할 판수가 512 이상이면 512대가 함께 시작한다. 한 대가 끝날 때마다 그 굴삭기만 새 자세에서 시뮬레이션 시간으로 0.6초간 안정화한 뒤 다음 판을 진행한다. 남은 판수가 적어지면 목표 회차에 맞춰 새 판 배정을 마친다. PPO는 기본 32번의 행동 스텝마다 수집한 경험으로 갱신하고, 각 저장 시점에는 가장 최근의 정책을 기록한다. 한 스텝에 여러 저장 회차를 지나면 각 파일에 같은 가중치가 들어갈 수 있다.

노트북 마지막 셀은 CSV를 읽어 보상 그래프와 최근 100판의 양방향 성공률을 표시한다. 이전 실행을 보려면 `RESULT_DIR`에 그 실행 폴더를 지정한다.

Unity에서 **Tools → OperaSim → Worksite PPO → Preview policies**를 연다. **단계**는 `pivot`, **시연할 보상 단계**는 `2-2 turn`, **pivot .bin**은 확인할 `policy.bin`을 고른다. 기본 학습 설정과 비교하려면 **정책 시연 목표**를 `APPO · 중거리 (12–65°)`, **제한 시간**을 60초, **시연 판수**를 1로 둔다. 첫 판 맵 시드 `318`과 `571`로 각각 시연하면 약 −35°와 +35° 방향을 비교할 수 있다. 기존 정책과 Isaac 정책을 같은 Unity 시드에서 돌리면서 버킷 뒷면의 단독 지지, 하부 차체가 실제로 돈 방향, 최종 각도 오차를 비교한다.

## 두 환경에서 달라지는 물리

Isaac 학습·시연 프로세스는 시작할 때 [Unity ZX120 프리팹](../../Assets/Prefab/zx120.prefab)에서 부품 질량, 붐·암·버킷의 각도 범위, 네 관절의 강성·감쇠·토크 한도를 읽는다. 붐·암·버킷·스윙의 현재 토크 한도는 각각 346,000 / 241,000 / 95,600 / 3,200,000 N·m다. 하부는 Unity 루트 15,000 kg과 `base_link` 18,816 kg을 합한 33,816 kg이며, Isaac에서는 이 중 318 kg을 여섯 바퀴와 지지대에 배분한다. 중력이 작용하는 전체 모델 질량은 약 42,101 kg이다. FEE 정책의 기존 토크 관측 정규화 값은 학습된 가중치의 입력 의미를 유지한다. 이전 정책도 시연 시점에 저장된 프리팹의 물리를 사용한다.

Isaac 쪽은 자유롭게 움직이는 차체, 4개 관절, 6개 바퀴의 지지, 버킷의 뒷면·날 접촉을 모델링한다. 바퀴 마찰·제동, 관성 및 충돌 형상은 Unity 프리팹을 근사한다. 1~3단계는 단단한 평판에서 수행하는 이동 과제다. 시드 번호는 엔진마다 다른 난수열을 만들므로 같은 시드를 두 엔진에서 입력해도 배치가 달라질 수 있다. Isaac 평균 보상과 실제 Unity 시연 성과는 따로 확인한다.
