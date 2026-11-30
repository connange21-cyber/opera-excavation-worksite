# FEE 정책 세 개를 시연하거나 이어학습하기

아래 파일은 2026년 11월 30일에 각 Isaac 학습 실행에서 저장된 회차별 체크포인트다. 회차는 이전 단계에서 이어받은 회차를 포함한다. 선택 기준은 해당 실행에서 저장이 끝난 체크포인트이며, 별도 평가에서 최고 점수를 기록한 파일을 선정한 것은 아니다.

| 정책 | 학습 단계 | 누적 완료 회차 | 시연 파일 | 학습 지반 설정 |
|---|---|---:|---|---|
| 주행 및 정차 | 1-2 | 55,000 | [drive/policy.bin](drive/policy.bin) | [fee-settings.json](drive/fee-settings.json) |
| 하부 차체 방향 정렬 | 2-1 | 5,000 | [pivot/policy.bin](pivot/policy.bin) | [fee-settings.json](pivot/fee-settings.json) |
| 인양 후 A 흙 적재 유지 | 4A-5 | 68,991 | [scoop/policy.bin](scoop/policy.bin) | [fee-settings.json](scoop/fee-settings.json) |

- **Unity에서 회전 시연**은 `Tools → OperaSim → Worksite PPO → Preview policies`에서 FEE 165개 관측, `pivot`, `2-1`을 선택하고 위 `pivot/policy.bin`을 연다. 시드를 바꿔 좌우 방향의 동작을 관찰할 수 있다.
- **Isaac에서 시연**하려면 [2단계 노트북](../2/Isaac_FEE_피벗.ipynb)에서 `MODE="preview"`, `POLICY="Training/WorksiteFEE/Examples/pivot/policy.bin"`으로 실행한다. 이어학습하려면 같은 경로에 `MODE="train"`을 지정한다. 학습 결과는 별도 실행 폴더에 저장된다.
- **3단계 이동**을 시작할 때는 주행·회전 파일을 각각 `DRIVE_POLICY`, `PIVOT_POLICY`로 지정한다. **성토 4B**를 시작할 때는 굴착 파일을 `SCOOP_POLICY`에 지정한다. 두 단계 모두 상위 또는 성토 정책은 별도로 학습한다. [단계별 실행 안내](../README.md)
