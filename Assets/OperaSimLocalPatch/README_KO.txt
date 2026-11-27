OperaSim 수정분 전용 패키지 — 2026-11-21

적용 대상
- 원본 pwri-opera/OperaSim-PhysX가 이미 들어 있는 프로젝트용입니다.
- 기준 원본 커밋: 79fea2a6563d65c92454db74f6f81b55f2c3f0ff
- 소스 프로젝트 검증 버전: Unity 6000.6.10f1, Windows DX11.
- 빈 프로젝트에서 단독으로 실행하는 패키지가 아닙니다.
- Unity 2022.3으로의 직접 가져오기는 검증하지 않았습니다.

포함한 변경
1. ROS 없이 ZX120을 조작하는 키보드/슬라이더 데모와 회전/확대 카메라.
2. 스윙 목표각 속도 제한(12도/초).
3. 버킷 절삭 영역 안의 접촉점에서만 지형 제거와 입자 생성.
4. 접지 상태에 따라 주행체 횡방향 마찰 강성을 보강하는 TrackGroundGrip.
5. 버킷 끝점 표시용 충돌체가 자기 굴착기를 밀지 않도록 자기 충돌 제외.
6. Unity 6 물리 API 호환 변경 3개 파일과 회귀 검사 도구 4개.

가져오기
1. 대상 프로젝트를 복제하거나 Git에 현재 상태를 저장합니다.
2. Unity 6000.6.10f1에서 원본 OperaSim 프로젝트가 먼저 정상 컴파일되도록 준비합니다.
   원본 모델, 재질, Terrain, 컴퓨트 셰이더, ROS 메시지/패키지, Rigging, Burst 등의
   기존 의존성이 필요합니다. 이 패키지에는 Packages와 ProjectSettings를 넣지 않았습니다.
3. Assets > Import Package > Custom Package에서 이 unitypackage를 선택합니다.
4. 목록을 확인하고 전체 항목을 함께 Import합니다.
   BucketRocks/SoilParticleSettings, DiffDriveController/TrackGroundGrip은 함께 적용해야 합니다.
   기존 경로와 GUID를 유지해서 가져옵니다. 별도의 스크립트 복사본을 만들지 않습니다.
5. 대상에서 zx120.prefab을 따로 수정했다면 가져오기 전 백업하고 변경을 병합합니다.
   이 패키지는 원본 프리팹 경로의 파일을 갱신하므로 대상의 프리팹 수정이 덮어써질 수 있습니다.
6. 컴파일 후 Tools > OperaSim > Run local excavator demo를 실행합니다.

조작
- W/S 또는 위/아래 화살표: 전진/후진, A/D 또는 좌/우 화살표: 조향.
- Boom/Arm/Bucket/Swing 슬라이더: 관절 목표각.
- 패널 바깥에서 마우스 오른쪽 드래그: 카메라 회전, 휠: 확대/축소.
- Frame camera: 카메라 초기화.
- 데모 런처는 Assets/Scenes/SimpleScene.unity와 zx120 객체/토픽 이름을 사용합니다.
  다른 씬이나 다른 굴착기에 적용하려면 해당 경로와 이름을 맞춰야 합니다.

확인
- Tools > OperaSim > Verify bucket cutting filter
- Tools > OperaSim > Verify track ground grip
- Tools > OperaSim > Verify ZX120 collision setup
- Play 중 Tools > OperaSim > Check bucket motion: 약 36초 동안 입력 없이 기다립니다.
- 검사 결과 텍스트는 대상 프로젝트 루트에 생성됩니다.

패키지 범위와 한계
- 실제 수정/추가한 코드 14개와 ZX120 프리팹 1개, 이 안내문을 포함합니다.
- 원본 모델/텍스처/지형, 자동 재직렬화된 임포터 설정, 줄바꿈만 바뀐 ROS 파일은 제외했습니다.
- 자산의 원래 .meta/GUID는 Unity 기본 내보내기로 유지됩니다.
- 기존 장비 질량, 관절 최대 토크, 관절 강성/감쇠, 서스펜션 스프링은 변경하지 않았습니다.
- 실제 흙 점착력/내부마찰각, 유압 특성, 차체를 들어 올려 스윙하는 전체 동작은 보정/검증하지 않았습니다.
