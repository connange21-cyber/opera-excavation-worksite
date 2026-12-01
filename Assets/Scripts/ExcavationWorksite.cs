using System;
using UnityEngine;

[RequireComponent(typeof(DigFillTrainingMap))]
public sealed class ExcavationWorksite : MonoBehaviour
{
    public const int GridSide = 4;
    public const int DigOffset = PivotDriveManagerArea.ObservationCount;
    public const int DigCount = 24;
    // Each grid cell holds local right/forward coordinates and remaining volume (bucket units).
    public const int CutGridOffset = DigOffset + DigCount;
    public const int FillGridOffset = CutGridOffset + 3 * GridSide * GridSide;
    public const int ObservationCount = FillGridOffset + 3 * GridSide * GridSide;

    [SerializeField] Transform travelTarget;
    [SerializeField, Min(.001f)] float bucketVolumeM3 = .075f;
    [SerializeField] bool keyboardControl = true;
    [SerializeField] bool feeEnabled;
    public bool FeeEnabled => feeEnabled;
    public WorksiteFeeSoil Fee => Map ? Map.Soil.Fee : null;
    internal WorksitePpoWorker PreviewWorker { get; set; }
    internal double ExcavatedAtALitres => Map.VirtualGoal ? 0 : Map.Soil.TrainingInsideCutM3 * 1000d;
    internal double NetFillAtBLitres => Map.VirtualGoal ? 0 : Map.Soil.TerrainFillVolume * 1000d;
    int feeEpisode;
    string feeSettingsJson;
    string manualStage;
    int manualPhase;
    public bool CanEditManualSoil => keyboardControl && manualStage != null && FeeEnabled && Fee != null && !Map.VirtualGoal;

    public void ApplyManualSoil(WorksiteFeeSoil.ManualMaterial material, int materialEpisode)
    {
        CheckManualSoilSession(materialEpisode);
        Fee.ApplyMaterial(ActiveLayoutSeed, materialEpisode, material);
        feeEpisode = materialEpisode;
    }

    public void RestartManualSoil(WorksiteFeeSoil.ManualMaterial material, int materialEpisode)
    {
        CheckManualSoilSession(materialEpisode);
        StartStage(ActiveLayoutSeed, manualStage, manualPhase, true, material, materialEpisode);
    }

    void CheckManualSoilSession(int materialEpisode)
    {
        if (!CanEditManualSoil) throw new InvalidOperationException("FEE 수동 굴착 맵에서 지반을 변경할 수 있습니다.");
        if (materialEpisode < 0) throw new ArgumentOutOfRangeException(nameof(materialEpisode));
    }

    public void SetFeeEnabled(bool value, int materialEpisode = 0, string policyPath = null)
    {
        feeEnabled = value;
        feeEpisode = materialEpisode;
        feeSettingsJson = value ? WorksiteFeeSoil.ReadPolicySettings(policyPath) : null;
    }
    public int ActiveObservationCount => feeEnabled ? WorksiteFeeSoil.Inputs : ObservationCount;
    [Tooltip("0 picks a layout on Play. Use a nonzero seed to repeat a layout.")]
    [SerializeField] int layoutSeed;

    public DigFillTrainingMap Map { get; private set; }
    public BucketPivotArea Rig => Map ? Map.Rig : null;
    public int ActiveLayoutSeed { get; private set; }
    double baselineCut, baselineFill;
    readonly float[] cellVolumes = new float[GridSide * GridSide];
    float payloadLitres, cutLitres, fillLitres, nextDisplay;
    WorksiteBucketLoadSensor manualBucketLoad;
    int driveCommand, jointCommand;
    internal int AppliedDrive { get; private set; }
    readonly BucketPivotTraining.WorksitePivotObservations pivot = new();
    Vector3 lastTarget;
    bool directBearing;
    bool pivotStage;
    bool separateTravelAndSwing;
    bool travelPendingStop;
    bool swingPendingStop;

    internal float BucketVolumeM3 => bucketVolumeM3;
    internal Vector3 TravelTarget => travelTarget.position;
    internal float PivotGoalYaw { get; private set; }

    // Start a new physical episode; called exactly once, never between two skills of the same episode.
    public void BeginStage(int seed, string stage, int phase, bool manual = false,
        WorksiteFeeSoil.ManualMaterial manualMaterial = default) =>
        StartStage(seed, stage, phase, manual, manualMaterial, feeEpisode);

    void StartStage(int seed, string stage, int phase, bool manual, WorksiteFeeSoil.ManualMaterial material, int materialEpisode)
    {
        if (!Map || !Rig) throw new InvalidOperationException("Wait for the worksite to start before creating a stage.");
        // Validate the material before resetting the current terrain or the excavator.
        var soil = feeEnabled ? new WorksiteFeeSoil(Map, seed, materialEpisode, feeSettingsJson, material) : null;
        if (stage == "final" && !(soil?.UsesFinalLayout ?? false))
            throw new InvalidOperationException("5-1 시연에는 학습 폴더의 fee-settings.json이 필요합니다.");
        feeEpisode = materialEpisode;
        keyboardControl = manual;
        manualStage = manual ? stage : null;
        manualPhase = phase;
        travelPendingStop = false;
        swingPendingStop = false;
        pivotStage = stage == "pivot";
        directBearing = true;
        ActiveLayoutSeed = seed;
        SetCommand(StraightDriveTraining.Brake, BucketPivotArea.Hold);
        AppliedDrive = StraightDriveTraining.Brake;
        Map.ResetStageLayout(seed, stage, phase, soil);
        Map.ResetMachine();
        Map.Soil.Fee = soil;
        BindManualBucketLoad(manual);
        // Every skill starts with the same dynamic rig used at a combined handoff.
        // The wheel contacts supply the holding force while the tracks are parked.
        if (Rig.Chassis.isKinematic || Map.Machine.Find("base_link").GetComponent<ArticulationBody>().immovable ||
            Rig.Chassis.constraints != RigidbodyConstraints.None)
            throw new InvalidOperationException("Worksite policies require a free chassis and movable articulation root.");
        ResetObservationBaseline();
        var target = Map.DigZone.center;
        target.y = Map.SurfaceY(target);
        SetTravelTarget(target);
    }

    void Start()
    {
        Map = GetComponent<DigFillTrainingMap>();
        if (!Rig || !travelTarget || !float.IsFinite(bucketVolumeM3) || bucketVolumeM3 <= 0)
            throw new InvalidOperationException("Check mobile rig, Travel Target and bucket volume in the worksite scene.");
        ActiveLayoutSeed = layoutSeed != 0 ? layoutSeed : Guid.NewGuid().GetHashCode();
        Map.ResetTrialLayout(ActiveLayoutSeed);
        Map.Soil.Fee = feeEnabled ? new WorksiteFeeSoil(Map, ActiveLayoutSeed, feeEpisode, feeSettingsJson,
            WorksiteFeeSoil.ManualMaterial.PreviewDefaults) : null;
        BindManualBucketLoad(keyboardControl);
        ResetObservationBaseline();
        // The first travel observation refers to this layout's cut zone. The marker can be moved later.
        Vector3 cutCenter = Map.DigZone.center;
        cutCenter.y = Map.SurfaceY(cutCenter) + .05f;
        SetTravelTarget(cutCenter);
        UpdateDisplay();
    }

    // Only resets measurement origins. No change to the terrain, chassis or control state.
    public void ResetObservationBaseline()
    {
        baselineCut = Map.Soil.TerrainCutVolume;
        baselineFill = Map.Soil.TerrainFillVolume;
    }

    void BindManualBucketLoad(bool manual)
    {
        if (manual && !manualBucketLoad)
            manualBucketLoad = Map.Soil.gameObject.AddComponent<WorksiteBucketLoadSensor>();
        if (manualBucketLoad) manualBucketLoad.Bind(manual ? Map.Joints[2] : null);
    }

    public void SetTravelTarget(Vector3 worldPosition)
    {
        travelTarget.position = worldPosition;
        if (Rig) ResetPivotReference();
    }

    float GoalYaw()
    {
        var delta = travelTarget.position - Rig.Chassis.position;
        delta.y = 0;
        if (delta.sqrMagnitude <= StraightDriveTraining.DistanceTolerance * StraightDriveTraining.DistanceTolerance)
            return Rig.Heading;
        float bearing = Mathf.Atan2(delta.x, delta.z) * Mathf.Rad2Deg;
        if (directBearing) return bearing;
        return Mathf.Abs(Mathf.DeltaAngle(Rig.Heading, bearing)) > 90f ? bearing + 180f : bearing;
    }

    internal float LivePivotBearingErrorDegrees() => LivePivotBearingErrorDegrees(out _);

    internal float LivePivotBearingErrorDegrees(out bool hasDirection)
    {
        Vector3 delta = TravelTarget - Rig.Chassis.position;
        // An undefined direction at a coincident marker cannot satisfy heading alignment.
        float horizontalDistanceSquared = delta.x * delta.x + delta.z * delta.z;
        hasDirection = float.IsFinite(horizontalDistanceSquared) && horizontalDistanceSquared > 1e-12f;
        if (!hasDirection) return 180f;
        Vector3 forward = Rig.Chassis.transform.forward;
        return Mathf.Atan2(forward.z * delta.x - forward.x * delta.z,
                           forward.x * delta.x + forward.z * delta.z) * Mathf.Rad2Deg;
    }

    // The same FEE pivot actor can run on its own or be selected by the move policy.
    internal void WritePivotHeadingObservation(float[] values)
    {
        float radians = LivePivotBearingErrorDegrees() * Mathf.Deg2Rad;
        values[2] = Mathf.Sin(radians);
        values[3] = Mathf.Cos(radians);
        values[8] = Mathf.Clamp(3f * values[2], -1f, 1f);
        values[9] = values[3];
    }

    internal void ResetPivotReference()
    {
        lastTarget = travelTarget.position;
        PivotGoalYaw = GoalYaw();
        pivot.Begin(Rig, PivotGoalYaw, directBearing ? (Vector3?)lastTarget : null);
    }

    // A future controller can own the two commands with keyboardControl off in the Inspector.
    public void SetCommand(int driveAction, int jointAction, bool pivotOption = false)
    {
        if (driveAction < 0 || driveAction > (FeeEnabled ? BucketPivotArea.TrackRight : StraightDriveTraining.Reverse) ||
            jointAction < 0 || jointAction >= BucketPivotArea.ActionCount)
            throw new ArgumentOutOfRangeException("Unknown worksite command");
        // Pivot experts and the operator may reposition between swings. Swing wins a simultaneous request.
        separateTravelAndSwing = keyboardControl || pivotStage || pivotOption;
        driveCommand = separateTravelAndSwing && IsSwing(jointAction) ? StraightDriveTraining.Brake : driveAction;
        jointCommand = jointAction;
    }

    static bool IsSwing(int joint) => joint == BucketPivotArea.SwingPositive || joint == BucketPivotArea.SwingNegative;

    void Update()
    {
        if (!keyboardControl || !Application.isFocused || !Rig) return;
        int drive = StraightDriveTraining.Brake;
        if (Input.GetKey(KeyCode.UpArrow)) drive = StraightDriveTraining.Forward;
        else if (Input.GetKey(KeyCode.DownArrow)) drive = StraightDriveTraining.Reverse;
        else if (FeeEnabled && Input.GetKey(KeyCode.Z)) drive = BucketPivotArea.TrackLeft;
        else if (FeeEnabled && Input.GetKey(KeyCode.X)) drive = BucketPivotArea.TrackRight;
        int joint = 0;
        // Keep the last boom target while slewing, even if the operator still holds the boom key.
        if (Input.GetKey(KeyCode.LeftArrow)) joint = 7;
        else if (Input.GetKey(KeyCode.RightArrow)) joint = 8;
        else if (Input.GetKey(KeyCode.Q)) joint = 1;
        else if (Input.GetKey(KeyCode.A)) joint = 2;
        else if (Input.GetKey(KeyCode.W)) joint = 3;
        else if (Input.GetKey(KeyCode.S)) joint = 4;
        else if (Input.GetKey(KeyCode.E)) joint = 5;
        else if (Input.GetKey(KeyCode.D)) joint = 6;
        SetCommand(drive, drive >= BucketPivotArea.TrackLeft ? BucketPivotArea.Hold : joint);

        var camera = Camera.main;
        if (Input.GetMouseButtonDown(1) && camera &&
            Map.Surface.GetComponent<TerrainCollider>().Raycast(camera.ScreenPointToRay(Input.mousePosition), out var hit, 200f))
            SetTravelTarget(hit.point + Vector3.up * .04f);
    }

    void OnApplicationFocus(bool focused)
    {
        if (!focused && keyboardControl) SetCommand(StraightDriveTraining.Brake, 0);
    }

    void FixedUpdate()
    {
        if (!Rig) return;
        var soil = Map.Soil.Fee;
        soil?.BeginStep();
        if (lastTarget != travelTarget.position) ResetPivotReference();
        pivot.Tick(Time.fixedDeltaTime, FeeEnabled && AppliedDrive >= BucketPivotArea.TrackLeft);
        if (travelPendingStop && driveCommand == StraightDriveTraining.Brake)
        {
            var velocity = Vector3.ProjectOnPlane(Rig.Chassis.linearVelocity, Vector3.up);
            travelPendingStop = velocity.sqrMagnitude > StraightDriveTraining.SpeedTolerance * StraightDriveTraining.SpeedTolerance;
            if (FeeEnabled) travelPendingStop |= Mathf.Abs(Rig.Chassis.angularVelocity.y) > 3f * Mathf.Deg2Rad;
        }
        bool wantsSwing = IsSwing(jointCommand);
        if (swingPendingStop && !wantsSwing)
            swingPendingStop = Mathf.Abs(Rig.JointVelocity(3)) > BucketPivotArea.SwingStopSpeed;

        // Only wait for motion that was commanded. A planted bucket can move the chassis during a pivot.
        int drive = separateTravelAndSwing && swingPendingStop ? StraightDriveTraining.Brake : driveCommand;
        int joint = separateTravelAndSwing && travelPendingStop && wantsSwing ? BucketPivotArea.Hold : jointCommand;
        if (drive != StraightDriveTraining.Brake) travelPendingStop = true;
        if (IsSwing(joint)) swingPendingStop = true;
        bool allowBrakeRelease = !separateTravelAndSwing || !travelPendingStop;
        Rig.ApplyWorksiteCommand(drive, joint, Time.fixedDeltaTime, allowBrakeRelease,
            soil?.SwingRateDegS ?? BucketPivotArea.SwingRate,
            soil?.TrackTurnRateRadS ?? BucketPivotArea.LegacyTrackTurnRateRadS);
        soil?.ApplyTrackTurnAssist(Rig, drive);
        AppliedDrive = drive;
        if (!Application.isBatchMode && Time.unscaledTime >= nextDisplay)
        {
            UpdateDisplay();
            nextDisplay = Time.unscaledTime + .25f;
        }
    }

    void OnDisable()
    {
        travelPendingStop = false;
        swingPendingStop = false;
        SetCommand(StraightDriveTraining.Brake, 0);
        AppliedDrive = StraightDriveTraining.Brake;
        if (Rig && Map.Tracks) Rig.ApplyWorksiteCommand(driveCommand, jointCommand, 0f, allowBrakeRelease: false);
    }

    public void Observe(float[] values) => Observe(values, AppliedDrive, 1f);

    // Manual mode has no deadline; callers with an episode clock supply the remaining fraction.
    public void Observe(float[] values, int previousDriveAction, float remainingDigFraction)
    {
        if (values == null || values.Length != ActiveObservationCount)
            throw new ArgumentException($"Expected {ActiveObservationCount} worksite observations.", nameof(values));
        if (lastTarget != travelTarget.position) ResetPivotReference();

        Vector3 goal = travelTarget.position;
        goal.y = Rig.Chassis.position.y;
        StraightDriveTraining.Observe(Rig.Chassis, goal, GoalYaw(), previousDriveAction, values);
        pivot.Copy(values, StraightDriveTraining.ObservationCount);
        if (feeEnabled && pivotStage) WritePivotHeadingObservation(values);
        float load = Map.Soil.TrainingPayloadM3(); // Physical payload also exists on a flat navigation map.
        DigFillTrainingAgent.WriteObservations(Map, values, DigOffset, load / bucketVolumeM3,
            Map.VirtualGoal ? 0f : DigFillTrainingAgent.NormalizeVolume(Map.Soil.TerrainFillVolume - baselineFill, bucketVolumeM3),
            Map.VirtualGoal ? 0f : DigFillTrainingAgent.NormalizeVolume(Map.Soil.TerrainCutVolume - baselineCut, bucketVolumeM3),
            remainingDigFraction);
        // Worksite v1: A's old target-angle slot now records the actual signed swing speed command.
        values[DigOffset + 11] = Rig.SwingCommand;
        values[DigOffset + 22] = Map.VirtualGoal ? 0f : DigFillTrainingAgent.NormalizeVolume(Map.Soil.TrainingCutRemainingM3, bucketVolumeM3);
        values[DigOffset + 23] = Map.VirtualGoal ? 0f : DigFillTrainingAgent.NormalizeVolume(Map.Soil.TrainingFillRemainingM3, bucketVolumeM3);
        WriteGrid(true, Map.DigZone, values, CutGridOffset);
        if (Map.VirtualGoal)
        {
            Array.Clear(values, DigOffset + 15, 3); // No B in navigation: reserve its tip offset and grid slots.
            Array.Clear(values, FillGridOffset, 3 * GridSide * GridSide);
        }
        else WriteGrid(false, Map.FillZone, values, FillGridOffset);
        Map.Soil.Fee?.WriteObservation(values);
    }

    void WriteGrid(bool cut, Bounds zone, float[] values, int offset)
    {
        if (!Map.VirtualGoal) Map.Soil.WriteRemainingGridM3(cut, GridSide, cellVolumes, 0);
        var toLocal = Quaternion.Inverse(Quaternion.Euler(0, Rig.Heading, 0));
        for (int i = 0; i < cellVolumes.Length; i++)
        {
            var center = zone.min + new Vector3((i % GridSide + .5f) * zone.size.x / GridSide, 0,
                (i / GridSide + .5f) * zone.size.z / GridSide);
            var local = toLocal * (center - Rig.Chassis.position);
            values[offset++] = local.x / 8f;
            values[offset++] = local.z / 8f;
            values[offset++] = Map.VirtualGoal ? 0f : cellVolumes[i] / bucketVolumeM3;
        }
    }

    internal void ObserveFinalNavigation(float[] values, float remaining)
    {
        Observe(values, AppliedDrive, remaining);
        var marker = TravelTarget;
        var offset = Map.Machine.InverseTransformDirection(marker - Map.Tip.position) / 8f;
        values[50] = offset.x;
        values[51] = offset.y;
        values[52] = offset.z;
        Array.Clear(values, 53, 6);
        Array.Clear(values, 60, FillGridOffset + 3 * GridSide * GridSide - 60);
        var toLocal = Quaternion.Inverse(Quaternion.Euler(0f, Rig.Heading, 0f));
        for (int i = 0; i < GridSide * GridSide; i++)
        {
            var p = marker + new Vector3(i % GridSide - 1.5f, 0f, i / GridSide - 1.5f) * (2.9f / GridSide);
            var local = toLocal * (p - Rig.Chassis.position);
            values[CutGridOffset + 3 * i] = local.x / 8f;
            values[CutGridOffset + 3 * i + 1] = local.z / 8f;
        }
    }

    void UpdateDisplay()
    {
        payloadLitres = Map.Soil.TrainingPayloadM3() * 1000f;
        cutLitres = Map.VirtualGoal ? 0f : (float)Map.Soil.TrainingCutRemainingM3 * 1000f;
        fillLitres = Map.VirtualGoal ? 0f : (float)Map.Soil.TrainingFillRemainingM3 * 1000f;
    }

    void OnGUI()
    {
        if (!Rig || Application.isBatchMode) return;
        GUILayout.BeginArea(new Rect(12, 12, Mathf.Min(455f, Screen.width - 24f), Screen.height - 24f));
        GUILayout.BeginVertical(GUI.skin.box, GUILayout.ExpandHeight(false));
        GUILayout.Label($"버킷 {payloadLitres:F1} L    남은 절토 {cutLitres:F0} L    남은 성토 {fillLitres:F0} L");
        if (PreviewWorker && PreviewWorker.PreviewStatistics is WorksitePreviewStatistics stats)
        {
            GUILayout.Label("시연  ·  날 접촉 평균 반력 / 보상 / A 굴착량 / B 순성토량");
            GUILayout.Label(stats.CurrentText);
            GUILayout.Label(stats.MeanText);
        }
        if (CanEditManualSoil)
            GUILayout.Label($"누적 굴착량    A 안 {Map.Soil.TrainingInsideCutM3 * 1000:F1} L    A 밖 {Map.Soil.TrainingOutsideCutM3 * 1000:F1} L");
        if (keyboardControl)
        {
            GUILayout.Label("↑ 전진   ↓ 후진   ← → 정차 후 스윙   |   땅 우클릭: 이동 목표 표시");
            GUILayout.Label("관절 − / +    붐 Q / A    암 W / S    버킷 E / D");
            if (FeeEnabled) GUILayout.Label("하부 궤도 제자리 회전    Z 왼쪽 / X 오른쪽");
        }
        GUILayout.Label($"통합 관측 {ActiveObservationCount}개   |   배치 시드 {ActiveLayoutSeed}");
        if (manualBucketLoad && manualBucketLoad.enabled)
        {
            GUILayout.Label($"버킷 전체 · 지반 수직반력 (↑)   {manualBucketLoad.VerticalForceN:N0} N");
            GUILayout.Label($"붐 목표각 {Rig.JointTarget(0):F2}°    실제각 {Rig.JointAngle(0):F2}°");
        }
        if (Map.Soil.Fee is WorksiteFeeSoil f)
        {
            GUILayout.Label($"FEE {f.ProfileName}   γ {f.UnitWeightKnM3:F2} kN/m³   c {f.CohesionPa / 1000f:F2} kPa   φ {f.FrictionDeg:F1}°   δ {f.InterfaceFrictionRad:F3} rad");
            GUILayout.Label($"날 접촉 실측 {f.MeasuredForce.magnitude:F0} N   추가 전단 모델 {f.AddedShearN:F0} N");
            if (!Map.VirtualGoal)
            {
                string rakeReference = f.HorizontalFailureReference ? "수평" : "지표";
                GUILayout.Label(f.HasContactAngles
                    ? $"날 각도 α ({rakeReference} 기준) {f.ContactRakeDeg:F1}°   지표 경사 {f.SurfaceSlopeDeg:+0.0;-0.0;0.0}°"
                    : $"날 각도 α ({rakeReference} 기준) —   지표 경사 —");
                if (f.HasContactAngles)
                    GUILayout.Label($"Nγ {f.GravityFactor:F2}    Nc {f.CohesionFactor:F2}    Nq {f.SurchargeFactor:F2}    β {f.FailureAngleDeg:F1}°");
            }
            GUILayout.Label($"절삭 방향 가용 {f.AvailableN:F0} N   파괴 필요 {f.RequiredN:F0} N");
            var j = Map.Joints;
            GUILayout.Label($"관절 토크 (kN·m)    붐 {j[0].driveForce[0] / 1000f:F1}    암 {j[1].driveForce[0] / 1000f:F1}    " +
                            $"버킷 {j[2].driveForce[0] / 1000f:F1}    스윙 {j[3].driveForce[0] / 1000f:F1}");
            GUILayout.Label(Map.VirtualGoal ? "단단한 주행 지면" : f.Yielded ? "지반 파괴 하중 도달" : "지반 파괴 대기");
        }
        if (pivotStage && FeeEnabled)
            GUILayout.Label($"하부 차체와 목적지 방향 오차 {Mathf.Abs(LivePivotBearingErrorDegrees()):F2}°    성공 기준 {WorksiteStageEpisode.FeeHeadingTolerance:F1}° 이내 {WorksiteStageEpisode.FeeHeadingHoldSeconds:0}초 유지");
        else if (pivotStage)
            GUILayout.Label($"뒷면 접촉 {(Rig.BucketRearGrounded ? "●" : "○")}   날 접촉 {(Rig.BucketTeethGrounded ? "●" : "○")}   뒷면 단독 지지 {(Rig.BucketRearOnlySupported ? "●" : "○")}");
        GUILayout.EndVertical();
        GUILayout.EndArea();
    }

    void OnDrawGizmosSelected()
    {
        if (!Rig) return;
        DrawGrid(Map.DigZone, Color.yellow);
        if (!Map.VirtualGoal) DrawGrid(Map.FillZone, Color.cyan);
    }

    void DrawGrid(Bounds zone, Color color)
    {
        Gizmos.color = color;
        for (int z = 0; z < GridSide; z++)
            for (int x = 0; x < GridSide; x++)
            {
                float dx = zone.size.x / GridSide, dz = zone.size.z / GridSide;
                var center = new Vector3(zone.min.x + (x + .5f) * dx, 0, zone.min.z + (z + .5f) * dz);
                center.y = Map.Surface.SampleHeight(center) + Map.Surface.transform.position.y + .04f;
                Gizmos.DrawWireCube(center, new Vector3(dx, 0f, dz));
            }
    }
}
