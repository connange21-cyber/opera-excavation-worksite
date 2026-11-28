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
    [Tooltip("0 picks a layout on Play. Use a nonzero seed to repeat a layout.")]
    [SerializeField] int layoutSeed;

    public DigFillTrainingMap Map { get; private set; }
    public BucketPivotArea Rig => Map ? Map.Rig : null;
    public int ActiveLayoutSeed { get; private set; }
    double baselineCut, baselineFill;
    readonly float[] cellVolumes = new float[GridSide * GridSide];
    float payloadLitres, cutLitres, fillLitres, nextDisplay;
    int driveCommand, jointCommand, appliedDrive;
    readonly BucketPivotTraining.WorksitePivotObservations pivot = new();
    Vector3 lastTarget;
    bool directBearing;
    bool showPivotContacts;

    internal float BucketVolumeM3 => bucketVolumeM3;
    internal Vector3 TravelTarget => travelTarget.position;
    internal float PivotGoalYaw { get; private set; }

    // Start a new physical episode; called exactly once, never between two skills of the same episode.
    public void BeginStage(int seed, string stage, int phase, bool manual = false)
    {
        if (!Map || !Rig) throw new InvalidOperationException("Wait for the worksite to start before creating a stage.");
        keyboardControl = manual;
        showPivotContacts = stage == "pivot";
        directBearing = true;
        ActiveLayoutSeed = seed;
        SetCommand(StraightDriveTraining.Brake, BucketPivotArea.Hold);
        appliedDrive = StraightDriveTraining.Brake;
        Map.ResetStageLayout(seed, stage, phase);
        Map.ResetMachine();
        // Every skill starts with the same dynamic rig used at a combined handoff.
        // Neutral tracks still use the ordinary wheel-contact brake and release it on swing.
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

    internal void ResetPivotReference()
    {
        lastTarget = travelTarget.position;
        PivotGoalYaw = GoalYaw();
        pivot.Begin(Rig, PivotGoalYaw, directBearing ? (Vector3?)lastTarget : null);
    }

    // A future controller can own the two commands with keyboardControl off in the Inspector.
    public void SetCommand(int driveAction, int jointAction)
    {
        if (driveAction < 0 || driveAction >= StraightDriveTraining.ActionCount ||
            jointAction < 0 || jointAction >= BucketPivotArea.ActionCount)
            throw new ArgumentOutOfRangeException("Unknown worksite command");
        driveCommand = driveAction;
        jointCommand = jointAction;
    }

    void Update()
    {
        if (!keyboardControl || !Application.isFocused || !Rig) return;
        int drive = StraightDriveTraining.Brake;
        if (Input.GetKey(KeyCode.UpArrow)) drive = StraightDriveTraining.Forward;
        else if (Input.GetKey(KeyCode.DownArrow)) drive = StraightDriveTraining.Reverse;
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
        SetCommand(drive, joint);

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
        // A pivot manoeuvre may include track motion; preserve its heading and lift history between decisions.
        if (lastTarget != travelTarget.position) ResetPivotReference();
        pivot.Tick(Time.fixedDeltaTime);
        Rig.ApplyWorksiteCommand(driveCommand, jointCommand, Time.fixedDeltaTime);
        appliedDrive = driveCommand;
        if (!Application.isBatchMode && Time.unscaledTime >= nextDisplay)
        {
            UpdateDisplay();
            nextDisplay = Time.unscaledTime + .25f;
        }
    }

    void OnDisable()
    {
        SetCommand(StraightDriveTraining.Brake, 0);
        appliedDrive = StraightDriveTraining.Brake;
        if (Rig && Map.Tracks) Rig.ApplyWorksiteCommand(driveCommand, jointCommand, 0f);
    }

    public void Observe(float[] values) => Observe(values, appliedDrive, 1f);

    // Manual mode has no deadline; callers with an episode clock supply the remaining fraction.
    public void Observe(float[] values, int previousDriveAction, float remainingDigFraction)
    {
        if (values == null || values.Length != ObservationCount)
            throw new ArgumentException($"Expected {ObservationCount} worksite observations.", nameof(values));
        if (lastTarget != travelTarget.position) ResetPivotReference();

        Vector3 goal = travelTarget.position;
        goal.y = Rig.Chassis.position.y;
        StraightDriveTraining.Observe(Rig.Chassis, goal, GoalYaw(), previousDriveAction, values);
        pivot.Copy(values, StraightDriveTraining.ObservationCount);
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

    void UpdateDisplay()
    {
        payloadLitres = Map.Soil.TrainingPayloadM3() * 1000f;
        cutLitres = Map.VirtualGoal ? 0f : (float)Map.Soil.TrainingCutRemainingM3 * 1000f;
        fillLitres = Map.VirtualGoal ? 0f : (float)Map.Soil.TrainingFillRemainingM3 * 1000f;
    }

    void OnGUI()
    {
        if (!Rig || Application.isBatchMode) return;
        GUILayout.BeginArea(new Rect(12, 12, 455, 150), GUI.skin.box);
        GUILayout.Label($"버킷 {payloadLitres:F1} L    남은 절토 {cutLitres:F0} L    남은 성토 {fillLitres:F0} L");
        if (keyboardControl)
        {
            GUILayout.Label("↑ 전진   ↓ 후진   ← → 스윙   |   땅 우클릭: 이동 목표 표시");
            GUILayout.Label("관절 − / +    붐 Q / A    암 W / S    버킷 E / D");
        }
        GUILayout.Label($"통합 관측 {ObservationCount}개   |   배치 시드 {ActiveLayoutSeed}");
        if (showPivotContacts)
            GUILayout.Label($"뒷면 접촉 {(Rig.BucketRearGrounded ? "●" : "○")}   날 접촉 {(Rig.BucketTeethGrounded ? "●" : "○")}   뒷면 단독 지지 {(Rig.BucketRearOnlySupported ? "●" : "○")}");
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
