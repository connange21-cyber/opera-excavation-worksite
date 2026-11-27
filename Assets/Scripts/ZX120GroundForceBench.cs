using System.Collections.Generic;
using UnityEngine;

// Reads the preceding solver step before GroundForcePlate clears its next impulse accumulator.
[DefaultExecutionOrder(-9000)]
public sealed class ZX120GroundForceBench : MonoBehaviour
{
    public GameObject machine;
    public GroundForcePlate plate;

    public struct StageResult
    {
        public string Label;
        public bool Settled;
        public float BoomTargetDegrees, PeakSpeedDegS, MeanVerticalForceN, ContactFraction;
        public Vector3 MeanDriveTorqueNm, MeanAnglesDegrees;
    }

    enum Phase { Initializing, Aligning, Idle, Zero, Half, One, Two, Unload, Complete, Manual, Fault }
    struct Sample
    {
        public Vector3 angles, torques;
        public float peakSpeed, force;
        public bool touching;
        public bool unloadedTouch;
    }

    // Gravity-supported free pose near the original ZX120 plate test's touchdown.
    public const float ZeroTargetDegrees = -37.745256f;
    const float ArmTarget = 95f;
    const float BucketTarget = 65f;
    const float SampleSeconds = 1f;
    const float MinimumHold = 2.5f;
    const float MaximumHold = 12f;
    const float SpeedLimit = 0.2f; // deg/s for the whole sampling window
    const float TouchForce = 20f;
    const float ZeroGapLimit = 0.000005f;

    public bool Ready { get; private set; }
    public bool Running => Ready && (phase == Phase.Zero || phase == Phase.Half || phase == Phase.One ||
                                     phase == Phase.Two || phase == Phase.Unload);
    public bool SequenceComplete { get; private set; }
    public string Stage { get; private set; } = "Initializing";
    public string Failure { get; private set; } = "";
    public float BoomTargetDegrees { get; private set; } = ZeroTargetDegrees;
    public float ArmTargetDegrees => ArmTarget;
    public float BucketTargetDegrees => BucketTarget;
    public Vector3 ActualAnglesDegrees { get; private set; }
    public Vector3 DriveTorqueNm { get; private set; }
    public float GroundVerticalForceN { get; private set; }
    public float ContactGapM => plate ? plate.MinTopSeparationM : float.NaN;
    public IReadOnlyList<StageResult> Results => results;

    readonly List<StageResult> results = new List<StageResult>();
    readonly Queue<Sample> window = new Queue<Sample>();
    ArticulationBody boom, arm, bucket;
    BoxCollider plateCollider;
    Phase phase;
    float elapsed, stableTime, adjustmentTime;
    bool configured;

    void Awake()
    {
        if (!machine || !plate || !(plateCollider = plate.GetComponent<BoxCollider>()))
        {
            Fail("Missing ZX120 or force plate in this scene.");
            return;
        }
        // All isolation changes are confined to the scene's runtime instance.
        machine.SetActive(false);
        foreach (var component in machine.GetComponentsInChildren<Behaviour>(true))
        {
            // The prefab aims cylinder barrels and locates the rods with native
            // constraints. The bucket's four-bar uses an Animator, Animation
            // Rigging constraints and IKFix to follow the driven bucket.
            bool linkage = component is Animator || component is UnityEngine.Animations.IConstraint
                || component is IKFix || component.GetType().Namespace == "UnityEngine.Animations.Rigging";
            if (!(component is ArticulationBody) && !linkage) component.enabled = false;
        }
        // Collision messages can reach disabled MonoBehaviours. This rig has
        // no excavation terrain manager, so remove its runtime soil callbacks.
        foreach (var digger in machine.GetComponentsInChildren<BucketRocks>(true))
            Destroy(digger);
        foreach (var wheel in machine.GetComponentsInChildren<WheelCollider>(true))
            wheel.enabled = false;
        var swing = machine.transform.Find("base_link/body_link");
        if (!swing || !(boom = FindJoint(swing, "boom_link")) ||
            !(arm = FindJoint(boom.transform, "arm_link")) || !(bucket = FindJoint(arm.transform, "bucket_link")))
        {
            Fail("The test requires the original ZX120 boom, arm and bucket joints.");
            return;
        }
        foreach (var link in machine.GetComponentsInChildren<ArticulationBody>(true))
            link.useGravity = true;

        SetTarget(boom, ZeroTargetDegrees);
        SetTarget(arm, ArmTarget);
        SetTarget(bucket, BucketTarget);
        var swingJoint = swing.GetComponent<ArticulationBody>();
        if (swingJoint) SetTarget(swingJoint, 0);
        machine.SetActive(true);
        var root = boom;
        foreach (var ancestor in boom.GetComponentsInParent<ArticulationBody>())
            if (ancestor.isRoot) root = ancestor;
        root.immovable = true;
        plate.Configure(bucket);
        // Seed the three active axes near free equilibrium, so Play opens in the
        // test pose. The raw solver readings still determine when it is ready.
        var starts = new List<int>();
        var positions = new List<float>();
        root.GetDofStartIndices(starts);
        root.GetJointPositions(positions);
        positions[starts[boom.index]] = -0.60848104f;
        positions[starts[arm.index]] = 1.66148256f;
        positions[starts[bucket.index]] = 1.13459790f;
        root.SetJointPositions(positions);

        // Retain original geometry for mass properties. Only the physical bucket can
        // react against the plate; suppress self contacts and kinematic tool markers.
        var colliders = machine.GetComponentsInChildren<Collider>();
        for (int i = 0; i < colliders.Length; ++i)
        {
            var c = colliders[i];
            if (!c.enabled || c.isTrigger) continue;
            Physics.IgnoreCollision(plateCollider, c, true);
            for (int j = i + 1; j < colliders.Length; ++j)
                if (colliders[j].enabled && !colliders[j].isTrigger) Physics.IgnoreCollision(c, colliders[j], true);
        }
        configured = true;
    }

    static ArticulationBody FindJoint(Transform parent, string path)
    {
        var child = parent.Find(path);
        return child ? child.GetComponent<ArticulationBody>() : null;
    }

    static void SetTarget(ArticulationBody joint, float degrees)
    {
        var drive = joint.xDrive;
        drive.target = degrees;
        drive.targetVelocity = 0;
        joint.xDrive = drive;
    }

    public void BeginSequence()
    {
        if (!Ready || phase == Phase.Fault) return;
        results.Clear();
        SequenceComplete = false;
        Failure = "";
        ChangeBoom(ZeroTargetDegrees);
        Hold(Phase.Zero, "Zero touch");
    }

    public void SetManualBoomDegrees(float degrees)
    {
        if (!Ready || phase == Phase.Fault) return;
        Hold(Phase.Manual, "Manual");
        ChangeBoom(degrees);
    }

    void ChangeBoom(float degrees)
    {
        var drive = boom.xDrive;
        BoomTargetDegrees = Mathf.Clamp(degrees, drive.lowerLimit, drive.upperLimit);
        SetTarget(boom, BoomTargetDegrees);
    }

    void FixedUpdate()
    {
        if (!configured || phase == Phase.Fault) return;
        float dt = Time.fixedDeltaTime;
        elapsed += dt;
        ActualAnglesDegrees = new Vector3(boom.jointPosition[0], arm.jointPosition[0], bucket.jointPosition[0]) * Mathf.Rad2Deg;
        DriveTorqueNm = new Vector3(boom.driveForce[0], arm.driveForce[0], bucket.driveForce[0]);
        var speed = new Vector3(boom.jointVelocity[0], arm.jointVelocity[0], bucket.jointVelocity[0]) * Mathf.Rad2Deg;
        float peak = Mathf.Max(Mathf.Abs(speed.x), Mathf.Max(Mathf.Abs(speed.y), Mathf.Abs(speed.z)));
        GroundVerticalForceN = plate.VerticalForceN;
        if (!Finite(ActualAnglesDegrees) || !Finite(DriveTorqueNm) || !Finite(speed) || !Finite(GroundVerticalForceN))
        {
            Fail("Physics returned a non-finite angle, velocity or load.");
            return;
        }

        if (phase == Phase.Initializing)
        {
            PositionPlate();
            if (phase == Phase.Fault) return;
            stableTime = peak < 0.002f ? stableTime + dt : 0;
            if (stableTime >= SampleSeconds)
            {
                foreach (var c in bucket.GetComponentsInChildren<Collider>())
                    if (c.enabled && plate.Accepts(c))
                        Physics.IgnoreCollision(plateCollider, c, false);
                stableTime = 0;
                Hold(Phase.Aligning, "Setting zero contact");
            }
            else if (elapsed > 35f) Fail("ZX120 did not settle under its own weight.");
            return;
        }
        if (phase == Phase.Aligning)
        {
            AlignZeroTouch(dt, peak);
            return;
        }
        if (!Running) return;
        window.Enqueue(new Sample { angles = ActualAnglesDegrees, torques = DriveTorqueNm, peakSpeed = peak,
            force = GroundVerticalForceN, touching = plate.ContactPairs > 0, unloadedTouch = IsUnloadedTouch() });
        int count = Mathf.Max(1, Mathf.CeilToInt(SampleSeconds / dt));
        while (window.Count > count) window.Dequeue();
        if (elapsed < MinimumHold || window.Count < count) return;
        var result = WindowResult();
        if (!result.Settled && elapsed < MaximumHold) return;
        results.Add(result);
        if (!result.Settled)
        {
            Fail(Stage + " did not settle. Last sampling window retained.");
            return;
        }

        switch (phase)
        {
            case Phase.Zero: ChangeBoom(ZeroTargetDegrees + 0.5f); Hold(Phase.Half, "+0.5 deg"); break;
            case Phase.Half: ChangeBoom(ZeroTargetDegrees + 1f); Hold(Phase.One, "+1.0 deg"); break;
            case Phase.One: ChangeBoom(ZeroTargetDegrees + 2f); Hold(Phase.Two, "+2.0 deg"); break;
            case Phase.Two: ChangeBoom(ZeroTargetDegrees); Hold(Phase.Unload, "Return to zero"); break;
            case Phase.Unload: Hold(Phase.Complete, "Complete"); SequenceComplete = true; break;
        }
    }

    void PositionPlate()
    {
        Bounds bounds = default;
        bool found = false;
        foreach (var c in bucket.GetComponentsInChildren<Collider>())
        {
            if (!c.enabled || !plate.Accepts(c) || Physics.GetIgnoreLayerCollision(c.gameObject.layer, plate.gameObject.layer)) continue;
            if (found) bounds.Encapsulate(c.bounds);
            else bounds = c.bounds;
            found = true;
        }
        if (!found) { Fail("No physical bucket shell colliders found."); return; }
        var surface = plateCollider.bounds;
        var offset = new Vector3(bounds.center.x - surface.center.x, bounds.min.y - 0.001f - surface.max.y,
            bounds.center.z - surface.center.z);
        plate.transform.position += offset;
        Physics.SyncTransforms();
        plate.Clear();
    }

    bool IsUnloadedTouch() => GroundVerticalForceN == 0f && Mathf.Abs(ContactGapM) <= ZeroGapLimit;

    void AlignZeroTouch(float dt, float peakSpeed)
    {
        stableTime = IsUnloadedTouch() && peakSpeed < 0.002f ? stableTime + dt : 0;
        if (stableTime >= MinimumHold)
        {
            Ready = true;
            Hold(Phase.Idle, "Zero touch");
            return;
        }
        if (elapsed > 25f)
        {
            Fail($"Could not establish unloaded contact. Gap {ContactGapM * 1000:F3} mm, load {GroundVerticalForceN:F3} N.");
            return;
        }
        if (elapsed < adjustmentTime || IsUnloadedTouch()) return;
        adjustmentTime = elapsed + 0.20f;
        // Contact callbacks start inside PhysX's contact offset even with a gap.
        // Approach from below using actual separation, then lock the plate once.
        // A one-micrometre nonpenetrating bias avoids solver chatter at tangency.
        float shift = float.IsNaN(ContactGapM) ? 0.001f : ContactGapM - 0.000001f;
        if (GroundVerticalForceN > 0f) shift = Mathf.Min(shift, -0.000001f);
        plate.transform.position += Vector3.up * Mathf.Clamp(shift, -0.002f, 0.002f);
        Physics.SyncTransforms();
    }

    static bool Finite(float n) => !float.IsNaN(n) && !float.IsInfinity(n);
    static bool Finite(Vector3 v) => Finite(v.x) && Finite(v.y) && Finite(v.z);

    StageResult WindowResult()
    {
        var r = new StageResult { Label = Stage, BoomTargetDegrees = BoomTargetDegrees };
        bool allUnloadedTouch = true;
        foreach (var p in window)
        {
            r.MeanAnglesDegrees += p.angles;
            r.MeanDriveTorqueNm += p.torques;
            r.MeanVerticalForceN += p.force;
            r.PeakSpeedDegS = Mathf.Max(r.PeakSpeedDegS, p.peakSpeed);
            if (p.touching) r.ContactFraction++;
            allUnloadedTouch &= p.unloadedTouch;
        }
        float n = window.Count;
        r.MeanAnglesDegrees /= n; r.MeanDriveTorqueNm /= n;
        r.MeanVerticalForceN /= n; r.ContactFraction /= n;
        bool zero = phase == Phase.Zero || phase == Phase.Unload;
        bool support = zero ? allUnloadedTouch : r.ContactFraction >= 0.95f && r.MeanVerticalForceN >= TouchForce;
        r.Settled = r.PeakSpeedDegS <= SpeedLimit && support;
        return r;
    }

    void Hold(Phase next, string label)
    {
        phase = next; Stage = label; elapsed = 0; window.Clear();
    }

    void Fail(string why)
    {
        Failure = why; SequenceComplete = true;
        Hold(Phase.Fault, "Test stopped");
        Debug.LogError("ZX120 ground force test: " + why, this);
    }

    void OnGUI()
    {
        var saved = GUI.matrix;
        bool wasEnabled = GUI.enabled;
        float scale = Mathf.Min(1f, Mathf.Min(Screen.width / 510f, Screen.height / 535f));
        GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1));
        GUILayout.BeginArea(new Rect(10, 10, 485, 505), GUI.skin.box);
        GUILayout.Label("ZX120  |  GROUND CONTACT TEST");
        GUILayout.Label("Fixed base   /   rigid plate   /   gravity on");
        GUILayout.Space(3);
        GUILayout.Label("Stage: " + Stage + (Running ? "   " + elapsed.ToString("0.0") + " s" : ""));
        GUILayout.Label($"Plate load (raw, + down)    {GroundVerticalForceN:N3} N");
        string contactGap = float.IsNaN(ContactGapM) ? "no contact reported" : $"{1000f * ContactGapM:F3} mm";
        GUILayout.Label("Bucket to plate gap    " + contactGap);
        float extraDegrees = BoomTargetDegrees - ZeroTargetDegrees;
        GUILayout.Label($"Boom command from zero    {extraDegrees * Mathf.Deg2Rad:F5} rad   ({extraDegrees:F2}°)");
        GUILayout.Label("Joint drive torque (signed, N·m)");
        GUILayout.Label($"Boom  {DriveTorqueNm.x:N0}       Arm  {DriveTorqueNm.y:N0}       Bucket  {DriveTorqueNm.z:N0}");
        GUILayout.Label($"Target (deg)     {BoomTargetDegrees:F2}      {ArmTarget:F2}      {BucketTarget:F2}");
        GUILayout.Label($"Actual (deg)     {ActualAnglesDegrees.x:F2}      {ActualAnglesDegrees.y:F2}      {ActualAnglesDegrees.z:F2}");
        GUILayout.Space(3);
        GUI.enabled = wasEnabled && Ready && phase != Phase.Fault;
        GUILayout.BeginHorizontal();
        if (GUILayout.Button("Raise 0.5°")) SetManualBoomDegrees(BoomTargetDegrees - 0.5f);
        if (GUILayout.Button("Lower 0.5°")) SetManualBoomDegrees(BoomTargetDegrees + 0.5f);
        if (GUILayout.Button("Return to 0 rad")) SetManualBoomDegrees(ZeroTargetDegrees);
        if (GUILayout.Button("Run test")) BeginSequence();
        GUILayout.EndHorizontal();
        GUI.enabled = wasEnabled;
        GUILayout.Space(4);
        GUILayout.Label("Settled stage means over 1 s");
        GUILayout.BeginHorizontal();
        Cell("Stage", 97); Cell("x (rad)", 57); Cell("Plate N", 68); Cell("Boom N·m", 80); Cell("Arm N·m", 75); Cell("Bkt N·m", 72);
        GUILayout.EndHorizontal();
        foreach (var r in results)
        {
            GUILayout.BeginHorizontal();
            Cell(r.Label + (r.Settled ? "" : "*"), 97);
            Cell(((r.BoomTargetDegrees - ZeroTargetDegrees) * Mathf.Deg2Rad).ToString("F5"), 57);
            Cell(r.MeanVerticalForceN.ToString("F2"), 68);
            Cell(r.MeanDriveTorqueNm.x.ToString("F0"), 80); Cell(r.MeanDriveTorqueNm.y.ToString("F0"), 75);
            Cell(r.MeanDriveTorqueNm.z.ToString("F0"), 72);
            GUILayout.EndHorizontal();
        }
        if (!string.IsNullOrEmpty(Failure)) GUILayout.Label(Failure);
        GUILayout.EndArea();
        GUI.matrix = saved;
    }

    static void Cell(string text, float width) => GUILayout.Label(text, GUILayout.Width(width));
}
