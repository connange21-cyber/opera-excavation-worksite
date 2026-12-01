using System;
using System.Collections.Generic;
using System.Linq;
using UnityEngine;

// Attached to bucket_inner so its actual support collider supplies the ground-contact signal.
public sealed class BucketPivotArea : MonoBehaviour
{
    public const int JointCount = 4, ActionCount = 9;
    public const int TrackLeft = 3, TrackRight = 4;
    public const int Hold = 0, BoomPress = 1, BoomLift = 2, ArmPlus = 3, ArmMinus = 4,
                     BucketPlus = 5, BucketMinus = 6, SwingPositive = 7, SwingNegative = 8;
    public const float StartBoom = -27f, PressLimit = 7f;
    public const float BoomRate = 14f, ArmRate = 12f, BucketRate = 14f, SwingRate = 7f;
    internal const float SwingStopSpeed = 1f; // degrees per second
    internal const float LegacyTrackTurnRateRadS = .6f;
    static readonly float[] InitialAngles = { StartBoom, 95f, 65f, 0f };
    static readonly float[] MinimumTargets = { -46f, 80f, 50f };
    static readonly float[] MaximumTargets = { PressLimit, 110f, 80f };
    static readonly float[] Rates = { BoomRate, ArmRate, BucketRate };

    public Rigidbody Chassis { get; private set; }
    public int GroundedCount => grip.GroundedCount;
    public bool FrontRaised => !wheels[4].isGrounded && !wheels[5].isGrounded &&
                               wheels[0].isGrounded && wheels[1].isGrounded;
    public bool BucketGrounded => floorContacts.Count > 0;
    public bool BucketRearGrounded => (floorFaces & FloorFace.Rear) != 0;
    public bool BucketTeethGrounded => (floorFaces & FloorFace.Teeth) != 0;
    public bool BucketRearOnlySupported => floorFaces == (FloorFace.Rear | FloorFace.UpwardLoad);
    public float Heading => Mathf.Atan2(Chassis.transform.forward.x, Chassis.transform.forward.z) * Mathf.Rad2Deg;
    // Left and right wheel mounts on each axle are at the same height in chassis space.
    // The world-space axle's vertical component equals the wheel height difference / axle width.
    public float SideTiltDegrees => Mathf.Asin(Mathf.Clamp01(Mathf.Abs(Chassis.transform.right.y))) * Mathf.Rad2Deg;
    public float FrontClearance => .5f * (WheelClearance(wheels[4]) + WheelClearance(wheels[5]));
    public float FrontTrackHeight => .5f * (wheels[4].transform.position.y + wheels[5].transform.position.y);
    public float SwingCommand
    {
        get
        {
            float target = joints[3].xDrive.targetVelocity;
            return target > 0f ? 1f : target < 0f ? -1f : 0f;
        }
    }
    public float MaxTrackMotorTorque => wheels.Max(w => Mathf.Abs(w.motorTorque));

    ArticulationBody[] joints;
    WheelCollider[] wheels; // Sorted rear, middle, front.
    DiffDriveController tracks;
    TrackGroundGrip grip;
    Collider floor;
    DigFillTrainingMap soilMap;
    float floorHeight, swingHoldStiffness;
    [Flags] enum FloorFace { None = 0, Rear = 1, Teeth = 2, Other = 4, UpwardLoad = 8 }
    readonly Dictionary<Collider, FloorFace> floorContacts = new();
    FloorFace floorFaces;
    BucketRocks bucketGeometry;

    float WheelClearance(WheelCollider wheel)
    {
        Vector3 point = wheel.transform.position;
        return point.y - wheel.radius - (soilMap ? soilMap.SurfaceY(point) : floorHeight);
    }

    internal static BucketPivotArea BindSoilMap(DigFillTrainingMap map)
    {
        var machine = map.Machine;
        var area = map.Bucket.Find("bucket_inner").gameObject.AddComponent<BucketPivotArea>();
        area.bucketGeometry = area.GetComponent<BucketRocks>();
        area.Chassis = machine.GetComponent<Rigidbody>();
        area.tracks = map.Tracks;
        area.grip = machine.GetComponent<TrackGroundGrip>();
        var mount = machine.GetComponent<FixedJoint>();
        var root = machine.Find("base_link").GetComponent<ArticulationBody>();
        if (!area.Chassis || !area.tracks || !area.grip || !mount || mount.connectedArticulationBody != root)
            throw new InvalidOperationException("The worksite requires the ZX120 track rig coupled to base_link.");
        mount.connectedMassScale = mount.massScale;
        area.Chassis.constraints &= ~RigidbodyConstraints.FreezeRotationY;
        area.floor = map.Surface.GetComponent<TerrainCollider>();
        area.soilMap = map;
        area.joints = map.Joints;
        area.swingHoldStiffness = area.joints[3].xDrive.stiffness;
        area.wheels = machine.GetComponentsInChildren<WheelCollider>()
            .OrderBy(w => machine.InverseTransformPoint(w.transform.position).z).ToArray();
        if (area.wheels.Length != 6) throw new InvalidOperationException("Expected six ZX120 track contact wheels.");
        return area;
    }

    public static BucketPivotArea Create(GameObject prefab, Transform inactive, Transform parent, Vector3 origin, Collider ground,
                                         float startYaw = 0f, bool straightDrivePose = false)
    {
        var machine = Instantiate(prefab, inactive);
        try
        {
            var root = machine.transform.Find("base_link").GetComponent<ArticulationBody>();
            var swing = root.transform.Find("body_link");
            var boom = swing.Find("boom_link");
            var arm = boom.Find("arm_link");
            var bucket = arm.Find("bucket_link");
            var area = bucket.Find("bucket_inner").gameObject.AddComponent<BucketPivotArea>();
            area.Chassis = machine.GetComponent<Rigidbody>();
            area.tracks = machine.GetComponent<DiffDriveController>();
            area.grip = machine.GetComponent<TrackGroundGrip>();
            var mount = machine.GetComponent<FixedJoint>();
            if (!ground || !area.Chassis || !area.tracks || !area.grip || !mount || mount.connectedArticulationBody != root)
                throw new InvalidOperationException("Bucket pivot requires a flat plate and the ZX120 wheel chassis coupled to base_link.");
            foreach (var script in machine.GetComponentsInChildren<MonoBehaviour>(true))
                if (script && script != area && script != area.tracks && script != area.grip &&
                    !(script is CustomCollisionZX120 || script is IKFix || script.GetType().Namespace == "UnityEngine.Animations.Rigging"))
                    script.enabled = false;

            area.tracks.LocalControl = true;
            if (straightDrivePose) area.Chassis.constraints |= RigidbodyConstraints.FreezeRotationY;
            else area.Chassis.constraints &= ~RigidbodyConstraints.FreezeRotationY;
            root.immovable = false;
            // The pivot uses equal solver mass weighting; straight-drive training uses the prefab joint.
            if (!straightDrivePose) mount.connectedMassScale = mount.massScale;
            area.floor = ground;
            area.floorHeight = ground.bounds.max.y;
            area.joints = new[] { boom, arm, bucket, swing }.Select(t => t.GetComponent<ArticulationBody>()).ToArray();
            area.swingHoldStiffness = area.joints[3].xDrive.stiffness;
            area.wheels = machine.GetComponentsInChildren<WheelCollider>(true)
                .OrderBy(w => machine.transform.InverseTransformPoint(w.transform.position).z).ToArray();
            if (area.wheels.Length != 6) throw new InvalidOperationException("Expected six ZX120 track contact wheels.");

            // Only the freshly spawned episode is posed; policy actions below use actuator drives.
            machine.transform.SetPositionAndRotation(origin + Vector3.up * .08f, Quaternion.Euler(0f, startYaw, 0f));
            machine.transform.SetParent(parent, true);
            var offsets = new List<int>();
            var positions = new List<float>();
            root.GetDofStartIndices(offsets);
            root.GetJointPositions(positions);
            for (int i = 0; i < JointCount; i++)
            {
                var joint = area.joints[i];
                var drive = joint.xDrive;
                float startAngle = straightDrivePose ? StraightDriveTraining.StartAngle(i) : InitialAngles[i];
                positions[offsets[joint.index]] = startAngle * Mathf.Deg2Rad;
                drive.target = startAngle;
                drive.targetVelocity = 0f;
                joint.xDrive = drive;
            }
            root.SetJointPositions(positions);
            area.tracks.SetDriveTarget(0, 0);
            return area;
        }
        catch
        {
            machine.SetActive(false);
            Destroy(machine);
            throw;
        }
    }

    public float JointAngle(int i) => joints[i].jointPosition[0] * Mathf.Rad2Deg;
    public float JointVelocity(int i) => joints[i].jointVelocity[0] * Mathf.Rad2Deg;
    public float JointTarget(int i) => joints[i].xDrive.target;

    public void Act(int action, float deltaTime)
    {
        if (action < Hold || action >= ActionCount) throw new ArgumentOutOfRangeException(nameof(action));
        if (action >= BoomPress && action <= BucketMinus)
        {
            int i = (action - 1) / 2;
            var drive = joints[i].xDrive;
            float sign = (action & 1) == 1 ? 1f : -1f;
            drive.target = Mathf.Clamp(drive.target + sign * Rates[i] * deltaTime,
                Mathf.Max(drive.lowerLimit, MinimumTargets[i]), Mathf.Min(drive.upperLimit, MaximumTargets[i]));
            joints[i].xDrive = drive;
        }
        float speed = action == SwingPositive ? SwingRate : action == SwingNegative ? -SwingRate : 0f;
        SetSwingSpeed(speed, allowBrakeRelease: true);
    }

    // Digging uses A's joint/action order. Pivot policies retain the distinct IDs in Act().
    // Only swing uses a velocity target; neutral captures the physical angle once.
    public void ApplyWorksiteCommand(int driveAction, int jointAction, float dt, bool allowBrakeRelease = true,
        float swingRateDegS = SwingRate, float trackTurnRateRadS = LegacyTrackTurnRateRadS)
    {
        if (!soilMap) throw new InvalidOperationException("Worksite controls require a soil map.");
        if ((uint)jointAction >= ActionCount) throw new ArgumentOutOfRangeException(nameof(jointAction));
        if (!float.IsFinite(dt) || dt < 0f) throw new ArgumentOutOfRangeException(nameof(dt));
        float speed = driveAction switch
        {
            StraightDriveTraining.Forward => StraightDriveTraining.TargetSpeed,
            StraightDriveTraining.Reverse => -StraightDriveTraining.TargetSpeed,
            StraightDriveTraining.Brake or TrackLeft or TrackRight => 0f,
            _ => throw new ArgumentOutOfRangeException(nameof(driveAction))
        };
        if (jointAction >= 1 && jointAction <= 6)
        {
            int jointIndex = (jointAction - 1) / 2;
            var joint = joints[jointIndex];
            var drive = joint.xDrive;
            float direction = jointAction % 2 == 0 ? 1f : -1f;
            if (jointIndex == 0)
            {
                // A loaded boom can lag far behind its target. Reverse from the measured angle.
                float angle = JointAngle(jointIndex);
                if (direction * (drive.target - angle) < 0f)
                    drive.target = angle;
            }
            drive.target = Mathf.Clamp(drive.target + direction * 32f * dt, drive.lowerLimit, drive.upperLimit);
            joint.xDrive = drive;
        }
        // Slewing the upper body is always possible. Only a ground-supported bucket back
        // can release the parked tracks for a worksite pivot. Recheck after every physics step.
        SetSwingSpeed(jointAction == 7 ? -swingRateDegS : jointAction == 8 ? swingRateDegS : 0f,
            allowBrakeRelease: allowBrakeRelease && BucketRearOnlySupported);
        tracks.SetDriveTarget(speed, driveAction == TrackLeft ? trackTurnRateRadS : driveAction == TrackRight ? -trackTurnRateRadS : 0f);
    }

    public void ApplyTrackTurnAssist(int track, float rateDegS, float maxTorqueNm, float gainNmS)
    {
        if ((track != TrackLeft && track != TrackRight) || GroundedCount < 2) return;
        float targetRadS = (track == TrackLeft ? -1f : 1f) * rateDegS * Mathf.Deg2Rad;
        float torque = Mathf.Clamp((targetRadS - Chassis.angularVelocity.y) * gainNmS, -maxTorqueNm, maxTorqueNm);
        Chassis.AddTorque(Vector3.up * torque, ForceMode.Force);
    }

    void SetSwingSpeed(float speed, bool allowBrakeRelease)
    {
        var slew = joints[3].xDrive;
        if (slew.targetVelocity != speed)
        {
            if (speed == 0f) slew.target = JointAngle(3);
            slew.stiffness = speed == 0f ? swingHoldStiffness : 0f;
            slew.targetVelocity = speed;
            joints[3].xDrive = slew;
        }
        tracks.ReleaseParkingBrake = allowBrakeRelease &&
            (speed != 0f || (tracks.ReleaseParkingBrake && Mathf.Abs(JointVelocity(3)) > SwingStopSpeed));
    }

    void OnCollisionEnter(Collision collision) => ReadFloorContacts(collision);
    void OnCollisionStay(Collision collision) => ReadFloorContacts(collision);

    void ReadFloorContacts(Collision collision)
    {
        if (collision.collider != floor) return;
        FloorFace faces = FloorFace.None;
        if (bucketGeometry)
        {
            for (int i = 0; i < collision.contactCount; i++)
            {
                ContactPoint contact = collision.GetContact(i);
                if (bucketGeometry.IsLoadingPoint(contact.point)) faces |= FloorFace.Teeth;
                else if (bucketGeometry.IsRearContact(contact.point, contact.normal))
                {
                    faces |= FloorFace.Rear;
                    if (contact.normal.y > .35f && Mathf.Abs(collision.impulse.y) > .001f)
                        faces |= FloorFace.UpwardLoad;
                }
                else faces |= FloorFace.Other;
            }
        }
        floorContacts[collision.thisCollider] = faces;
        CombineFloorFaces();
    }

    void OnCollisionExit(Collision collision)
    {
        if (collision.collider == floor && floorContacts.Remove(collision.thisCollider)) CombineFloorFaces();
    }

    void CombineFloorFaces()
    {
        floorFaces = FloorFace.None;
        foreach (FloorFace faces in floorContacts.Values) floorFaces |= faces;
    }

    void OnDisable()
    {
        floorContacts.Clear();
        floorFaces = FloorFace.None;
    }

    public void Dispose()
    {
        Chassis.gameObject.SetActive(false);
        Destroy(Chassis.gameObject);
    }
}
