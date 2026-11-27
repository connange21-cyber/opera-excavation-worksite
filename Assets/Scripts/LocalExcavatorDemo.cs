using System.Collections;
using System.Linq;
using UnityEngine;

// Manual ZX120 controls and joint-driven demonstration sequences.
[DefaultExecutionOrder(-50)]
public class LocalExcavatorDemo : MonoBehaviour
{
    ArticulationBody[] joints;
    readonly string[] labels = { "Boom", "Arm", "Bucket" };
    readonly float[] targets = { -46, 114, 46 };
    readonly Vector3[] poses = {
        new Vector3(-46, 114, 46), new Vector3(12, 114, 46),
        new Vector3(12, 114, 130), new Vector3(-46, 114, 130),
        new Vector3(-46, 114, 46)
    };
    bool ready, running;
    float cycleTime, sampleTime;
    int particles;
    Transform machine;
    Camera viewCamera;
    float viewYaw, viewPitch, viewDistance;
    DiffDriveController trackDrive;
    float buttonForward, buttonSwing;
    float lastButtonTime;
    float startHeading;
    enum PivotPhase { Idle, Position, Press, Swing, Hold, Land }
    PivotPhase pivotPhase;
    float pivotTime, pivotDirection;
    string pivotNotice;
    WheelCollider[] frontWheels;
    const float PivotBoom = 7f, PivotSpeed = 7f;
    [Min(0.1f)] public float swingSpeedDegreesPerSecond = 12;
    float swingHoldAngle, swingHoldStiffness;
    bool swingInProgress;
    TrackGroundGrip groundGrip;

    IEnumerator Start()
    {
        yield return new WaitForSeconds(0.5f);
        var controllers = FindObjectsByType<JointPosController>(FindObjectsSortMode.None);
        string[] topics = { "boom", "arm", "bucket", "swing" };
        joints = topics.Select(topic => controllers.FirstOrDefault(c =>
            c.setpointTopicName.StartsWith("zx120/") &&
            c.setpointTopicName.Contains("/" + topic + "/"))?.GetComponent<ArticulationBody>()).ToArray();
        ready = joints.All(j => j != null);
        Debug.Assert(ready, "Local demo requires all four ZX120 joints.");
        if (!ready) yield break;
        machine = GameObject.Find("zx120")?.transform ?? joints[0].transform.root;
        trackDrive = machine.GetComponent<DiffDriveController>();
        Debug.Assert(trackDrive, "Local driving requires the original DiffDriveController.");
        startHeading = machine.eulerAngles.y;
        groundGrip = machine.GetComponent<TrackGroundGrip>();
        // The stock 50x inverse mass weighting lets the articulation twist against the track frame.
        // Equal solver weights transmit the bucket and slew reactions using the actual body masses.
        var chassisJoint = machine.GetComponent<FixedJoint>();
        if (chassisJoint && chassisJoint.connectedArticulationBody == joints[3].transform.parent.GetComponent<ArticulationBody>())
            chassisJoint.connectedMassScale = chassisJoint.massScale;
        frontWheels = machine.GetComponentsInChildren<WheelCollider>()
            .Where(w => w.name.EndsWith("_front_wheel_link")).ToArray();
        for (int i = 0; i < targets.Length; i++) targets[i] = joints[i].xDrive.target;
        swingHoldAngle = joints[3].jointPosition[0] * Mathf.Rad2Deg;
        swingHoldStiffness = joints[3].xDrive.stiffness;
        SetSwingSpeed(0f);
        FrameCamera();
        Debug.Log("LOCAL_DEMO_READY: ZX120 controls ready; CUDA not used.");
    }

    void FrameCamera()
    {
        viewCamera = GameObject.Find("Camera")?.GetComponent<Camera>() ?? Camera.main;
        if (!viewCamera || !machine) return;
        foreach (var behaviour in viewCamera.GetComponents<MonoBehaviour>())
            if (behaviour.GetType().Name == "FreeFlyCamera") behaviour.enabled = false;
        viewCamera.transform.position = machine.position + new Vector3(12, 7, 6);
        var pivot = machine.position + new Vector3(0, 2, 4);
        viewCamera.transform.LookAt(pivot);
        viewCamera.fieldOfView = 48;
        viewYaw = viewCamera.transform.eulerAngles.y;
        viewPitch = viewCamera.transform.eulerAngles.x;
        viewDistance = Vector3.Distance(viewCamera.transform.position, pivot);
        Cursor.lockState = CursorLockMode.None;
        Cursor.visible = true;
    }

    static Vector2 JointRange(ArticulationBody joint)
    {
        if (joint.twistLock == ArticulationDofLock.FreeMotion)
            return new Vector2(-180, 180); // UI range only; no physical joint limit is added.
        var drive = joint.xDrive;
        return new Vector2(drive.lowerLimit, drive.upperLimit);
    }

    void SetSwingSpeed(float degreesPerSecond)
    {
        var swing = joints[3];
        var drive = swing.xDrive;
        bool holding = degreesPerSecond == 0f;
        if (holding && drive.targetVelocity != 0f)
            swingHoldAngle = swing.jointPosition[0] * Mathf.Rad2Deg;
        drive.stiffness = holding ? swingHoldStiffness : 0f;
        drive.target = swingHoldAngle;
        // Match the angular speed measured for xDrive in this Unity version.
        drive.targetVelocity = degreesPerSecond;
        swing.xDrive = drive;
    }

    void LateUpdate()
    {
        if (!ready || !viewCamera) return;
        if (ControlPanel.Contains(new Vector2(Input.mousePosition.x, Screen.height - Input.mousePosition.y))) return;
        if (Input.GetMouseButton(1))
        {
            viewYaw += Input.GetAxis("Mouse X") * 3;
            viewPitch = Mathf.Clamp(viewPitch - Input.GetAxis("Mouse Y") * 3, 5, 80);
        }
        viewDistance = Mathf.Clamp(viewDistance - Input.mouseScrollDelta.y, 5, 40);
        var pivot = machine.position + new Vector3(0, 2, 4);
        viewCamera.transform.position = pivot + Quaternion.Euler(viewPitch, viewYaw, 0) * Vector3.back * viewDistance;
        viewCamera.transform.LookAt(pivot);
    }

    static readonly Rect ControlPanel = new Rect(12, 12, 340, 490);

    void StartBucketPivot(float direction)
    {
        running = false;
        pivotNotice = null;
        pivotDirection = direction;
        SetPivotPhase(PivotPhase.Position);
    }

    void SetPivotPhase(PivotPhase phase)
    {
        pivotPhase = phase;
        pivotTime = 0f;
    }

    float StepBucketPivot()
    {
        pivotTime += Time.fixedDeltaTime;
        targets[1] = 95f;
        targets[2] = 65f;
        switch (pivotPhase)
        {
            case PivotPhase.Position:
                targets[0] = -46f;
                if (pivotTime < 4f) break;
                // Repeated demos start with the raised bucket facing along the tracks.
                float toFront = Mathf.DeltaAngle(joints[3].jointPosition[0] * Mathf.Rad2Deg, 0f);
                if (Mathf.Abs(toFront) <= 1f) SetPivotPhase(PivotPhase.Press);
                else if (pivotTime > 40f)
                {
                    pivotNotice = "Bucket pivot stopped: upper body could not align.";
                    SetPivotPhase(PivotPhase.Idle);
                }
                else return Mathf.Clamp(2f * toFront, -PivotSpeed, PivotSpeed);
                break;
            case PivotPhase.Press:
                targets[0] = Mathf.SmoothStep(-46f, PivotBoom, pivotTime / 5f);
                if (pivotTime >= 7f && frontWheels.Length == 2 && frontWheels.All(w => !w.isGrounded)
                    && groundGrip && groundGrip.GroundedCount > 0)
                    SetPivotPhase(PivotPhase.Swing);
                else if (pivotTime > 9f)
                {
                    pivotNotice = "Swing skipped: front tracks did not lift.";
                    SetPivotPhase(PivotPhase.Land);
                }
                break;
            case PivotPhase.Swing:
                if (!groundGrip || groundGrip.GroundedCount == 0 || frontWheels.Any(w => w.isGrounded))
                    SetPivotPhase(PivotPhase.Land);
                else if (pivotTime >= 4f) SetPivotPhase(PivotPhase.Hold);
                else return pivotDirection * PivotSpeed;
                break;
            case PivotPhase.Hold:
                if (pivotTime >= 2f) SetPivotPhase(PivotPhase.Land);
                break;
            case PivotPhase.Land:
                targets[0] = Mathf.SmoothStep(PivotBoom, -46f, pivotTime / 5f);
                if (pivotTime >= 5f && groundGrip && groundGrip.GroundedCount == 6)
                    SetPivotPhase(PivotPhase.Idle);
                else if (pivotTime > 12f)
                {
                    pivotNotice = "Landing ended without full track contact.";
                    SetPivotPhase(PivotPhase.Idle);
                }
                break;
        }
        return 0f;
    }

    void FixedUpdate()
    {
        if (!ready) return;
        if (running)
        {
            cycleTime += Time.fixedDeltaTime;
            int phase = Mathf.Min((int)(cycleTime / 4), poses.Length - 2);
            var pose = Vector3.Lerp(poses[phase], poses[phase + 1], Mathf.SmoothStep(0, 1, cycleTime / 4 - phase));
            targets[0] = pose.x; targets[1] = pose.y; targets[2] = pose.z;
            if (cycleTime >= (poses.Length - 1) * 4) running = false;
        }
        bool pivoting = pivotPhase != PivotPhase.Idle;
        float pivotSwing = pivoting ? StepBucketPivot() : 0f;
        for (int i = 0; i < targets.Length; i++)
        {
            var drive = joints[i].xDrive;
            var range = JointRange(joints[i]);
            targets[i] = Mathf.Clamp(targets[i], range.x, range.y);
            drive.target = targets[i];
            joints[i].xDrive = drive;
        }
        bool focused = Application.isFocused;
        bool recentButton = Time.unscaledTime - lastButtonTime < 0.1f;
        float swingCommand = focused && recentButton && Input.GetMouseButton(0)
            ? buttonSwing * Mathf.Max(.1f, swingSpeedDegreesPerSecond) : 0f;
        if (pivoting) swingCommand = pivotSwing;
        float swingSpeed = Mathf.Abs(joints[3].jointVelocity[0]) * Mathf.Rad2Deg;
        swingInProgress = (focused || pivoting) && (swingCommand != 0f || (swingInProgress && swingSpeed > 1f));
        SetSwingSpeed(swingCommand);
        float driveTarget = 0f;
        if (trackDrive)
        {
            float forward = (Input.GetKey(KeyCode.W) || Input.GetKey(KeyCode.UpArrow) ? 1 : 0)
                - (Input.GetKey(KeyCode.S) || Input.GetKey(KeyCode.DownArrow) ? 1 : 0);
            driveTarget = focused && !pivoting ? Mathf.Clamp(forward + (recentButton ? buttonForward : 0), -1, 1) * .6f : 0f;
            trackDrive.ReleaseParkingBrake = swingInProgress;
            trackDrive.SetDriveTarget(driveTarget, 0);
        }
        if (Time.unscaledTime > sampleTime)
        {
            sampleTime = Time.unscaledTime + 1;
            particles = FindObjectsByType<RockObjectDetector>(FindObjectsSortMode.None).Length;
            Debug.Log($"LOCAL_DEMO_STATUS particles={particles} autoMotion={running} boom={targets[0]:F1} actualBoom={joints[0].jointPosition[0] * Mathf.Rad2Deg:F2} arm={targets[1]:F1} actualArm={joints[1].jointPosition[0] * Mathf.Rad2Deg:F2} bucket={targets[2]:F1} actualBucket={joints[2].jointPosition[0] * Mathf.Rad2Deg:F2} swingCommandDegS={swingCommand:F1} actualSwing={joints[3].jointPosition[0] * Mathf.Rad2Deg:F1} drive={driveTarget:F1} position={machine.position:F3} baseEuler={machine.eulerAngles:F2} baseYaw={machine.eulerAngles.y:F2} grounded={groundGrip?.GroundedCount} load={groundGrip?.TotalGroundLoad:F0} grip={groundGrip?.GripBlend:F2}");
        }
    }

    void StopDrive()
    {
        SetPivotPhase(PivotPhase.Idle);
        buttonForward = buttonSwing = 0;
        swingInProgress = false;
        if (ready && joints[3]) SetSwingSpeed(0f);
        if (!trackDrive) return;
        trackDrive.ReleaseParkingBrake = false;
        trackDrive.SetDriveTarget(0, 0);
    }

    void OnDisable() => StopDrive();
    void OnApplicationFocus(bool focused) { if (!focused) StopDrive(); }

    void OnGUI()
    {
        GUILayout.BeginArea(ControlPanel, GUI.skin.box);
        GUILayout.Label("OperaSim - local demonstration");
        if (!ready) GUILayout.Label("Waiting for ZX120 joints...");
        else
        {
            GUILayout.Label("Drive: hold W/S or up/down arrows");
            buttonForward = 0;
            lastButtonTime = Time.unscaledTime;
            bool previousEnabled = GUI.enabled;
            GUI.enabled = previousEnabled && pivotPhase == PivotPhase.Idle;
            GUILayout.BeginHorizontal();
            if (GUILayout.RepeatButton("Forward")) buttonForward = 1;
            if (GUILayout.RepeatButton("Reverse")) buttonForward = -1;
            GUILayout.EndHorizontal();
            for (int i = 0; i < targets.Length; i++)
            {
                GUILayout.Label($"{labels[i]}: {targets[i]:F1} degrees");
                var range = JointRange(joints[i]);
                targets[i] = GUILayout.HorizontalSlider(targets[i], range.x, range.y);
            }
            GUILayout.BeginHorizontal();
            bool swingLeft = GUILayout.RepeatButton("Swing Left");
            bool swingRight = GUILayout.RepeatButton("Swing Right");
            GUILayout.EndHorizontal();
            if (Event.current.type == EventType.Repaint)
                buttonSwing = swingLeft ? 1f : swingRight ? -1f : 0f;
            GUI.enabled = previousEnabled;
            if (running || pivotPhase != PivotPhase.Idle)
            {
                if (GUILayout.Button("Stop motion")) { running = false; StopDrive(); }
            }
            else
            {
                if (GUILayout.Button("Play demonstration motion")) { running = true; cycleTime = 0; }
                GUILayout.BeginHorizontal();
                if (GUILayout.Button("Bucket pivot demo L")) StartBucketPivot(-1f);
                if (GUILayout.Button("Bucket pivot demo R")) StartBucketPivot(1f);
                GUILayout.EndHorizontal();
            }
            if (GUILayout.Button("Frame camera")) FrameCamera();
            if (groundGrip) GUILayout.Label($"Track support: {groundGrip.GroundedCount}/6 | parked grip {groundGrip.GripBlend:P0}");
            GUILayout.Label($"Track heading change: {Mathf.DeltaAngle(startHeading, machine.eulerAngles.y):F1}°  |  Swing joint: {joints[3].jointPosition[0] * Mathf.Rad2Deg:F1}°");
            if (pivotPhase != PivotPhase.Idle) GUILayout.Label($"Bucket pivot: {pivotPhase}");
            else if (pivotNotice != null) GUILayout.Label(pivotNotice);
            if (swingInProgress) GUILayout.Label("Swing: parking brake and grip released");
            GUILayout.Label("View: right-drag to orbit / wheel to zoom");
            GUILayout.Label($"Active soil particles: {particles}");
            GUILayout.Label("Motion example only - not a calibrated soil test.");
        }
        GUILayout.EndArea();
    }
}
