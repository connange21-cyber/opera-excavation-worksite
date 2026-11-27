using System;
using UnityEngine;

// 한 작업장의 물리 진행만 담당한다. 전문가 가중치는 읽기 전용이고 보상·PPO 갱신은 훈련기가 담당한다.
public sealed class PivotDriveManagerArea
{
    public const int ObservationCount = StraightDriveTraining.ObservationCount + BucketPivotTraining.ObservationCount;
    public const int Drive = 0, Pivot = 1, ActionCount = 2;
    public const float DriveSeconds = 2f, PivotSeconds = 35f, MaxTravelFromStart = 20f;
    public const float ParkingRadiusMeters = 0.4f;
    enum Phase { Decide, RaiseForDrive, Driving, BrakeForPivot, Pivoting, RecoverPivot, End }

    readonly BucketPivotArea rig;
    readonly DiffDriveController tracks;
    readonly NavigationDrivePolicy drive;
    readonly BucketPivotTraining.Playback pivot;
    readonly Vector3 start, destination;
    readonly float duration;
    Phase phase;
    float phaseTime, stableTime, parkedTime, travelYaw;
    int previousSkill = -1;
    bool sawPivot, wheelBrakeApplied = true;

    public bool NeedsDecision => phase == Phase.Decide;
    public bool Done => phase == Phase.End;
    public bool Success { get; private set; }
    public string EndReason { get; private set; }
    public float Elapsed { get; private set; }
    public float Distance => Vector3.ProjectOnPlane(destination - rig.Chassis.position, Vector3.up).magnitude;

    public PivotDriveManagerArea(BucketPivotArea rig, Vector3 destination, DigOnlyPpoPolicy drivePolicy,
                                 DigOnlyPpoPolicy pivotPolicy, float episodeSeconds)
    {
        this.rig = rig;
        this.destination = destination;
        start = rig.Chassis.position;
        tracks = rig.Chassis.GetComponent<DiffDriveController>();
        drive = new NavigationDrivePolicy(drivePolicy);
        pivot = new BucketPivotTraining.Playback(pivotPolicy);
        duration = episodeSeconds;
    }

    // 방향 기준만 기하학적으로 정한다. 앞·뒤 중 적게 돌면 되는 자세를 두 전문가에 제시한다.
    // 어느 전문가를 지금 쓸지는 각도 임계값으로 결정하지 않고 상위 정책에 맡긴다.
    float DesiredYaw()
    {
        Vector3 delta = destination - rig.Chassis.position;
        delta.y = 0;
        if (delta.sqrMagnitude <= StraightDriveTraining.DistanceTolerance * StraightDriveTraining.DistanceTolerance)
            return rig.Heading;
        float bearing = Mathf.Atan2(delta.x, delta.z) * Mathf.Rad2Deg;
        return Mathf.Abs(Mathf.DeltaAngle(rig.Heading, bearing)) > 90f ? bearing + 180f : bearing;
    }

    public void Observe(float[] values)
    {
        if (values == null || values.Length != ObservationCount) throw new ArgumentException("Expected 38 observations.");
        Vector3 goal = destination;
        goal.y = rig.Chassis.position.y;
        float yaw = DesiredYaw();
        // 0~7: 주행 .bin의 기존 관측, 8~37: 회전 .bin의 기존 관측. 순서·정규화·중복을 보존한다.
        StraightDriveTraining.Observe(rig.Chassis, goal, yaw, drive.Action, values);
        pivot.CopyObservations(rig, yaw, PivotSeconds, sawPivot, values, StraightDriveTraining.ObservationCount);
    }

    public void Select(int skill)
    {
        if (!NeedsDecision) throw new InvalidOperationException("The previous skill still controls this area.");
        travelYaw = DesiredYaw();
        if (skill == Drive)
        {
            // 연속 주행에서는 전문가의 직전 동작과 정차 누적 시간을 그대로 유지한다.
            Enter(previousSkill == Drive ? Phase.Driving : Phase.RaiseForDrive);
        }
        else if (skill == Pivot)
        {
            drive.Reset();
            Enter(Phase.BrakeForPivot);
        }
        else throw new ArgumentOutOfRangeException(nameof(skill));
        previousSkill = skill;
        sawPivot = false;
    }

    public void Tick(float dt)
    {
        if (NeedsDecision || Done) return;
        Elapsed += dt;
        phaseTime += dt;
        var body = rig.Chassis;
        if (body.transform.up.y < .65f || body.position.y < start.y - .6f ||
            Vector3.ProjectOnPlane(body.position - start, Vector3.up).sqrMagnitude > MaxTravelFromStart * MaxTravelFromStart)
        {
            Finish("out_of_bounds");
            return;
        }

        // 어느 전문가를 선택했든 실제 주차 조건을 충족하면 딱 한 번 성공한다.
        // 상위 과제의 정차 반경과 기존 주행 정책의 속도·제동·유지 시간 조건을 함께 확인한다.
        bool parked = wheelBrakeApplied && !tracks.ReleaseParkingBrake && rig.GroundedCount == 6 &&
                      NavigationDrivePolicy.AtRestNearGoal(body, destination, ParkingRadiusMeters);
        parkedTime = parked ? parkedTime + dt : 0f;
        if (parkedTime + .0001f >= StraightDriveTraining.StoppedSeconds)
        {
            Success = true;
            Finish("parked");
            return;
        }
        if (Elapsed + .0001f >= duration) { Finish("timeout"); return; }

        switch (phase)
        {
            case Phase.RaiseForDrive:
            case Phase.RecoverPivot:
                // 회전 중 떠 있는 하부를 물리적으로 착지시키고 버킷을 치운 다음에만 궤도를 구동한다.
                rig.Act(BucketPivotArea.BoomLift, dt);
                BrakeTracks();
                stableTime = rig.GroundedCount == 6 && !rig.BucketGrounded ? stableTime + dt : 0f;
                if (phaseTime >= 1.5f && stableTime >= .5f)
                    Enter(phase == Phase.RaiseForDrive ? Phase.Driving : Phase.Decide);
                else if (phaseTime >= 8f) Finish("clearance_timeout");
                break;

            case Phase.Driving:
                drive.Tick(body, tracks, destination, travelYaw, dt);
                wheelBrakeApplied = drive.Action == StraightDriveTraining.Brake;
                if (phaseTime + .0001f >= DriveSeconds) Enter(Phase.Decide);
                break;

            case Phase.BrakeForPivot:
                rig.Act(BucketPivotArea.Hold, dt);
                BrakeTracks();
                stableTime = rig.GroundedCount == 6 &&
                    Vector3.ProjectOnPlane(body.linearVelocity, Vector3.up).magnitude <= StraightDriveTraining.SpeedTolerance
                    ? stableTime + dt : 0f;
                if (stableTime >= .2f)
                {
                    pivot.BeginAtRest(rig, DesiredYaw(), PivotSeconds);
                    Enter(Phase.Pivoting);
                    TickPivot(dt);
                }
                else if (phaseTime >= 8f) Finish("brake_timeout");
                break;

            case Phase.Pivoting:
                TickPivot(dt);
                break;
        }
    }

    void TickPivot(float dt)
    {
        // 완료/시간 초과까지 같은 버킷 정책을 유지한다. 공중에서 주행 정책으로 넘기지 않는다.
        pivot.Tick(dt);
        wheelBrakeApplied = !tracks.ReleaseParkingBrake;
        if (!pivot.Finished) return;
        sawPivot = true;
        if (pivot.EndReason == "out_of_bounds") Finish("pivot_out_of_bounds");
        else Enter(rig.GroundedCount == 6 && !rig.BucketGrounded ? Phase.Decide : Phase.RecoverPivot);
    }

    void Enter(Phase next)
    {
        phase = next;
        phaseTime = stableTime = 0f;
    }

    void BrakeTracks()
    {
        tracks.SetDriveTarget(0, 0);
        tracks.ReleaseParkingBrake = false;
        wheelBrakeApplied = true;
    }

    void Finish(string reason)
    {
        EndReason = reason;
        rig.Act(BucketPivotArea.Hold, 0);
        BrakeTracks();
        Enter(Phase.End);
    }
}
