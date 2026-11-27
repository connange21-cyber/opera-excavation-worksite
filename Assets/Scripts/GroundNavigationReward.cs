using System;
using UnityEngine;

// One instance per settled vehicle and destination. Tick once after each physics step.
public sealed class GroundNavigationReward
{
    public const float PivotGoalRadius = 10f, PivotHoldSeconds = .75f, MaxPivotDrift = 2.5f;
    const float AngleScale = 12f, DriveRadius = 10f;
    const float ApproachRewardWeight = 5f;
    const float LiftRewardHeight = .20f, MaxLiftReward = .25f, MaxParkingReward = .05f;

    readonly BucketPivotArea rig;
    readonly float restClearance;
    float lastHeading, lastPotential, bestParkingProgress, stopSeconds;
    bool previouslySupported;

    public Vector3 Destination { get; }
    public Vector3 Start { get; }
    public Vector3 PivotGoal { get; }
    public float StartHeading { get; }
    public float TravelYaw { get; }
    public float Offset { get; }
    public float Duration { get; }
    public float InitialDistance { get; }
    public float Elapsed { get; private set; }
    public float Distance { get; private set; }
    public float SignedError { get; private set; }
    public float TurnOnBucket { get; private set; }
    public float FinalTurn { get; private set; }
    public float Hold { get; private set; }
    public float ParkingHoldProgress => Mathf.Clamp01(stopSeconds / StraightDriveTraining.StoppedSeconds);
    public float PeakSupportedLift { get; private set; }
    public float DriveReward { get; private set; }
    public float PivotReward { get; private set; }
    public bool PivotComplete { get; private set; }
    public bool Success { get; private set; }
    public bool Done => EndReason != null;
    public string EndReason { get; private set; }

    public GroundNavigationReward(BucketPivotArea rig, Vector3 destination, float travelYaw, float duration)
    {
        if (!rig || !float.IsFinite(travelYaw) || !float.IsFinite(duration) || duration <= 0f)
            throw new ArgumentException("Invalid flat-navigation episode settings.");
        this.rig = rig;
        Duration = duration;
        Start = rig.Chassis.position;
        StartHeading = lastHeading = rig.Heading;
        restClearance = rig.FrontClearance;
        Destination = destination;
        TravelYaw = travelYaw;
        Offset = Mathf.DeltaAngle(StartHeading, TravelYaw);
        PivotGoal = Start + Quaternion.Euler(0f, TravelYaw, 0f) * Vector3.forward * PivotGoalRadius;
        InitialDistance = Distance = PlanarLength(Destination - Start);
        if (!float.IsFinite(destination.y) || !float.IsFinite(InitialDistance) ||
            InitialDistance <= StraightDriveTraining.DistanceTolerance)
            throw new ArgumentException("The navigation destination must start outside parking tolerance.");
        SignedError = BearingError(Start, StartHeading);
        lastPotential = Potential(SignedError);
        // Straight starts need neither a supported yaw change nor a free alignment bonus.
        PivotComplete = Mathf.Abs(Offset) <= BucketPivotTraining.AngleTolerance;
    }

    public float Tick(float dt, bool braking)
    {
        if (Done) return 0f;
        var chassis = rig.Chassis;
        var position = chassis.position;
        float heading = rig.Heading;
        float displacement = PlanarLength(position - Start);
        float speed = PlanarLength(chassis.linearVelocity);
        float distance = PlanarLength(Destination - position);
        float driveStep = ApproachRewardWeight * (Distance - distance) / InitialDistance;
        float pivotStep = 0f;
        Distance = distance;
        Elapsed += dt;
        SignedError = BearingError(position, heading);
        FinalTurn = Mathf.DeltaAngle(StartHeading, heading);

        bool supported = rig.FrontRaised && rig.BucketGrounded;
        if (supported && previouslySupported) TurnOnBucket += Mathf.DeltaAngle(lastHeading, heading);
        previouslySupported = supported;
        lastHeading = heading;

        if (!PivotComplete)
        {
            float potential = Potential(SignedError);
            pivotStep = 2f * (potential - lastPotential) - .04f * (1f - potential) * dt;
            lastPotential = potential;
            if (supported)
            {
                float previous = Mathf.Clamp01(PeakSupportedLift / LiftRewardHeight);
                PeakSupportedLift = Mathf.Max(PeakSupportedLift, rig.FrontClearance - restClearance);
                pivotStep += MaxLiftReward * (Mathf.Clamp01(PeakSupportedLift / LiftRewardHeight) - previous);
            }

            float sign = Mathf.Sign(Offset);
            float angle = Mathf.Abs(Offset);
            bool aligned = sign * TurnOnBucket >= .5f * angle && sign * FinalTurn >= .7f * angle &&
                Mathf.Abs(SignedError) <= BucketPivotTraining.AngleTolerance && displacement <= 1f &&
                rig.GroundedCount == 6 && !rig.BucketGrounded && speed <= .15f &&
                Mathf.Abs(chassis.angularVelocity.y * Mathf.Rad2Deg) <= 2f;
            Hold = aligned ? Hold + dt : 0f;
            if (Hold + .0001f >= PivotHoldSeconds)
            {
                Hold = PivotHoldSeconds;
                PivotComplete = true;
                pivotStep += 1f;
            }
        }

        bool unstable = chassis.transform.up.y < .65f || position.y < -.5f;
        if (unstable || (!PivotComplete && displacement > MaxPivotDrift) || displacement > DriveRadius)
        {
            if (PivotComplete) driveStep -= 1f;
            else pivotStep -= 1f;
            EndReason = "out_of_bounds";
        }
        else
        {
            bool parked = PivotComplete && braking && Distance <= StraightDriveTraining.DistanceTolerance &&
                          speed <= StraightDriveTraining.SpeedTolerance;
            stopSeconds = parked ? stopSeconds + dt : 0f;
            float newBest = Mathf.Max(bestParkingProgress, ParkingHoldProgress);
            driveStep += MaxParkingReward * (newBest - bestParkingProgress);
            bestParkingProgress = newBest;
            if (stopSeconds + .0001f >= StraightDriveTraining.StoppedSeconds)
            {
                driveStep += 1f;
                Success = true;
                EndReason = "parked";
            }
            else if (Elapsed + .0001f >= Duration) EndReason = "timeout";
        }
        DriveReward += driveStep;
        PivotReward += pivotStep;
        return driveStep + pivotStep;
    }

    static float PlanarLength(Vector3 v) => new Vector2(v.x, v.z).magnitude;
    static float Potential(float angle) => Mathf.Exp(-Mathf.Abs(angle) / AngleScale);

    float BearingError(Vector3 position, float heading)
    {
        Vector3 delta = PivotGoal - position;
        return Mathf.DeltaAngle(heading, Mathf.Atan2(delta.x, delta.z) * Mathf.Rad2Deg);
    }
}
