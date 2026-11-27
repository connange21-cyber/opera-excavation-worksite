using UnityEngine;

public sealed class NavigationDrivePolicy
{
    readonly DigOnlyPpoPolicy policy;
    readonly float[] observation = new float[StraightDriveTraining.ObservationCount];
    float untilDecision, stoppedSeconds;

    public int Action { get; private set; } = StraightDriveTraining.Brake;

    public NavigationDrivePolicy(string checkpointPath)
        : this(DigOnlyPpoPolicy.Load(checkpointPath, StraightDriveTraining.ObservationCount, StraightDriveTraining.ActionCount)) { }

    internal NavigationDrivePolicy(DigOnlyPpoPolicy pretrained) { policy = pretrained; }

    public void Reset()
    {
        Action = StraightDriveTraining.Brake;
        untilDecision = 0f;
        stoppedSeconds = 0f;
    }

    internal static bool AtRestNearGoal(Rigidbody chassis, Vector3 goal, float radius)
    {
        // On the flat map the stop marker denotes a horizontal destination at the chassis' height.
        goal.y = chassis.position.y;
        Vector3 velocity = chassis.linearVelocity;
        velocity.y = 0f;
        return Vector3.Distance(chassis.position, goal) <= radius
            && velocity.sqrMagnitude <= StraightDriveTraining.SpeedTolerance * StraightDriveTraining.SpeedTolerance;
    }

    public bool Tick(Rigidbody chassis, DiffDriveController tracks, Vector3 goal, float travelYaw, float dt)
    {
        goal.y = chassis.position.y;
        bool stopped = Action == StraightDriveTraining.Brake && AtRestNearGoal(chassis, goal, StraightDriveTraining.DistanceTolerance);
        stoppedSeconds = stopped ? stoppedSeconds + dt : 0f;
        tracks.ReleaseParkingBrake = false;
        if (stoppedSeconds + .0001f >= StraightDriveTraining.StoppedSeconds)
        {
            tracks.SetDriveTarget(0, 0);
            return true;
        }

        untilDecision -= dt;
        if (untilDecision <= .0001f)
        {
            StraightDriveTraining.Observe(chassis, goal, travelYaw, Action, observation);
            Action = policy.BestAction(observation);
            float speed = Action switch
            {
                StraightDriveTraining.Forward => StraightDriveTraining.TargetSpeed,
                StraightDriveTraining.Reverse => -StraightDriveTraining.TargetSpeed,
                _ => 0f
            };
            tracks.SetDriveTarget(speed, 0);
            untilDecision = StraightDriveTraining.DecisionSeconds;
        }
        return false;
    }
}
