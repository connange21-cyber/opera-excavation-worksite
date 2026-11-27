using UnityEngine;

public static class GroundNavigationState
{
    public const int Count = 40;

    public static void SampleGoal(int seed, int episode, Vector3 start, float startHeading,
        out Vector3 destination, out float travelYaw, out float signedOffset, out bool reverse)
    {
        // Mix the episode into the seed so consecutive episodes and parallel areas take unrelated samples.
        uint mixed = unchecked((uint)seed * 0x9e3779b9u + (uint)episode);
        mixed = unchecked((mixed ^ (mixed >> 16)) * 0x85ebca6bu);
        mixed = unchecked((mixed ^ (mixed >> 13)) * 0xc2b2ae35u);
        var random = new System.Random(unchecked((int)(mixed ^ (mixed >> 16))));
        float distance = Mathf.Lerp(3f, 10f, (float)random.NextDouble());
        float bearing = (float)(360.0 * random.NextDouble() - 180.0);
        var toGoal = Quaternion.Euler(0f, startHeading + bearing, 0f) * Vector3.forward;
        destination = start + toGoal * distance;

        // A goal behind the vehicle can be reached in reverse after a shorter chassis turn.
        reverse = Mathf.Abs(bearing) > 90f;
        signedOffset = reverse ? Mathf.DeltaAngle(180f, bearing) : bearing;
        travelYaw = Mathf.DeltaAngle(0f, startHeading + signedOffset);
    }

    public static void Observe(BucketPivotArea rig, GroundNavigationReward reward,
        int previousDriveAction, float[] values)
    {
        var body = rig.Chassis;
        var destination = reward.Destination;
        destination.y = body.position.y;
        StraightDriveTraining.Observe(body, destination, reward.TravelYaw, previousDriveAction, values);

        var localRotation = Quaternion.Inverse(body.rotation);
        var velocity = localRotation * body.linearVelocity;
        var up = localRotation * Vector3.up;
        float radians = reward.SignedError * Mathf.Deg2Rad;
        // The pivot's bearing reference is 10 m along the desired chassis heading, even for a reverse goal.
        values[8] = Mathf.Clamp(3f * Mathf.Sin(radians), -1f, 1f);
        values[9] = Mathf.Cos(radians);
        values[10] = Vector3.ProjectOnPlane(reward.PivotGoal - body.position, Vector3.up).magnitude /
            GroundNavigationReward.PivotGoalRadius;
        values[11] = Mathf.Clamp(body.angularVelocity.y, -1f, 1f);
        values[12] = Mathf.Clamp(velocity.x, -1f, 1f);
        values[13] = Mathf.Clamp(velocity.z, -1f, 1f);
        values[14] = up.x;
        values[15] = up.z;
        values[16] = rig.GroundedCount / 6f;
        values[17] = rig.BucketGrounded ? 1f : 0f;
        values[18] = rig.FrontRaised ? 1f : 0f;
        values[19] = Mathf.Clamp(rig.FrontClearance, -1f, 1f);
        values[20] = Mathf.Clamp01(reward.Elapsed / reward.Duration);
        // A straight goal has no requested rotation to measure progress against.
        values[21] = Mathf.Abs(reward.Offset) > .0001f
            ? Mathf.Clamp(reward.TurnOnBucket / reward.Offset, -1f, 1f) : 0f;
        values[22] = Mathf.Clamp01(reward.Hold / GroundNavigationReward.PivotHoldSeconds);
        for (int joint = 0; joint < BucketPivotArea.JointCount; joint++)
        {
            float angle = rig.JointAngle(joint);
            values[23 + joint] = Mathf.DeltaAngle(0f, angle) / 180f;
            values[27 + joint] = Mathf.Clamp(rig.JointVelocity(joint) / 30f, -1f, 1f);
            values[31 + joint] = Mathf.Clamp(Mathf.DeltaAngle(angle, rig.JointTarget(joint)) / 45f, -1f, 1f);
        }
        values[35] = Mathf.Clamp(reward.FinalTurn / BucketPivotTraining.MaxGoalDegrees, -2f, 2f);
        values[36] = reward.Offset / BucketPivotTraining.MaxGoalDegrees;
        values[37] = Vector3.ProjectOnPlane(body.position - reward.Start, Vector3.up).magnitude /
            GroundNavigationReward.MaxPivotDrift;
        values[38] = reward.PivotComplete ? 1f : 0f;
        values[39] = reward.ParkingHoldProgress;
    }
}
