using System.Collections.Generic;
using UnityEngine;

[DefaultExecutionOrder(300)]
[RequireComponent(typeof(DiffDriveController))]
public class TrackGroundGrip : MonoBehaviour
{
    [Min(0)] public float parkedLateralStiffness = 10;
    [Min(0)] public float gripTransitionTime = 0.15f;

    public int GroundedCount { get; private set; }
    public float TotalGroundLoad { get; private set; }
    public float GripBlend { get; private set; }

    DiffDriveController drive;
    WheelCollider[] wheels;
    WheelFrictionCurve[] originalSideways;

    void OnEnable()
    {
        drive = GetComponent<DiffDriveController>();
        var found = new List<WheelCollider>();
        if (drive)
        {
            CollectWheels(drive.leftWheels, found);
            CollectWheels(drive.rightWheels, found);
        }
        wheels = found.ToArray();
        originalSideways = new WheelFrictionCurve[wheels.Length];
        for (int i = 0; i < wheels.Length; i++) originalSideways[i] = wheels[i].sidewaysFriction;
    }

    static void CollectWheels(List<GameObject> objects, List<WheelCollider> found)
    {
        if (objects == null) return;
        foreach (var item in objects)
        {
            if (!item) continue;
            var wheel = item.GetComponent<WheelCollider>();
            if (wheel && !found.Contains(wheel)) found.Add(wheel);
        }
    }

    public static float ComputeGripBlend(int grounded, int total, bool steering)
    {
        if (steering || total <= 0) return 0;
        float support = Mathf.Clamp01((float)grounded / total);
        return Mathf.InverseLerp(1f / 3f, 1, support);
    }

    void FixedUpdate()
    {
        GroundedCount = 0;
        TotalGroundLoad = 0;
        if (wheels == null || wheels.Length == 0) return;
        foreach (var wheel in wheels)
        {
            if (!wheel || !wheel.enabled || !wheel.gameObject.activeInHierarchy) continue;
            if (!wheel.GetGroundHit(out var hit)) continue;
            GroundedCount++;
            TotalGroundLoad += Mathf.Max(0, hit.force);
        }

        bool releaseParkedGrip = drive && (drive.IsSteering || drive.ReleaseParkingBrake);
        float target = ComputeGripBlend(GroundedCount, wheels.Length, releaseParkedGrip);
        GripBlend = releaseParkedGrip || GroundedCount == 0 || gripTransitionTime <= 0 ? target
            : Mathf.MoveTowards(GripBlend, target, Time.fixedDeltaTime / gripTransitionTime);
        for (int i = 0; i < wheels.Length; i++)
        {
            if (!wheels[i]) continue;
            var curve = originalSideways[i];
            // shortcut: wheel contacts approximate track support; calibrate against measured slip before quantitative use.
            curve.stiffness = Mathf.Lerp(curve.stiffness, Mathf.Max(curve.stiffness, parkedLateralStiffness), GripBlend);
            wheels[i].sidewaysFriction = curve;
        }
    }

    void OnDisable()
    {
        if (wheels != null && originalSideways != null)
            for (int i = 0; i < wheels.Length; i++)
                if (wheels[i]) wheels[i].sidewaysFriction = originalSideways[i];
        GroundedCount = 0;
        TotalGroundLoad = 0;
        GripBlend = 0;
    }
}
