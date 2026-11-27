using System;
using System.IO;
using UnityEditor;
using UnityEngine;

public static class TrackGroundGripChecks
{
    [InitializeOnLoadMethod]
    static void AfterCompile() => EditorApplication.delayCall += Run;

    public static void Run()
    {
        Require(Mathf.Approximately(TrackGroundGrip.ComputeGripBlend(6, 6, false), 1),
            "Six supported wheels must enable parked grip.");
        Require(TrackGroundGrip.ComputeGripBlend(6, 6, true) == 0,
            "Explicit track steering must keep the original grip.");
        Require(TrackGroundGrip.ComputeGripBlend(2, 6, false) == 0,
            "Two supported wheels must release the parked grip.");
        Require(TrackGroundGrip.ComputeGripBlend(0, 6, false) == 0,
            "Airborne tracks must release the parked grip.");
        float partial = TrackGroundGrip.ComputeGripBlend(4, 6, false);
        Require(partial > 0 && partial < 1,
            "Partial support must blend grip rather than lock the chassis.");
        Require(TrackGroundGrip.ComputeGripBlend(-1, 6, false) == 0,
            "Negative support counts must clamp to zero.");
        Require(TrackGroundGrip.ComputeGripBlend(8, 6, false) == 1,
            "Excess support counts must clamp to full grip.");
        Require(TrackGroundGrip.ComputeGripBlend(1, 0, false) == 0
            && TrackGroundGrip.ComputeGripBlend(1, -1, false) == 0,
            "Missing wheels must not produce invalid grip.");

        var report = $"PASS {DateTime.Now:O}\nFull support, partial support, lift release, steering bypass and invalid-count checks passed.\nWheel-contact approximation only; physical slip and bucket-jacked turning require runtime validation.\n";
        File.WriteAllText(Path.Combine(Application.dataPath, "../TrackGroundGrip-checks.txt"), report);
        Debug.Log("TRACK_GROUND_GRIP_CHECKS " + report);
    }

    static void Require(bool condition, string message)
    {
        if (!condition) throw new InvalidOperationException("Track ground grip check failed: " + message);
    }
}
