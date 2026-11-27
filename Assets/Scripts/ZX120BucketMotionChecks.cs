#if UNITY_EDITOR
using System;
using System.Collections;
using System.Collections.Generic;
using System.IO;
using System.Reflection;
using System.Text;
using UnityEditor;
using UnityEngine;

public sealed class ZX120BucketMotionChecks : MonoBehaviour
{
    const BindingFlags Fields = BindingFlags.Instance | BindingFlags.NonPublic;
    static bool running;

    public static void Run()
    {
        if (!EditorApplication.isPlaying || running) return;
        var demo = UnityEngine.Object.FindFirstObjectByType<LocalExcavatorDemo>();
        if (!demo || !(bool)typeof(LocalExcavatorDemo).GetField("ready", Fields).GetValue(demo))
        {
            Debug.LogError("ZX120_BUCKET_MOTION_CHECK: wait for the local demo to be ready.");
            return;
        }
        demo.StartCoroutine(Check(demo));
    }

    static IEnumerator Check(LocalExcavatorDemo demo)
    {
        running = true;
        var type = typeof(LocalExcavatorDemo);
        var targets = (float[])type.GetField("targets", Fields).GetValue(demo);
        var joints = (ArticulationBody[])type.GetField("joints", Fields).GetValue(demo);
        var saved = (float[])targets.Clone();
        var autoField = type.GetField("running", Fields);
        var wasAutomatic = (bool)autoField.GetValue(demo);
        var root = GameObject.Find("zx120");
        var report = new StringBuilder($"ZX120 bucket isolation check {DateTime.Now:O}\n");
        var probes = new List<ZX120BucketMotionChecks>();
        var contacts = new HashSet<string>();
        bool passed = true;
        try
        {
            autoField.SetValue(demo, false);
            var arm = root.transform.Find("base_link/body_link/boom_link/arm_link/Collisions");
            var bucket = root.transform.Find("base_link/body_link/boom_link/arm_link/bucket_link/bucket_inner");
            int pairs = 0, ignored = 0;
            foreach (var armCollider in arm.GetComponentsInChildren<Collider>())
            foreach (var bucketCollider in bucket.GetComponentsInChildren<Collider>())
            {
                pairs++;
                if (Physics.GetIgnoreCollision(armCollider, bucketCollider)) ignored++;
            }
            bool filterLoaded = root.GetComponent<CustomCollisionZX120>() != null;
            report.AppendLine($"Collision filter loaded={filterLoaded}; ignored arm/bucket_inner pairs={ignored}/{pairs}.");
            passed &= filterLoaded && pairs > 0 && pairs == ignored;

            var bucketLink = bucket.parent;
            var probeObjects = new HashSet<GameObject> { bucketLink.gameObject };
            foreach (var collider in bucketLink.GetComponentsInChildren<Collider>())
                probeObjects.Add(collider.gameObject);
            foreach (var probeObject in probeObjects)
            {
                var probe = probeObject.AddComponent<ZX120BucketMotionChecks>();
                if (!probe)
                {
                    report.AppendLine("Collision probe could not be attached; angle checks continue without contact diagnostics.");
                    break;
                }
                probe.machine = root.transform;
                probe.seen = contacts;
                probe.report = report;
                probes.Add(probe);
            }

            targets[0] = -46; targets[1] = 114; targets[2] = 129;
            Debug.Log("ZX120_BUCKET_MOTION_CHECK: settling for 12 s; do not move the controls.");
            yield return new WaitForSeconds(12);
            var tipVisuals = bucketLink.Find("bucket_end_link/Visuals");
            int markerPairs = 0, ignoredMarkerPairs = 0;
            foreach (var marker in tipVisuals.GetComponentsInChildren<Collider>())
            foreach (var inner in bucket.GetComponentsInChildren<Collider>())
            {
                markerPairs++;
                if (Physics.GetIgnoreCollision(marker, inner)) ignoredMarkerPairs++;
            }
            var terrains = UnityEngine.Object.FindObjectsByType<TerrainCollider>(FindObjectsSortMode.None);
            bool terrainContactKept = terrains.Length > 0;
            foreach (var inner in bucket.GetComponentsInChildren<Collider>())
            foreach (var terrain in terrains)
                terrainContactKept &= inner.enabled && !inner.isTrigger && !Physics.GetIgnoreCollision(inner, terrain);
            report.AppendLine($"Ignored tip-marker/bucket pairs={ignoredMarkerPairs}/{markerPairs}; physical bucket/terrain contact retained={terrainContactKept}.");
            passed &= markerPairs > 0 && markerPairs == ignoredMarkerPairs && terrainContactKept;
            foreach (var helper in bucketLink.GetComponentsInChildren<BoxCollider>())
            {
                if (!helper.attachedRigidbody || !helper.attachedRigidbody.isKinematic) continue;
                foreach (var inner in bucket.GetComponentsInChildren<MeshCollider>())
                {
                    if (Physics.ComputePenetration(helper, helper.transform.position, helper.transform.rotation,
                        inner, inner.transform.position, inner.transform.rotation, out var direction, out float distance))
                        report.AppendLine($"Helper overlap: {ObjectPath(helper.transform)} versus {ObjectPath(inner.transform)}, depth={distance:F4} m, ignored={Physics.GetIgnoreCollision(helper, inner)}.");
                }
            }
            foreach (float bucketTarget in new[] { -33f, 129f })
            {
                float boomBaseline = Angle(joints[0]);
                float armBaseline = Angle(joints[1]);
                float pitchBaseline = root.transform.eulerAngles.x;
                float maxBoom = 0, maxArm = 0, maxPitch = 0;
                bool targetsUnchanged = true;
                targets[2] = bucketTarget;
                float end = Time.time + 12;
                while (Time.time < end)
                {
                    yield return new WaitForFixedUpdate();
                    maxBoom = Mathf.Max(maxBoom, Mathf.Abs(Angle(joints[0]) - boomBaseline));
                    maxArm = Mathf.Max(maxArm, Mathf.Abs(Angle(joints[1]) - armBaseline));
                    maxPitch = Mathf.Max(maxPitch, Mathf.Abs(Mathf.DeltaAngle(pitchBaseline, root.transform.eulerAngles.x)));
                    targetsUnchanged &= Mathf.Approximately(targets[0], -46)
                        && Mathf.Approximately(targets[1], 114)
                        && Mathf.Approximately(targets[2], bucketTarget)
                        && Mathf.Approximately(joints[3].xDrive.targetVelocity, 0)
                        && !(bool)autoField.GetValue(demo);
                }
                bool phasePassed = maxBoom <= 2 && maxArm <= 2 && targetsUnchanged;
                passed &= phasePassed;
                string phase = $"Bucket target={bucketTarget:F0}; boom baseline={boomBaseline:F2}, max deviation={maxBoom:F2} deg; arm max deviation={maxArm:F2} deg; base pitch change={maxPitch:F2} deg; commands unchanged={targetsUnchanged}; boom/arm goal <=2 deg: {(phasePassed ? "PASS" : "FAIL")}.";
                report.AppendLine(phase);
                Debug.Log("ZX120_BUCKET_MOTION_CHECK " + phase);
            }
            report.AppendLine(passed ? "PASS" : "FAIL");
            report.AppendLine("Fixed-step samples, 12 s settling and 12 s per direction. This is a local regression check, not hydraulic calibration.");
            string path = Path.Combine(Application.dataPath, "../ZX120BucketMotion-checks.txt");
            File.WriteAllText(path, report.ToString());
            Debug.Log("ZX120_BUCKET_MOTION_CHECK_RESULT " + report);
        }
        finally
        {
            foreach (var probe in probes) if (probe) UnityEngine.Object.Destroy(probe);
            Array.Copy(saved, targets, targets.Length);
            if (demo) autoField.SetValue(demo, wasAutomatic);
            running = false;
        }
    }

    static float Angle(ArticulationBody joint) => joint.jointPosition[0] * Mathf.Rad2Deg;
    public Transform machine;
    public HashSet<string> seen;
    public StringBuilder report;

    void OnCollisionEnter(Collision collision) => Record(collision);
    void OnCollisionStay(Collision collision) => Record(collision);

    void Record(Collision collision)
    {
        if (report == null || !machine || !collision.collider.transform.IsChildOf(machine)) return;
        string key = ObjectPath(transform) + " <-> " + ObjectPath(collision.collider.transform);
        if (seen.Count >= 24 || !seen.Add(key)) return;
        string message = $"Self contact: {key}; impulse={collision.impulse.magnitude:F1}, relative speed={collision.relativeVelocity.magnitude:F2}.";
        report.AppendLine(message);
        Debug.Log("ZX120_BUCKET_MOTION_CHECK " + message);
    }

    static string ObjectPath(Transform value) => value.parent ? ObjectPath(value.parent) + "/" + value.name : value.name;
}
#endif
