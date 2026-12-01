using System;
using System.Collections;
using UnityEditor;
using UnityEditor.SceneManagement;
using UnityEngine;

// -batchmode -nographics -executeMethod WorksiteFeeStrokeChecks.Run (without -quit).
public static class WorksiteFeeStrokeChecks
{
    const string Pending = "Worksite.FEE.StrokeCheck";

    public static void Run()
    {
        if (!Application.isBatchMode) throw new InvalidOperationException("Use a private batch editor.");
        EditorSceneManager.OpenScene(WorksitePpoWorkerBuild.ScenePath);
        SessionState.SetBool(Pending, true);
        EditorApplication.EnterPlaymode();
    }

    [RuntimeInitializeOnLoadMethod(RuntimeInitializeLoadType.AfterSceneLoad)]
    static void Begin()
    {
        if (!SessionState.GetBool(Pending, false)) return;
        SessionState.EraseBool(Pending);
        var site = UnityEngine.Object.FindFirstObjectByType<ExcavationWorksite>();
        site.StartCoroutine(Check(Measure(site)));
    }

    static IEnumerator Check(IEnumerator test)
    {
        while (true)
        {
            try
            {
                if (!test.MoveNext()) break;
            }
            catch (Exception error)
            {
                Debug.LogException(error);
                EditorApplication.Exit(1);
                yield break;
            }
            yield return test.Current;
        }
        Debug.Log("FEE_STROKES_PASS");
        EditorApplication.Exit(0);
    }

    static IEnumerator Measure(ExcavationWorksite site)
    {
        var fixedStep = new WaitForFixedUpdate();
        while (!site.Map || !site.Rig) yield return fixedStep;
        Time.timeScale = 4f;
        bool sawChangingRake = false;
        foreach (bool relieve in new[] { false, true })
        foreach (bool loose in new[] { false, true })
        {
            site.SetFeeEnabled(true);
            var material = loose ? new WorksiteFeeSoil.ManualMaterial { profile = "loose" } :
                new WorksiteFeeSoil.ManualMaterial { custom = true };
            site.BeginStage(42, "scoop", 2, manual: true, manualMaterial: material);
            var config = new SerializedObject(site);
            config.FindProperty("keyboardControl").boolValue = false;
            config.ApplyModifiedPropertiesWithoutUndo();
            for (int i = 0; i < Mathf.RoundToInt(1f / Time.fixedDeltaTime); i++) yield return fixedStep;

            var map = site.Map;
            var rig = site.Rig;
            var body = rig.Chassis;
            var bucket = map.Bucket.GetComponentInChildren<BucketRocks>();
            var blade = bucket.cuttingFrame ? bucket.cuttingFrame : bucket.transform;
            float startBodyY = body.position.y, maxRise = 0, stallSeconds = 0, maxPitch = 0, liftedSeconds = 0;
            float contactStartY = float.NaN, plunge = 0, peakLoad = 0;
            int cuttingSamples = 0;
            float minRake = 90f, maxRake = 0f;
            float trackStart = rig.FrontTrackHeight, frontRise = 0;
            Vector3 previousTip = map.Tip.position;
            double preLift = 0;
            // Both strokes pull, curl and lift. One holds the boom down, the other
            // opens first and relieves the boom load briefly before the pull.
            var actions = relieve ? new[] { 5, 2, 1, 4, 6, 1, 0 } : new[] { 2, 4, 6, 1, 0 };
            var seconds = relieve ? new[] { 1.0f, 1.0f, .08f, .6f, 1.0f, 2f, 1f } : new[] { 5.5f, 2.5f, 2f, 4f, 1f };
            int curl = Array.IndexOf(actions, 6);
            for (int phase = 0; phase < actions.Length; phase++)
            {
                site.SetCommand(0, actions[phase]);
                int steps = Mathf.RoundToInt(seconds[phase] / Time.fixedDeltaTime);
                int teeth = 0, rear = 0, yields = 0;
                bool reportedStall = false;
                var joint = map.Joints[Mathf.Max(0, (actions[phase] - 1) / 2)];
                for (int i = 0; i < steps; i++)
                {
                    float targetBefore = joint.xDrive.target;
                    yield return fixedStep;
                    var tip = map.Tip.position;
                    if (phase <= curl)
                    {
                        maxRise = Mathf.Max(maxRise, body.position.y - startBodyY);
                        frontRise = Mathf.Max(frontRise, rig.FrontTrackHeight - trackStart);
                        maxPitch = Mathf.Max(maxPitch, Mathf.Abs(Mathf.Asin(body.transform.forward.y) * Mathf.Rad2Deg));
                        if (rig.FrontRaised) liftedSeconds += Time.fixedDeltaTime;
                        peakLoad = Mathf.Max(peakLoad, map.Soil.TrainingPayloadM3());
                        if (rig.BucketTeethGrounded) teeth++;
                        if (rig.BucketRearGrounded) rear++;
                        if (site.Fee.Yielded) yields++;
                        if (site.Fee.RequiredN > 0f)
                        {
                            if (!site.Fee.HasContactAngles) throw new Exception("Live cutting load has no contact geometry.");
                            cuttingSamples++;
                            minRake = Mathf.Min(minRake, site.Fee.ContactRakeDeg);
                            maxRake = Mathf.Max(maxRake, site.Fee.ContactRakeDeg);
                        }
                        if (actions[phase] == 2 && rig.BucketTeethGrounded)
                        {
                            if (float.IsNaN(contactStartY)) contactStartY = tip.y;
                            plunge = Mathf.Max(plunge, contactStartY - tip.y);
                        }
                        float measured = joint.jointPosition[0] * Mathf.Rad2Deg;
                        float lag = Mathf.Abs(joint.xDrive.target - measured);
                        if (rig.BucketTeethGrounded && lag > 5f && (tip - previousTip).magnitude / Time.fixedDeltaTime < .02f)
                        {
                            stallSeconds += Time.fixedDeltaTime;
                            if (!reportedStall)
                            {
                                reportedStall = true;
                                Vector3 axis = joint.transform.rotation * joint.anchorRotation * Vector3.right;
                                Vector3 jacobian = Vector3.Cross(axis, tip - joint.transform.TransformPoint(joint.anchorPosition));
                                float sign = actions[phase] % 2 == 0 ? 1 : -1;
                                Vector3 nominal = jacobian * (sign * 32f * Mathf.Deg2Rad * Time.fixedDeltaTime);
                                var fore = Vector3.Cross(Vector3.up, blade.right).normalized;
                                Debug.Log($"FEE_RIG_STALL action={actions[phase]} t_s={i * Time.fixedDeltaTime:F2} target={joint.xDrive.target:F3} measured={measured:F3} target_change_deg={joint.xDrive.target - targetBefore:F3} torque_nm={joint.driveForce[0]:F0} nominal_tip_dy={nominal.y:F4} nominal_tip_fore={Vector3.Dot(nominal, fore):F4}");
                            }
                        }
                    }
                    previousTip = tip;
                }
                if (phase <= curl)
                    Debug.Log($"FEE_RIG_PHASE relieved={relieve} material={site.Fee.ProfileName} action={actions[phase]} teeth={teeth}/{steps} rear={rear} yield={yields} A_l={1000 * map.Soil.TrainingInsideCutM3:F2} tip_y_m={map.Tip.position.y:F3}");
                if (phase == curl) preLift = map.Soil.TrainingPayloadM3();
            }
            if (body.isKinematic || body.constraints != RigidbodyConstraints.None || map.Soil.TrainingInsideCutM3 <= 0)
                throw new Exception("The prescribed scoop needs a freely moving chassis and measurable excavation in A.");
            if (cuttingSamples > 1 && maxRake - minRake > 1f) sawChangingRake = true;
            Debug.Log($"FEE_RIG_RAKE relieved={relieve} material={site.Fee.ProfileName} evaluated_steps={cuttingSamples} min_deg={minRake:F2} max_deg={maxRake:F2}");
            Debug.Log($"FEE_RIG_STROKE seed=42 relieved={relieve} material={site.Fee.ProfileName} chassis_kg={body.mass:F0} " +
                $"tooth_stall_s={stallSeconds:F2} plunge_after_contact_m={plunge:F3} max_chassis_rise_m={maxRise:F3} " +
                $"max_front_rise_m={frontRise:F3} front_lift_s={liftedSeconds:F2} peak_pitch_deg={maxPitch:F2} " +
                $"cut_A_l={1000 * map.Soil.TrainingInsideCutM3:F2} cut_outside_l={1000 * map.Soil.TrainingOutsideCutM3:F2} " +
                $"peak_payload_l={1000 * peakLoad:F2} before_lift_l={1000 * preLift:F2} after_lift_l={1000 * map.Soil.TrainingPayloadM3():F2}");
        }
        if (!sawChangingRake) throw new Exception("The moving ZX120 never registered a change in live cutting angle.");
    }
}
