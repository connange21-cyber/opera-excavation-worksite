using UnityEngine;

public sealed partial class WorksiteStageEpisode
{
    public const float DumpFraction = .70f;
    public const float DumpApproachMaxReward = .30f;
    float sourceAtDumpStart, retainedAtStart, priorDelivery;
    float initialDumpDistance, bestDumpDistance;

    // Carry over the loaded 4A pose, the actual A payload, and the soil already in B.
    void BeginDump(float sourceM3, float retainedM3)
    {
        NeedsScoop = false;
        held = 0f;
        if (stage == "final") finalEarthTime = 0f;
        else if (!CombinedScoopDelivery) elapsed = 0f;
        if (stage != "final" || sourceAtDumpStart <= 0f)
        {
            sourceAtDumpStart = metrics.start_dump_load_m3 = sourceM3;
            retainedAtStart = retainedM3;
            priorDelivery = 0f;
            if (stage == "final") bestStagingB = DistanceToStaging(stagingB);
        }
        if (site.FeeEnabled)
        {
            initialDumpDistance = bestDumpDistance = BoxDistance(Map.Tip.position, Map.FillZone);
            metrics.dump_approach_reward = 0f;
            metrics.peak_dump_entry_load_m3 = initialDumpDistance == 0f ? sourceM3 : 0f;
        }
        TargetZone(Map.FillZone);
    }

    float LoadedApproachReward()
    {
        float distance = BoxDistance(Map.Tip.position, Map.FillZone);
        float carriedM3 = metrics.payload_a_m3;
        if (distance == 0f)
            metrics.peak_dump_entry_load_m3 = Mathf.Max(metrics.peak_dump_entry_load_m3, carriedM3);
        if (distance >= bestDumpDistance) return 0f;

        float improvement = bestDumpDistance - distance;
        bestDumpDistance = distance; // An empty approach also uses up that stretch of the route.
        if (initialDumpDistance <= 1e-5f) return 0f;
        float gain = DumpApproachMaxReward * (improvement / initialDumpDistance)
                     * Mathf.Clamp01(carriedM3 / sourceAtDumpStart);
        metrics.dump_approach_reward += gain;
        return gain;
    }

    float DumpReward()
    {
        // 성토부에 새로 남은 절토부 출처 흙을 계산한다.
        float fraction = Mathf.Clamp01((metrics.deposited_a_m3 - retainedAtStart) / sourceAtDumpStart);
        float gain = fraction - priorDelivery;
        priorDelivery = fraction;
        if (phase == 1 || CombinedScoopDelivery) metrics.phase_score = Mathf.Clamp01(fraction / DumpFraction);
        if (site.FeeEnabled) gain += LoadedApproachReward();
        if (fraction + RatioEpsilon >= DumpFraction)
        {
            Complete("source_retained_in_B");
            if (site.FeeEnabled || phase == 2) gain += 1f;
        }
        return gain;
    }

    Vector3 stagingA, stagingB;
    float bestStagingA, bestStagingB, finalBestCut, finalBestHeld;
    float finalEarthTime, finalNavigationReference;
    bool finalMove;

    static Vector3 Horizontal(Vector3 point) => new Vector3(point.x, 0f, point.z);
    float DistanceToStaging(Vector3 point) => Horizontal(point - Rig.Chassis.position).magnitude;

    void BeginFinal()
    {
        var a = Map.DigZone.center;
        var b = Map.FillZone.center;
        stagingA = a - 3.65f * Horizontal(a - Map.transform.position).normalized;
        stagingB = b + 3.65f * Horizontal(a - b).normalized;
        stagingA.y = stagingB.y = Map.transform.position.y;
        bestStagingA = DistanceToStaging(stagingA);
        bestStagingB = DistanceToStaging(stagingB);
    }

    internal bool SetFinalOption(bool move)
    {
        var goal = move ? (NeedsScoop ? stagingA : stagingB) :
            (NeedsScoop ? Map.DigZone.center : Map.FillZone.center);
        bool changed = finalMove != move || goal != site.TravelTarget;
        finalMove = move;
        if (changed)
        {
            site.SetTravelTarget(goal);
            finalNavigationReference = elapsed;
        }
        return changed;
    }

    internal void BeginFinalPivotOption()
    {
        BeginPivotOption();
        finalNavigationReference = elapsed;
    }

    internal void ObserveFinalChild(float[] input)
    {
        if (finalMove)
            site.ObserveFinalNavigation(input, 1f - (elapsed - finalNavigationReference) / 45f);
        else site.Observe(input, site.AppliedDrive, 1f - finalEarthTime / 60f);
    }

    internal void ObserveFinalManager(float[] physical, float[] input)
    {
        Observe(physical);
        System.Array.Copy(physical, input, physical.Length);
        int i = WorksiteFeeSoil.Inputs;
        input[i] = DistanceToStaging(stagingA) / 10f;
        input[i + 1] = DistanceToStaging(stagingB) / 10f;
        input[i + 2] = NeedsScoop ? 0f : 1f;
        input[i + 3] = priorDelivery;
    }

    float FinalReward(float dt, float totalPayload, bool actionBoundary)
    {
        if (!finalMove) finalEarthTime += dt;
        float reward = -.003f * dt;
        bool hadLoad = !NeedsScoop;
        bool hasReference = sourceAtDumpStart > 0f;
        if (NeedsScoop)
        {
            float distance = Mathf.Min(bestStagingA, DistanceToStaging(stagingA));
            reward += .06f * (bestStagingA - distance);
            bestStagingA = distance;
            ScoopReward(dt, totalPayload, actionBoundary);
            float cut = Mathf.Max(finalBestCut, Mathf.Clamp01(metrics.cut_m3 / site.BucketVolumeM3));
            float heldLoad = Mathf.Max(finalBestHeld, retention?.BestRetained ?? 0f);
            reward += .10f * (cut - finalBestCut) + .35f * (heldLoad - finalBestHeld);
            finalBestCut = cut;
            finalBestHeld = heldLoad;
        }
        else
        {
            float distance = Mathf.Min(bestStagingB, DistanceToStaging(stagingB));
            reward += .03f * (bestStagingB - distance);
            bestStagingB = distance;
        }
        if (hasReference) reward += DumpReward();
        metrics.phase_score = Mathf.Clamp01(priorDelivery / DumpFraction);
        if (Success) return reward + 2f;
        if (actionBoundary && hadLoad && metrics.payload_a_m3 < .008f)
        {
            NeedsScoop = true;
            finalEarthTime = held = lastLoad = lastLift = 0f;
            minimumLoadedTipY = float.PositiveInfinity;
            retention = null;
        }
        return reward;
    }
}
