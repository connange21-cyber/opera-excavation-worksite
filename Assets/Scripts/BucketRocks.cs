using System.Collections;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// バケットにアタッチして、地面との接触時に粒子を生成する
/// </summary>
public class BucketRocks : MonoBehaviour
{
    [Tooltip("Only contacts inside the local cutting zones excavate terrain. Other contacts remain physical collisions.")]
    public bool restrictToCuttingZone;
    [Tooltip("Bucket frame for cutting and loading. With unrestricted cutting, contacts outside the zones release soil outside the bucket.")]
    public Transform cuttingFrame;
    public Bounds cuttingZone = new Bounds(new Vector3(0, 1.1f, 0), new Vector3(0.9f, 0.45f, 0.55f));
    [Tooltip("Extra cutting zones in the same bucket frame, e.g. a shallower section near the upper lip.")]
    public Bounds[] additionalCuttingZones = System.Array.Empty<Bounds>();
    SoilParticleSettings soil;

    // Training rigs bind their own terrain before the bucket is activated.
    public void BindSoil(SoilParticleSettings owner) => soil = owner;

    public bool IsCuttingPoint(Vector3 worldPoint) => !restrictToCuttingZone || IsLoadingPoint(worldPoint);

    internal bool IsLoadingPoint(Vector3 worldPoint)
    {
        var frame = cuttingFrame ? cuttingFrame : transform;
        var point = frame.InverseTransformPoint(worldPoint);
        if (cuttingZone.Contains(point)) return true;
        foreach (var zone in additionalCuttingZones)
            if (zone.Contains(point)) return true;
        return false;
    }

    private void Start()
    {
        if (!soil) soil = SoilParticleSettings.instance;
        if (soil) soil.RegisterBucket(gameObject);
    }

    private void OnDestroy()
    {
        if (soil) soil.UnregisterBucket(gameObject);
    }

    private void OnCollisionStay(Collision other)
    {
        if (soil) soil.OnBucketCollision(other, this);
    }

    private void OnDrawGizmosSelected()
    {
        if (!restrictToCuttingZone) return;
        var previousMatrix = Gizmos.matrix;
        Gizmos.matrix = (cuttingFrame ? cuttingFrame : transform).localToWorldMatrix;
        Gizmos.color = Color.green;
        Gizmos.DrawWireCube(cuttingZone.center, cuttingZone.size);
        foreach (var zone in additionalCuttingZones)
            Gizmos.DrawWireCube(zone.center, zone.size);
        Gizmos.matrix = previousMatrix;
    }
}
