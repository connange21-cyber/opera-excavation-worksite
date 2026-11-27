using System.Collections.Generic;
using UnityEngine;

/// Measures downward compression on the top of a horizontal, stationary test plate.
[RequireComponent(typeof(BoxCollider))]
[DisallowMultipleComponent]
[DefaultExecutionOrder(1000)]
public class GroundForcePlate : MonoBehaviour
{
    readonly HashSet<Collider> bucketColliders = new HashSet<Collider>();
    readonly HashSet<Collider> sampledColliders = new HashSet<Collider>();
    ArticulationBody bucket;
    Rigidbody calibrationBody;
    BoxCollider plate;
    float stepSeconds;
    float verticalImpulse;
    float minimumSeparation;

    public float VerticalForceN => stepSeconds > 0f ? verticalImpulse / stepSeconds : 0f;
    public int ContactPairs => sampledColliders.Count;
    public float MinTopSeparationM => sampledColliders.Count > 0 ? minimumSeparation : float.NaN;

    void Awake()
    {
        plate = GetComponent<BoxCollider>();
        plate.providesContacts = true;
        stepSeconds = Time.fixedDeltaTime;
    }

    public void Configure(ArticulationBody selectedBucket)
    {
        calibrationBody = null;
        bucket = selectedBucket;
        bucketColliders.Clear();
        Clear();
        if (!bucket) return;

        // ZX120's inner shell is on its own articulation. The tip marker has
        // kinematic boxes which visually follow the bucket but carry no bucket load.
        var inner = bucket.transform.Find("bucket_inner");
        var marker = bucket.transform.Find("bucket_end_link");
        foreach (var c in bucket.GetComponentsInChildren<Collider>(true))
        {
            if (c.isTrigger || c.attachedRigidbody || (marker && c.transform.IsChildOf(marker))) continue;
            var link = c.GetComponentInParent<ArticulationBody>(true);
            if (link == bucket || (link && inner && link.transform.IsChildOf(inner)))
                bucketColliders.Add(c);
        }
    }

    public void ConfigureCalibration(Rigidbody body)
    {
        Configure(null);
        calibrationBody = body;
    }

    public bool Accepts(Collider other)
    {
        if (!other || other.isTrigger) return false;
        return calibrationBody ? other.attachedRigidbody == calibrationBody : bucketColliders.Contains(other);
    }

    public void Clear()
    {
        sampledColliders.Clear();
        verticalImpulse = 0f;
        minimumSeparation = float.PositiveInfinity;
    }

    // Normal Play runs this after the controller has sampled the preceding step.
    // A caller driving Physics.Simulate manually calls BeginStep before each step.
    public void BeginStep(float dt)
    {
        Clear();
        stepSeconds = dt;
        // Sleeping bodies can omit OnCollisionStay even while supporting load.
        if (bucket) bucket.WakeUp();
        if (calibrationBody) calibrationBody.WakeUp();
    }

    void FixedUpdate() => BeginStep(Time.fixedDeltaTime);
    void OnDisable() => Clear();
    void OnCollisionEnter(Collision collision) => Sample(collision);
    void OnCollisionStay(Collision collision) => Sample(collision);

    void Sample(Collision collision)
    {
        var other = collision.collider;
        if (!isActiveAndEnabled || !Accepts(other) || sampledColliders.Contains(other)) return;

        // The summed pair impulse can have either sign depending on PhysX's
        // internal collider order. Select compressive top-face contacts before
        // taking its vertical magnitude. The plate has a single box collider.
        bool topFace = false;
        for (int i = 0; i < collision.contactCount; i++)
        {
            var contact = collision.GetContact(i);
            if (Mathf.Abs(contact.normal.y) < 0.9f) continue;
            if (plate.transform.InverseTransformPoint(contact.point).y < plate.center.y) continue;
            topFace = true;
            minimumSeparation = Mathf.Min(minimumSeparation, contact.separation);
        }
        if (!topFace) return;
        sampledColliders.Add(other);
        verticalImpulse += Mathf.Abs(collision.impulse.y);
    }
}
