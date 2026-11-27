using System;
using UnityEngine;

[DisallowMultipleComponent]
public sealed class ZX120DirectShearApparatus : MonoBehaviour
{
    public const float InsideLengthM = 1.46f;
    public const float InsideWidthM = 1.26f;
    public const float SplitHeightM = 0.38f;
    public const float TravelLimitM = 0.36f;
    public const float InitialAreaM2 = InsideLengthM * InsideWidthM;
    public const float WallTopM = 1.04f;
    const float WallThickness = 0.045f;
    const float SplitGap = 0.012f;
    const float PlatenThickness = 0.045f;

    static readonly Color LowerColor = new Color(0.16f, 0.44f, 0.58f);
    static readonly Color UpperColor = new Color(0.87f, 0.46f, 0.13f);
    static readonly Color PlatenColor = new Color(0.35f, 0.49f, 0.52f);

    Rigidbody upper;
    Rigidbody platen;
    ZX120ShearPlatenSensor platenSensor;
    PhysicsMaterial edgeMaterial;
    float initialX;
    float stepSeconds;
    float initialMomentum;

    public float CommandedDisplacementM { get; private set; }
    public float DisplacementM => upper ? upper.position.x - initialX : 0f;
    public float OverlapAreaM2 => Mathf.Max(0f, InsideLengthM - Mathf.Abs(DisplacementM)) * InsideWidthM;
    public float PlatenBottomM => platen ? platen.position.y - transform.position.y - PlatenThickness / 2f : 0f;
    public bool IsConfined => upper && platen && Mathf.Abs(DisplacementM) <= TravelLimitM + 0.01f
        && PlatenBottomM > SplitHeightM + SplitGap && PlatenBottomM < WallTopM;
    public float NormalReactionN => stepSeconds > 0f ? platenSensor.UpwardImpulse / stepSeconds : 0f;

    // The guided upper box and lid have no external horizontal force during the solver
    // step except soil contacts. Their internal guide reactions cancel when summed.
    // Momentum loss measures full normal AND tangential contact impulses, signed
    // positive when the soil opposes +X motion.
    public float HorizontalResistanceN => stepSeconds > 0f
        ? (initialMomentum - HorizontalMomentum()) / stepSeconds : 0f;

    float HorizontalMomentum() => upper.mass * upper.linearVelocity.x + platen.mass * platen.linearVelocity.x;

    public void Build(Transform specimenRoot, float initialSpecimenTopM)
    {
        if (upper || !specimenRoot) throw new InvalidOperationException("Build a fresh shear box with a specimen root.");

        edgeMaterial = new PhysicsMaterial("Shear box split guards")
        {
            staticFriction = 0f, dynamicFriction = 0f, frictionCombine = PhysicsMaterialCombine.Minimum
        };

        var lower = CreateChild("Lower box (fixed)", transform);
        BuildCase(lower, 0f, SplitHeightM - SplitGap / 2f, LowerColor);
        SolidCube("Specimen base", lower, Vector3.down * WallThickness / 2f,
            new Vector3(InsideLengthM + 2f * WallThickness, WallThickness, InsideWidthM + 2f * WallThickness), LowerColor);

        var upperTransform = CreateChild("Upper box (+X travel)", transform);
        upper = upperTransform.gameObject.AddComponent<Rigidbody>();
        ConfigureGuidedBody(upper, 2000f);
        upper.constraints = RigidbodyConstraints.FreezePositionY | RigidbodyConstraints.FreezePositionZ |
                            RigidbodyConstraints.FreezeRotation;
        initialX = upper.position.x;
        BuildCase(upperTransform, SplitHeightM + SplitGap / 2f, WallTopM, UpperColor);

        // Smooth covers close the newly exposed portions beside the overlap section.
        // Keep the lower guard on the advancing side, the upper guard on the retreating side.
        float extension = TravelLimitM + 2f * WallThickness;
        var guardSize = new Vector3(extension, 0.018f, InsideWidthM + 2f * WallThickness);
        float offset = (InsideLengthM + extension) / 2f;
        SolidCube("Fixed split guard", lower, new Vector3(offset, SplitHeightM - (SplitGap + guardSize.y) / 2f, 0f),
            guardSize, LowerColor).sharedMaterial = edgeMaterial;
        SolidCube("Moving split guard", upperTransform, new Vector3(-offset, SplitHeightM + (SplitGap + guardSize.y) / 2f, 0f),
            guardSize, UpperColor).sharedMaterial = edgeMaterial;

        var lid = CreateChild("Normal load platen (free Y)", transform);
        lid.localPosition = new Vector3(0f, initialSpecimenTopM + 0.004f + PlatenThickness / 2f, 0f);
        var lidShape = lid.gameObject.AddComponent<BoxCollider>();
        lidShape.size = new Vector3(InsideLengthM - 0.014f, PlatenThickness, InsideWidthM - 0.014f);
        lidShape.providesContacts = true;
        // The load-bearing face is continuous. Ribs reveal the specimen in the Game view.
        for (int i = -1; i <= 1; i++)
            VisualBar("Platen rib", lid, Vector3.forward * (i * (lidShape.size.z - 0.05f) / 2f),
                new Vector3(lidShape.size.x, PlatenThickness, 0.05f), PlatenColor);
        VisualBar("Platen crossbar", lid, Vector3.zero, new Vector3(0.09f, PlatenThickness, lidShape.size.z), PlatenColor);
        VisualBar("Platen ram", lid, Vector3.up * 0.16f, new Vector3(0.075f, 0.32f, 0.075f), PlatenColor);

        platen = lid.gameObject.AddComponent<Rigidbody>();
        ConfigureGuidedBody(platen, 80f);
        platenSensor = lid.gameObject.AddComponent<ZX120ShearPlatenSensor>();
        platenSensor.SpecimenRoot = specimenRoot;
        var guide = lid.gameObject.AddComponent<ConfigurableJoint>();
        guide.connectedBody = upper;
        guide.xMotion = guide.zMotion = ConfigurableJointMotion.Locked;
        guide.yMotion = ConfigurableJointMotion.Free;
        guide.angularXMotion = guide.angularYMotion = guide.angularZMotion = ConfigurableJointMotion.Locked;
        guide.enableCollision = false;

        var fixedShapes = lower.GetComponentsInChildren<BoxCollider>();
        var movingShapes = upperTransform.GetComponentsInChildren<BoxCollider>();
        foreach (var fixedShape in fixedShapes)
        {
            if (!fixedShape.enabled) continue;
            Physics.IgnoreCollision(fixedShape, lidShape);
            foreach (var movingShape in movingShapes)
                if (movingShape.enabled) Physics.IgnoreCollision(fixedShape, movingShape);
        }
        Physics.SyncTransforms();
    }

    // Read the previous step's sensors BEFORE making this call once per physics step.
    public void BeginStep(float normalStressKPa, float shearSpeedMps, float maxDisplacementM, float dt)
        => BeginStep(normalStressKPa, shearSpeedMps, maxDisplacementM, dt, ZX120NormalControl.ConstantStress);

    public void BeginStep(float normalTarget, float shearSpeedMps, float maxDisplacementM, float dt,
        ZX120NormalControl control)
    {
        if (!upper || !platen || !(dt > 0f)) throw new InvalidOperationException("The apparatus requires a positive physics step.");
        stepSeconds = dt;
        platenSensor.UpwardImpulse = 0f;
        upper.WakeUp();
        platen.WakeUp();
        CommandedDisplacementM = Mathf.MoveTowards(CommandedDisplacementM,
            Mathf.Clamp(maxDisplacementM, 0f, TravelLimitM), Mathf.Max(0f, shearSpeedMps) * dt);
        var velocity = upper.linearVelocity;
        velocity.x = Mathf.Clamp((CommandedDisplacementM - DisplacementM) / dt, -2f, 2f);
        upper.linearVelocity = velocity;
        initialMomentum = HorizontalMomentum();
        // Gravity is disabled for the platen so its own weight is already tared.
        float forceN = 1000f * Mathf.Max(0f, normalTarget);
        if (control == ZX120NormalControl.ConstantStress) forceN *= OverlapAreaM2;
        platen.AddForce(Vector3.down * forceN, ForceMode.Force);
    }

    static void ConfigureGuidedBody(Rigidbody body, float mass)
    {
        body.mass = mass;
        body.useGravity = false;
        body.linearDamping = 0f;
        body.angularDamping = 0f;
        body.sleepThreshold = 0f;
        body.solverIterations = 24;
        body.solverVelocityIterations = 12;
    }

    static void BuildCase(Transform parent, float bottom, float top, Color color)
    {
        float halfX = (InsideLengthM + WallThickness) / 2f;
        float halfZ = (InsideWidthM + WallThickness) / 2f;
        float middle = (top + bottom) / 2f;
        for (int sign = -1; sign <= 1; sign += 2)
        {
            AddWall(parent, new Vector3(sign * halfX, middle, 0f), new Vector3(WallThickness, top - bottom, InsideWidthM));
            AddWall(parent, new Vector3(0f, middle, sign * halfZ), new Vector3(InsideLengthM + 2f * WallThickness, top - bottom, WallThickness));
            foreach (float railY in new[] { bottom + 0.01f, top - 0.01f })
            {
                VisualBar("Case frame", parent, new Vector3(sign * halfX, railY, 0f),
                    new Vector3(WallThickness, 0.023f, InsideWidthM), color);
                VisualBar("Case frame", parent, new Vector3(0f, railY, sign * halfZ),
                    new Vector3(InsideLengthM + 2f * WallThickness, 0.023f, WallThickness), color);
            }
            for (int z = -1; z <= 1; z += 2)
                VisualBar("Corner post", parent, new Vector3(sign * halfX, middle, z * halfZ),
                    new Vector3(WallThickness, top - bottom, WallThickness), color);
        }
    }

    static Transform CreateChild(string objectName, Transform parent)
    {
        var child = new GameObject(objectName).transform;
        child.SetParent(parent, false);
        return child;
    }

    static void AddWall(Transform parent, Vector3 center, Vector3 dimensions)
    {
        var wall = parent.gameObject.AddComponent<BoxCollider>();
        wall.center = center;
        wall.size = dimensions;
    }

    static BoxCollider SolidCube(string objectName, Transform parent, Vector3 center, Vector3 size, Color color)
    {
        var cube = GameObject.CreatePrimitive(PrimitiveType.Cube);
        cube.name = objectName;
        cube.transform.SetParent(parent, false);
        cube.transform.localPosition = center;
        cube.transform.localScale = size;
        var appearance = new MaterialPropertyBlock();
        appearance.SetColor("_Color", color);
        appearance.SetColor("_BaseColor", color);
        cube.GetComponent<Renderer>().SetPropertyBlock(appearance);
        return cube.GetComponent<BoxCollider>();
    }

    static void VisualBar(string objectName, Transform parent, Vector3 center, Vector3 size, Color color)
        => SolidCube(objectName, parent, center, size, color).enabled = false;

    void OnDestroy()
    {
        if (edgeMaterial) Destroy(edgeMaterial);
    }
}

// Only the underside of the guided platen carries normal load. Ignore side contacts
// and apparatus geometry; resolve the upward compression magnitude for each pair.
sealed class ZX120ShearPlatenSensor : MonoBehaviour
{
    internal Transform SpecimenRoot;
    internal float UpwardImpulse;

    void OnCollisionEnter(Collision collision) => Sample(collision);
    void OnCollisionStay(Collision collision) => Sample(collision);

    void Sample(Collision collision)
    {
        if (!collision.rigidbody || !collision.rigidbody.transform.IsChildOf(SpecimenRoot)) return;
        for (int i = 0; i < collision.contactCount; i++)
        {
            var p = collision.GetContact(i);
            if (p.point.y >= transform.position.y || Mathf.Abs(p.normal.y) < 0.75f) continue;
            UpwardImpulse += Mathf.Abs(collision.impulse.y);
            break;
        }
    }
}
