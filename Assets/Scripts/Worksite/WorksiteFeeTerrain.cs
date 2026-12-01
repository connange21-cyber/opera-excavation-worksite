using System;
using System.Collections.Generic;
using UnityEngine;

public partial class SoilParticleSettings
{
    // A heightmap sample stores the average of its footprint. Keep subcolumn heights at
    // cut samples so another pass over the same oblique edge cannot remove its fringe again.
    const int WedgeSubdivisions = 8;
    sealed class WedgeColumn
    {
        public readonly float[] heights = new float[WedgeSubdivisions * WedgeSubdivisions];
        // Only subcolumns touched by a below-resolution stroke need a polygonal surface.
        public Dictionary<int, List<WedgeFacet>> facets;
        public float storedHeight;
        public WedgeColumn(float height)
        {
            storedHeight = height;
            Array.Fill(heights, height);
        }
    }
    sealed class WedgeFacet
    {
        public readonly List<Vector2> points;
        public Vector3 plane; // terrain height = plane.x * local x + plane.y * local z + plane.z
        public WedgeFacet(List<Vector2> points, Vector3 plane) { this.points = points; this.plane = plane; }
    }

    static float PlaneAt(Vector3 plane, Vector2 p) => plane.x*p.x + plane.y*p.y + plane.z;

    // Partition a convex footprint into disjoint pieces; clip >= 0 is inside.
    static List<Vector2> ClipFootprint(List<Vector2> polygon, Vector3 clip, List<WedgeFacet> outside, Vector3 oldSurface)
    {
        var prev = polygon[polygon.Count-1];
        float prevD = PlaneAt(clip, prev);
        bool someInside = false, someOutside = false;
        foreach (var p in polygon)
            if (PlaneAt(clip, p) >= 0) someInside = true; else someOutside = true;
        if (!someOutside) return polygon;
        if (!someInside) return null;
        var kept = new List<Vector2>(polygon.Count+1);
        var rejected = new List<Vector2>(polygon.Count+1);
        foreach (var p in polygon)
        {
            float d = PlaneAt(clip, p);
            if (prevD * d < 0)
            {
                var intersection = Vector2.LerpUnclamped(prev, p, prevD / (prevD - d));
                kept.Add(intersection);
                rejected.Add(intersection);
            }
            if (d >= 0) kept.Add(p);
            if (d <= 0) rejected.Add(p);
            prev = p;
            prevD = d;
        }
        if (rejected.Count >= 3) outside.Add(new WedgeFacet(rejected, oldSurface));
        return kept.Count >= 3 ? kept : null;
    }

    // Integrate the cut thickness on a clipped polygon, preserving untouched pieces
    // and the new floor. Reapplying the same stroke therefore removes exactly zero.
    static float CutFacetRegion(ref List<WedgeFacet> facets, Vector3[] bounds, Vector3 floor,
                                float maxThickness, Vector2 origin, ref Vector3 moment)
    {
        List<WedgeFacet> replacement = null;
        float total = 0;
        for (int i = 0; i < facets.Count; i++)
        {
            var face = facets[i];
            var polygon = face.points;
            var outside = new List<WedgeFacet>();
            foreach (var clip in bounds)
            {
                polygon = ClipFootprint(polygon, clip, outside, face.plane);
                if (polygon == null) break;
            }
            Vector3 thickness = face.plane - floor;
            if (polygon != null) polygon = ClipFootprint(polygon, thickness, outside, face.plane);
            if (polygon != null && float.IsFinite(maxThickness))
                polygon = ClipFootprint(polygon, Vector3.forward*maxThickness - thickness, outside, face.plane);
            float volume = 0;
            if (polygon != null)
            {
                var a = polygon[0];
                for (int j = 1; j+1 < polygon.Count; j++)
                {
                    var b = polygon[j]; var c = polygon[j+1];
                    var ab = b-a; var ac = c-a;
                    float area = Mathf.Abs(ab.x*ac.y - ab.y*ac.x)*.5f;
                    Vector2 center = (a+b+c)/3f;
                    float dv = area * Mathf.Max(0, PlaneAt(thickness, center));
                    volume += dv;
                    moment += dv * new Vector3(origin.x+center.x,
                        .5f*PlaneAt(face.plane + floor, center), origin.y+center.y);
                }
            }
            if (volume <= 0)
            {
                replacement?.Add(face);
                continue;
            }
            if (replacement == null) replacement = facets.GetRange(0, i);
            replacement.AddRange(outside);
            replacement.Add(new WedgeFacet(polygon, floor));
            total += volume;
        }
        if (replacement != null) facets = replacement;
        return total;
    }
    readonly Dictionary<Vector2Int, WedgeColumn> wedgeColumns = new();
    RockObjectDetector lastFeeGrain;

    // toe is the current bottom of the mobilized blade. The swept bed behind it is flat.
    // In front the failure plane makes angle beta with the selected reference.
    internal double ExcavateFeeWedge(BucketRocks bucket, Vector3 toe, Vector3 forward, float depth,
                                     float bladeWidth, float betaDeg, float sweptLength, float maxReach = float.PositiveInfinity)
    {
        if (!TrainingActive || Fee == null || !bucket || !rockPrefab || !(particle_volume > 0) ||
            !(depth > 0 && bladeWidth > 0 && betaDeg > 0 && betaDeg < 90 && sweptLength >= 0 && maxReach >= 0))
            return 0;
        forward = Vector3.ProjectOnPlane(forward, Vector3.up).normalized;
        if (forward.sqrMagnitude < .5f) return 0;
        Vector3 side = Vector3.Cross(Vector3.up, forward);
        Vector3 origin = transform.position, spacing = trainingTerrain.heightmapScale;
        Vector3 localToe = toe - origin;
        float slope = (Fee.HasContactAngles ? Fee.SurfaceSlopeDeg : 0f) * Mathf.Deg2Rad;
        float beta = betaDeg * Mathf.Deg2Rad;
        bool horizontal = Fee.HorizontalFailureReference;
        float forwardAngle = horizontal ? beta : beta + slope;
        // In horizontal mode the sampled terrain clips the ray inside the bounded footprint.
        // Archived cuts use the intersection with the tangent at the lip to bound the search.
        float reach = Mathf.Min(bladeWidth, maxReach);
        if (!horizontal)
            reach = Mathf.Min(reach, depth * Mathf.Cos(slope) * Mathf.Max(0, Mathf.Cos(forwardAngle)) / Mathf.Sin(beta));
        // Follow the actual oriented tooth face. A heel pointing ahead of the toe,
        // or deeper into the soil, cannot bound an extra rear failure region.
        Vector2 face = Fee.FaceInSection;
        float backRun = -face.x, riseOverSurface = face.y + backRun * Mathf.Tan(slope);
        float rearReach = sweptLength > 0 && backRun > 1e-6f && riseOverSurface > 1e-6f
            ? Mathf.Min(depth * backRun / riseOverSurface, bladeWidth) : 0f;
        float tangent = reach > 0 ? Mathf.Tan(forwardAngle) : 0;
        float rakeTangent = rearReach > 0 ? face.y / backRun : 0;
        float halfWidth = bladeWidth * .5f;
        Vector3 back = localToe - forward * (sweptLength + rearReach), front = localToe + forward * reach;
        Vector3 margin = new Vector3(Mathf.Abs(side.x), 0, Mathf.Abs(side.z)) * halfWidth;
        Vector3 min = Vector3.Min(back, front) - margin, max = Vector3.Max(back, front) + margin;
        int last = trainingTerrain.heightmapResolution - 1;
        int x0 = Mathf.Max(0, Mathf.CeilToInt(min.x / spacing.x - .5f)), x1 = Mathf.Min(last, Mathf.FloorToInt(max.x / spacing.x + .5f));
        int z0 = Mathf.Max(0, Mathf.CeilToInt(min.z / spacing.z - .5f)), z1 = Mathf.Min(last, Mathf.FloorToInt(max.z / spacing.z + .5f));
        if (x1 < x0 || z1 < z0) return 0;
        var rect = new RectInt(x0, z0, x1-x0+1, z1-z0+1);
        var before = trainingTerrain.GetHeights(x0, z0, rect.width, rect.height);
        var next = (float[,])before.Clone();
        var centroids = new Vector3[rect.height, rect.width];
        float verticalTolerance = spacing.y / 32766f;
        float sampleStep = Mathf.Min(spacing.x, spacing.z);
        // A horizontal plane can cross a shallow soil layer well inside its search bound.
        float nominalReach = horizontal ? Mathf.Min(reach, depth / tangent) : reach;
        bool thin = nominalReach + sweptLength + rearReach <= 2f*sampleStep/WedgeSubdivisions;
        float maxThickness = -1;

        // Do not jump a second bank across a resolved air gap along the failure plane.
        bool ConnectedToEdge(float x, float z, float distance)
        {
            for (float advance = sampleStep; advance + .5f * sampleStep < distance; advance += sampleStep)
            {
                float behind = distance - advance;
                float gx = Mathf.Clamp((x - forward.x * behind) / spacing.x - x0, 0, rect.width - 1);
                float gz = Mathf.Clamp((z - forward.z * behind) / spacing.z - z0, 0, rect.height - 1);
                int ix = (int)gx, iz = (int)gz, jx = Mathf.Min(ix + 1, rect.width - 1), jz = Mathf.Min(iz + 1, rect.height - 1);
                float h0 = Mathf.Lerp(before[iz,ix], before[iz,jx], gx-ix);
                float h1 = Mathf.Lerp(before[jz,ix], before[jz,jx], gx-ix);
                if (Mathf.Lerp(h0, h1, gz-iz) * spacing.y + verticalTolerance < localToe.y + advance * tangent) return false;
            }
            return true;
        }

        float LoadableThickness()
        {
            if (maxThickness >= 0) return maxThickness;
            float lo = depth + verticalTolerance, hi = spacing.y;
            if (lo >= hi || Fee.HorizontalLimitN(hi) <= Fee.AvailableN)
                return maxThickness = float.PositiveInfinity;
            for (int i = 0; i < 22; i++)
            {
                float mid = .5f*(lo+hi);
                if (Fee.HorizontalLimitN(mid) <= Fee.AvailableN) lo = mid;
                else hi = mid;
            }
            return maxThickness = lo;
        }

        float CutFootprint(ref List<WedgeFacet> facets, float surface, Vector2 p0, Vector2 size, ref Vector3 volumeMoment)
        {
            var top = new Vector3(0, 0, surface);
            facets ??= new List<WedgeFacet> { new(new List<Vector2> {
                Vector2.zero, new(size.x, 0), size, new(0, size.y) }, top) };
            var offset = new Vector3(p0.x-localToe.x, 0, p0.y-localToe.z);
            var along = new Vector3(forward.x, forward.z, Vector3.Dot(offset, forward));
            var across = new Vector3(side.x, side.z, Vector3.Dot(offset, side));
            float limit = LoadableThickness();
            float removed = 0;
            // Express all clipping planes in subcolumn-local metres to retain
            // accuracy for millimetre-wide strips far from the terrain origin.
            var footprint = new Vector3[5];
            footprint[0] = Vector3.forward*halfWidth + across;
            footprint[1] = Vector3.forward*halfWidth - across;
            for (int part = 0; part < 3; part++)
            {
                float start, end, gradient;
                if (part == 0) { start = 0; end = reach; gradient = tangent; }
                else if (part == 1) { start = -sweptLength; end = 0; gradient = 0; }
                else { start = -sweptLength-rearReach; end = -sweptLength; gradient = -rakeTangent; }
                if (end <= start) continue;
                var floor = along * gradient + Vector3.forward*(localToe.y - (part == 2 ? end*gradient : 0));
                if (part == 2)
                {
                    var center = .5f*size;
                    if (!bucket.IsLoadingPoint(origin + new Vector3(p0.x+center.x, Mathf.Max(0, PlaneAt(floor, center)), p0.y+center.y))) continue;
                }
                footprint[2] = along - Vector3.forward*start;
                footprint[3] = Vector3.forward*end - along;
                footprint[4] = floor;
                removed += CutFacetRegion(ref facets, footprint, floor, limit, p0, ref volumeMoment);
                // Clamp the cut to the base of the Terrain if the mathematical floor crosses it.
                float minFloor = floor.z + Mathf.Min(0, floor.x*size.x) + Mathf.Min(0, floor.y*size.y);
                if (minFloor < 0)
                {
                    footprint[4] = -floor;
                    removed += CutFacetRegion(ref facets, footprint, Vector3.zero, limit, p0, ref volumeMoment);
                }
            }
            return removed;
        }

        bool edited = false;
        for (int z = z0; z <= z1; ++z)
        for (int x = x0; x <= x1; ++x)
        {
            var key = new Vector2Int(x, z);
            wedgeColumns.TryGetValue(key, out var column);
            float oldY = before[z-z0,x-x0] * spacing.y;
            // Deposits from settled particles move the actual surface between FEE calls.
            if (column != null && column.storedHeight != oldY)
            {
                float shift = oldY - column.storedHeight;
                for (int i = 0; i < column.heights.Length; ++i) column.heights[i] += shift;
                if (column.facets != null)
                    foreach (var surface in column.facets.Values)
                        foreach (var facet in surface) facet.plane.z += shift;
                column.storedHeight = oldY;
            }
            float left = Mathf.Max(0,x-.5f)*spacing.x, right = Mathf.Min(last,x+.5f)*spacing.x;
            float near = Mathf.Max(0,z-.5f)*spacing.z, far = Mathf.Min(last,z+.5f)*spacing.z;
            var subSize = new Vector2(right-left, far-near)/WedgeSubdivisions;
            float alongMargin = .5f*(Mathf.Abs(forward.x)*subSize.x + Mathf.Abs(forward.z)*subSize.y);
            float sideMargin = .5f*(Mathf.Abs(side.x)*subSize.x + Mathf.Abs(side.z)*subSize.y);
            float thicknessSum = 0;
            Vector3 moment = Vector3.zero;
            for (int iz = 0; iz < WedgeSubdivisions; ++iz)
            for (int ix = 0; ix < WedgeSubdivisions; ++ix)
            {
                float sx = Mathf.Lerp(left, right, (ix+.5f)/WedgeSubdivisions);
                float sz = Mathf.Lerp(near, far, (iz+.5f)/WedgeSubdivisions);
                float dx = sx-localToe.x, dz = sz-localToe.z;
                float along = dx*forward.x + dz*forward.z;
                int i = iz*WedgeSubdivisions+ix;
                float across = Mathf.Abs(dx*side.x + dz*side.z);
                float surface = column?.heights[i] ?? oldY;
                List<WedgeFacet> facets = null;
                column?.facets?.TryGetValue(i, out facets);
                if (thin || facets != null)
                {
                    if (along + alongMargin < -sweptLength - rearReach || along - alongMargin > reach ||
                        across-sideMargin > halfWidth || !ConnectedToEdge(sx, sz, along)) continue;
                    var p0 = new Vector2(left+ix*subSize.x, near+iz*subSize.y);
                    Vector3 volumeMoment = Vector3.zero;
                    float volume = CutFootprint(ref facets, surface, p0, subSize, ref volumeMoment);
                    if (volume <= 0) continue;
                    if (column == null) wedgeColumns[key] = column = new WedgeColumn(oldY);
                    column.facets ??= new Dictionary<int,List<WedgeFacet>>();
                    column.facets[i] = facets;
                    float area = subSize.x*subSize.y;
                    column.heights[i] -= volume/area;
                    thicknessSum += volume/area;
                    moment += volumeMoment/area;
                    continue;
                }
                if (along < -sweptLength - rearReach || along > reach || across > halfWidth) continue;
                float behind = Mathf.Max(0, -along - sweptLength);
                float floor = Mathf.Max(0, localToe.y + Mathf.Max(0, along)*tangent + behind*rakeTangent);
                if (behind > 0 && !bucket.IsLoadingPoint(origin + new Vector3(sx, floor, sz))) continue;
                float thickness = surface - floor;
                if (thickness <= 0 || !ConnectedToEdge(sx, sz, along)) continue;
                // A bank can rise above the surface elevation measured at the lip.
                // Keep soil above the same failure plane if its local cut is too deep
                // for the available blade load. A higher absolute elevation alone is no barrier.
                if (thickness > depth + verticalTolerance && Fee.HorizontalLimitN(thickness) > Fee.AvailableN) continue;
                if (column == null) wedgeColumns[key] = column = new WedgeColumn(oldY);
                column.heights[i] = floor;
                thicknessSum += thickness;
                moment += new Vector3(sx, (floor+surface)*.5f, sz) * thickness;
            }
            if (thicknessSum <= 0) continue;
            centroids[z-z0,x-x0] = origin + moment / thicknessSum;
            double sum = 0;
            foreach (float y in column.heights) sum += y;
            next[z-z0,x-x0] = Mathf.Min(before[z-z0,x-x0], (float)(sum / column.heights.Length / spacing.y));
            edited = true;
        }
        if (!edited) return 0;
        trainingTerrain.SetHeightsDelayLOD(x0, z0, next);
        var after = trainingTerrain.GetHeights(x0, z0, rect.width, rect.height);
        double ColumnArea(int x, int z) => (double)spacing.x * spacing.z *
            (x == 0 || x == last ? .5 : 1) * (z == 0 || z == last ? .5 : 1);
        double totalRemoved = 0;
        for (int z = z0; z <= z1; ++z)
        for (int x = x0; x <= x1; ++x)
            totalRemoved += ColumnArea(x, z) * spacing.y * Math.Max(0, (double)before[z-z0,x-x0] - after[z-z0,x-x0]);
        if (totalRemoved <= 0) return 0;
        // Balance parcels so that a cut just over a multiple of the nominal volume
        // does not create a nearly massless final rigidbody.
        int parcelsLeft = Mathf.CeilToInt((float)(totalRemoved / particle_volume));
        double parcelSize = totalRemoved / parcelsLeft;
        double inside = 0, outside = 0, parcel = 0, parcelSource = 0;
        Vector3 firstMoment = Vector3.zero;
        for (int z = z0; z <= z1; ++z)
        for (int x = x0; x <= x1; ++x)
        {
            double oldY = (double)before[z-z0,x-x0] * spacing.y, newY = (double)after[z-z0,x-x0] * spacing.y;
            if (wedgeColumns.TryGetValue(new Vector2Int(x,z), out var column)) column.storedHeight = (float)newY;
            if (newY >= oldY) continue;
            double area = ColumnArea(x,z);
            double volume = (oldY - newY) * area;
            double fraction = Math.Clamp(AccountColumn(x, z, area, oldY, newY, 0, false, ref inside, ref outside) / volume, 0, 1);
            Vector3 center = centroids[z-z0,x-x0];
            while (volume > 0)
            {
                double add = parcelsLeft == 1 ? volume : Math.Min(volume, parcelSize-parcel);
                parcel += add;
                parcelSource += add * fraction;
                firstMoment += center * (float)add;
                volume -= add;
                if (parcelsLeft == 1 || parcel < parcelSize) break;
                EmitFeeParcel(bucket, toe, forward, firstMoment/(float)parcel, parcel, parcelSource);
                parcel = parcelSource = 0;
                firstMoment = Vector3.zero;
                parcelsLeft--;
            }
        }
        if (parcel > 0) EmitFeeParcel(bucket, toe, forward, firstMoment/(float)parcel, parcel, parcelSource);
        TrainingInsideCutM3 += inside;
        TrainingOutsideCutM3 += outside;
        trainingTerrainDirty = true;
        cutBox.MarkChanged(rect);
        fillBox.MarkChanged(rect);
        return inside + outside;
    }

    void SetFeeGrainVolume(RockObjectDetector grain, double volume)
    {
        grain.VolumeM3 = volume;
        float scale = Mathf.Pow((float)(volume / particle_volume), 1f/3f);
        grain.transform.localScale = rockPrefab.transform.localScale * scale;
        grain.GetComponent<Rigidbody>().mass = (float)(Fee.DensityKgM3 * volume);
    }

    void EmitFeeParcel(BucketRocks bucket, Vector3 toe, Vector3 forward, Vector3 centroid, double volume, double source)
    {
        TrainingEmittedM3 += volume;
        // Grow a nearby, freshly released fragment when the next cut is small. A carried
        // or settled-away grain cannot acquire new material from the cutting face.
        var grain = lastFeeGrain;
        bool grow = grain && grain.VolumeM3 + volume <= particle_volume && grain.gameObject.activeSelf &&
            !grain.WasInTrainingPayload && !grain.TrainingCarried &&
            (grain.transform.position - grain.trainingSpawn).sqrMagnitude < particleVisualRadius*particleVisualRadius &&
            Vector3.ProjectOnPlane(grain.transform.position-centroid,Vector3.up).sqrMagnitude < particleVisualRadius*particleVisualRadius &&
            Mathf.Abs(grain.transform.position.y-centroid.y) < particleVisualRadius*2f;
        double total = grow ? grain.VolumeM3 + volume : volume;
        float radius = particleVisualRadius * Mathf.Pow((float)(total/particle_volume),1f/3f);
        Vector3 position = grow ? grain.transform.position : centroid;
        // A chip in contact with the teeth enters along the same mouth inset used by
        // ordinary cutting. Material that failed farther up the wedge stays at its face.
        if (!grow && Vector3.Dot(centroid-toe, forward) <= particleVisualRadius && bucket.IsLoadingPoint(centroid))
            position = GetBucketInteriorSpawnPoint(centroid, bucket.transform.position, Vector3.up);
        Vector3 local = position - transform.position;
        position.y = Mathf.Max(position.y, transform.position.y + trainingTerrain.GetInterpolatedHeight(
            local.x/trainingTerrain.size.x, local.z/trainingTerrain.size.z) + radius);
        // The void can be narrower than a rigid sphere. Let fragments sit on each other
        // at the release site instead of injecting overlapping colliders into PhysX.
        foreach (var rock in rocks)
        {
            if (grow && rock == grain.gameObject) continue;
            float clearance = radius + particleVisualRadius * rock.transform.localScale.x / rockPrefab.transform.localScale.x;
            Vector3 offset = position - rock.transform.position;
            float dy2 = clearance*clearance - offset.x*offset.x - offset.z*offset.z;
            if (dy2 > 0 && offset.y*offset.y < dy2) position.y = rock.transform.position.y + Mathf.Sqrt(dy2);
        }
        if (grow)
        {
            grain.transform.position = position;
            SetFeeGrainVolume(grain, total);
        }
        else
        {
            lastFeeGrain = grain = CreateRock(position, bucket, null, volume);
            TrainingDugCount++;
        }
        grain.CutZoneSourceM3 += source;
    }
}
