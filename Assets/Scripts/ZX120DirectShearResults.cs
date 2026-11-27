using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Linq;
using System.Text;
using UnityEngine;

public sealed class ZX120DirectShearResults
{
    struct Sample
    {
        public float time, displacement, normal, shear, area;
        public float Sigma => normal / area / 1000f;
        public float Tau => shear / area / 1000f;
    }

    sealed class Run
    {
        public int id;
        public float stick, target;
        public ZX120NormalControl control;
        public bool complete, valid, softened;
        public int peakIndex = -1;
        public float tailMean;
        public float seatedHeight, seatedSolidFraction;
        public readonly List<Sample> samples = new List<Sample>();
        public Sample Peak => samples[peakIndex];
    }

    sealed class Series
    {
        public Run[] runs;
        public int levels;
        public bool hasFit;
        public double c, slope, phi, r2;
        public string status, peakReadings;
        public bool Physical => hasFit && slope >= 0 && c >= 0;
        public double Line(double sigma) => c + slope * sigma;

        // The fitted envelope passes through (sigma, Line(sigma)). The radius to
        // tangency is perpendicular to this line and ends on the sigma axis.
        public void Circle(double sigma, out double center, out double radius)
        {
            double tau = Line(sigma);
            center = sigma + slope * tau;
            radius = tau * Math.Sqrt(1 + slope * slope);
        }
    }

    readonly List<Run> runs = new List<Run>();
    readonly Dictionary<float, Series> seriesCache = new Dictionary<float, Series>();
    Run active;
    int nextId = 1;
    static readonly CultureInfo Invariant = CultureInfo.InvariantCulture;
    static bool Finite(float value) => !float.IsNaN(value) && !float.IsInfinity(value);

    public void BeginRun(float stickForce, float targetNormalKPa)
        => BeginRun(stickForce, targetNormalKPa, ZX120NormalControl.ConstantStress);

    public void BeginRun(float stickForce, float normalTarget, ZX120NormalControl control)
    {
        if (active != null) EndRun(false);
        active = new Run { id = nextId++, stick = stickForce, target = normalTarget, control = control };
        runs.Add(active);
    }

    public void RecordSeating(float height, float solidFraction)
    {
        if (active == null) return;
        active.seatedHeight = height;
        active.seatedSolidFraction = solidFraction;
    }

    // Log forces from the same time window and the overlap area for that window.
    // Positive normal denotes compression. Positive shear resists box movement.
    public void AddSample(float timeS, float displacementM, float normalN, float shearN, float areaM2)
    {
        if (active == null || !Finite(timeS) || !Finite(displacementM) || !Finite(normalN)
            || !Finite(shearN) || !Finite(areaM2) || areaM2 <= 0) return;

        var sample = new Sample {
            time = timeS, displacement = displacementM, normal = normalN, shear = shearN, area = areaM2
        };
        active.samples.Add(sample);
        if (sample.normal > 0 && sample.shear > 0 &&
            (active.peakIndex < 0 || sample.Tau > active.Peak.Tau))
            active.peakIndex = active.samples.Count - 1;
    }

    public void EndRun(bool valid = true)
    {
        if (active == null) return;
        Run run = active;
        active = null;
        run.complete = true;
        if (run.peakIndex >= 0 && run.samples.Count >= 2)
        {
            float first = run.samples[0].displacement;
            float last = run.samples[run.samples.Count - 1].displacement;
            run.valid = valid && last > first;
            if (run.valid)
            {
                // A maximum in a finite stroke is not itself proof of failure.
                float tailStart = first + 0.9f * (last - first);
                run.tailMean = run.samples.Where(s => s.displacement >= tailStart).Average(s => s.Tau);
                run.softened = run.Peak.displacement < tailStart && run.tailMean <= 0.95f * run.Peak.Tau;
            }
        }
        seriesCache.Remove(run.stick);
    }

    public void DiscardRun()
    {
        if (active == null) return;
        runs.Remove(active);
        active = null;
    }

    public void Clear()
    {
        active = null;
        runs.Clear();
        seriesCache.Clear();
        nextId = 1;
    }

    Series Analyze(float stick)
    {
        if (seriesCache.TryGetValue(stick, out var cached)) return cached;
        var series = new Series { runs = runs.Where(r => r.valid && r.stick == stick).ToArray() };
        // Give every specified stress level equal weight if some trials are repeated.
        var levels = series.runs.GroupBy(r => r.target)
            .Select(g => new { x = g.Average(r => (double)r.Peak.Sigma),
                               y = g.Average(r => (double)r.Peak.Tau) }).ToArray();
        series.levels = levels.Length;
        series.status = "Need 3 distinct normal loads";
        if (levels.Length >= 3)
        {
            double xMean = levels.Average(p => p.x);
            double yMean = levels.Average(p => p.y);
            double xx = levels.Sum(p => (p.x - xMean) * (p.x - xMean));
            series.status = "Measured normal stress has insufficient spread";
            if (xx > 1e-12 * Math.Max(1, xMean * xMean))
            {
                series.hasFit = true;
                series.slope = levels.Sum(p => (p.x - xMean) * (p.y - yMean)) / xx;
                series.c = yMean - series.slope * xMean;
                series.phi = Math.Atan(series.slope) * 180 / Math.PI;
                double yy = levels.Sum(p => (p.y - yMean) * (p.y - yMean));
                double residual = levels.Sum(p => Math.Pow(p.y - series.Line(p.x), 2));
                series.r2 = yy > 1e-12 ? 1 - residual / yy : double.NaN;
                if (!series.Physical) series.status = "Negative fit parameter prevents circle inference";
                else if (series.runs.Any(r => !r.softened)) series.status = "Softening unconfirmed within the stroke";
                else series.status = "Post-peak softening observed";
            }
        }
        seriesCache[stick] = series;
        return series;
    }

    public string Summary(float stickForce)
    {
        Series s = Analyze(stickForce);
        if (!s.hasFit) return $"{s.runs.Length} completed / {s.levels} load levels. {s.status}.";
        string quality = double.IsNaN(s.r2) ? "n/a" : s.r2.ToString("0.00", Invariant);
        return $"Apparent c = {s.c:0.##} kPa, phi = {s.phi:0.#}°, R² = {quality}. {s.status}.";
    }

    public string PeakReadings(float stickForce)
    {
        Series series = Analyze(stickForce);
        if (series.runs.Length == 0) return "";
        if (series.peakReadings != null) return series.peakReadings;
        var lines = new StringBuilder("Normal target   |   Force at peak stress   |   Travel");
        foreach (Run run in series.runs.OrderBy(r => r.target).ThenBy(r => r.id))
        {
            Sample peak = run.Peak;
            lines.Append(FormattableString.Invariant(
                $"\n{run.target:G4} {(run.control == ZX120NormalControl.ConstantStress ? "kPa" : "kN")}     {peak.shear:0} N     {1000f * peak.displacement:0.#} mm"));
            if (!run.softened) lines.Append(" *");
        }
        if (series.runs.Any(r => !r.softened))
            lines.Append("\n* Softening unconfirmed within the stroke.");
        series.peakReadings = lines.ToString();
        return series.peakReadings;
    }

    static string F(double value) => value.ToString("G9", Invariant);
    static string Row(params double[] values) => string.Join(",", values.Select(F));

    public string Export(string optionalRootDirectory = null)
    {
        string root = optionalRootDirectory ?? Path.Combine(Application.persistentDataPath, "DirectShear");
        string folder = Path.Combine(root, DateTime.Now.ToString("yyyyMMdd_HHmmss_fff", Invariant)
            + "_" + Guid.NewGuid().ToString("N").Substring(0, 6));
        Directory.CreateDirectory(folder);
        using (var samples = File.CreateText(Path.Combine(folder, "samples.csv")))
        using (var peaks = File.CreateText(Path.Combine(folder, "peaks.csv")))
        {
            samples.WriteLine("run,stick_force_setting,target_normal_kPa,target_normal_kN,loading_mode,time_s,travel_m,measured_normal_N,measured_shear_N,overlap_area_m2,normal_kPa,shear_kPa");
            peaks.WriteLine("run,stick_force_setting,target_normal_kPa,target_normal_kN,loading_mode,status,criterion,sigma_at_peak_kPa,peak_tau_kPa,normal_at_peak_N,shear_at_peak_N,travel_at_peak_m,time_at_peak_s,max_shear_force_N,last_10pct_mean_tau_kPa,seated_height_m,seated_collider_solid_fraction");
            foreach (Run run in runs)
            {
                bool pressure = run.control == ZX120NormalControl.ConstantStress;
                string id = Row(run.id, run.stick) + "," + (pressure ? F(run.target) : "") + "," +
                            (pressure ? "" : F(run.target)) + "," + run.control;
                foreach (Sample p in run.samples)
                    samples.WriteLine(id + "," + Row(p.time, p.displacement, p.normal, p.shear, p.area, p.Sigma, p.Tau));
                string state = !run.complete ? "in_progress" : run.valid ? "complete" : "excluded";
                string seating = run.seatedHeight > 0 ? Row(run.seatedHeight, run.seatedSolidFraction) : ",";
                if (!run.valid) { peaks.WriteLine(id + "," + state + ",,,,,,,,,," + seating); continue; }
                Sample peak = run.Peak;
                string criterion = run.softened ? "tail_softened_5pct" : "observed_stroke_maximum";
                peaks.WriteLine(id + "," + state + "," + criterion + "," + Row(peak.Sigma, peak.Tau, peak.normal,
                    peak.shear, peak.displacement, peak.time, run.samples.Max(p => p.shear), run.tailMean) + "," + seating);
            }
        }

        using (var fits = File.CreateText(Path.Combine(folder, "fits.csv")))
        using (var circles = File.CreateText(Path.Combine(folder, "inferred_circles.csv")))
        {
            fits.WriteLine("stick_force_setting,valid_runs,distinct_target_loads,status,apparent_c_kPa,tan_phi,phi_deg,R_squared");
            circles.WriteLine("stick_force_setting,run,measured_peak_normal_kPa,measured_peak_shear_kPa,fitted_tangent_shear_kPa,inferred_center_kPa,inferred_radius_kPa,inferred_sigma3_kPa,inferred_sigma1_kPa");
            foreach (float stick in runs.Select(r => r.stick).Distinct().OrderBy(stick => stick))
            {
                Series s = Analyze(stick);
                string fit = s.hasFit ? Row(s.c, s.slope, s.phi) + "," + (double.IsNaN(s.r2) ? "" : F(s.r2)) : ",,,";
                fits.WriteLine(Row(stick, s.runs.Length, s.levels) + "," + s.status + "," + fit);
                if (s.Physical)
                    foreach (Run run in s.runs)
                    {
                        double sigma = run.Peak.Sigma;
                        s.Circle(sigma, out double center, out double radius);
                        circles.WriteLine(Row(stick, run.id, sigma, run.Peak.Tau, s.Line(sigma), center,
                            radius, center - radius, center + radius));
                    }
                WriteSvg(folder, stick);
            }
        }
        return folder;
    }

    // Use a common scale on both axes so the inferred circles remain circular.
    public void DrawPlot(Rect rect, float stickForce)
    {
        if (Event.current.type != EventType.Repaint || rect.width < 100 || rect.height < 100) return;
        GUI.BeginGroup(rect);
        try { Chart(rect.width, rect.height, stickForce, null); }
        finally { GUI.EndGroup(); }
    }

    void WriteSvg(string folder, float stick)
    {
        var svg = new StringBuilder();
        svg.AppendLine("<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 880 510' font-family='Arial,sans-serif' font-size='13'>");
        svg.AppendLine("<rect width='880' height='510' fill='#18212a'/>");
        Chart(880, 475, stick, svg);
        Caption(12, 480, Summary(stick), svg);
        svg.AppendLine("</svg>");
        File.WriteAllText(Path.Combine(folder, "mohr-stick-" + F(stick) + ".svg"), svg.ToString());
    }

    static readonly Color axisColor = new Color(0.62f, 0.68f, 0.74f);
    static readonly Color measuredColor = new Color(1, 0.78f, 0.28f);
    static readonly Color circleColor = new Color(0.39f, 0.78f, 0.93f);
    static readonly Color fitColor = new Color(0.55f, 0.88f, 0.67f);

    void Chart(float width, float height, float stick, StringBuilder svg)
    {
        Series s = Analyze(stick);
        Caption(7, 1, $"Mohr diagram   |   Stick Force {stick:G4}", svg);
        Caption(7, 20, "Dots show peaks. Circles follow the fitted envelope.", svg);
        if (s.runs.Length == 0)
        {
            Caption(7, 52, "Complete a shear run to plot a point.", svg);
            return;
        }
        double xmin = 0, xmax = 0.1, ymax = 0.1;
        foreach (Run run in s.runs)
        {
            xmax = Math.Max(xmax, run.Peak.Sigma);
            ymax = Math.Max(ymax, run.Peak.Tau);
            if (s.Physical)
            {
                s.Circle(run.Peak.Sigma, out double center, out double radius);
                xmin = Math.Min(xmin, center - radius);
                xmax = Math.Max(xmax, center + radius);
                ymax = Math.Max(ymax, radius);
            }
        }
        double ymin = s.Physical ? -ymax : 0;
        double pad = 0.06 * (xmax - xmin);
        xmin -= pad;
        xmax += pad;
        ymax *= 1.08;
        ymin *= 1.08;
        float left = 47, top = 59;
        float w = width - left - 14, h = height - top - 35;
        double scale = Math.Min(w / (xmax - xmin), h / (ymax - ymin));
        if (scale <= 0) return;
        float ox = left + (float)((w - scale * (xmax - xmin)) / 2 - xmin * scale);
        float oy = top + (float)((h - scale * (ymax - ymin)) / 2 + ymax * scale);
        float X(double x) => ox + (float)(x * scale);
        float Y(double y) => oy - (float)(y * scale);
        Stroke(left, oy, left + w, oy, axisColor, svg);
        Stroke(ox, top, ox, top + h, axisColor, svg);
        Caption(7, 37, "Shear (kPa)", svg);
        Caption(width / 2 - 52, height - 17, "Normal stress (kPa)", svg);
        // Keep labels sparse in a docked Game view.
        double rawStep = 65 / scale;
        double power = Math.Pow(10, Math.Floor(Math.Log10(rawStep)));
        double multiplier = rawStep / power;
        double step = (multiplier <= 1 ? 1 : multiplier <= 2 ? 2 : multiplier <= 5 ? 5 : 10) * power;
        for (double x = Math.Ceiling((left - ox) / scale / step) * step; X(x) < left + w - 10; x += step)
        {
            Stroke(X(x), oy - 3, X(x), oy + 3, axisColor, svg);
            Caption(X(x) - 4, oy + 2, x.ToString("G3", Invariant), svg);
        }
        for (double y = Math.Ceiling((oy - top - h) / scale / step) * step; Y(y) > top; y += step)
        {
            if (Math.Abs(y) < step * 1e-6) continue;
            Stroke(ox - 3, Y(y), ox + 3, Y(y), axisColor, svg);
            Caption(ox - 42, Y(y) - 9, y.ToString("G3", Invariant), svg);
        }
        if (s.Physical)
        {
            foreach (Run run in s.runs)
            {
                s.Circle(run.Peak.Sigma, out double center, out double radius);
                Circle(X(center), oy, (float)(radius * scale), svg);
            }
        }
        if (s.hasFit)
        {
            // Plot only over the tested normal-stress range.
            double from = s.runs.Min(r => r.Peak.Sigma), to = s.runs.Max(r => r.Peak.Sigma);
            Stroke(X(from), Y(s.Line(from)), X(to), Y(s.Line(to)), fitColor, svg);
        }
        foreach (Run run in s.runs)
        {
            float x = X(run.Peak.Sigma), y = Y(run.Peak.Tau);
            if (svg != null)
                svg.AppendLine(FormattableString.Invariant($"<circle cx='{x:F2}' cy='{y:F2}' r='3.2' fill='#ffca47'/>"));
            else
            {
                Color old = GUI.color;
                GUI.color = measuredColor;
                GUI.DrawTexture(new Rect(x - 3, y - 3, 6, 6), Texture2D.whiteTexture);
                GUI.color = old;
            }
        }
    }

    static void Circle(float cx, float cy, float r, StringBuilder svg)
    {
        if (svg != null)
        {
            svg.AppendLine(FormattableString.Invariant($"<circle cx='{cx:F2}' cy='{cy:F2}' r='{r:F2}' fill='none' stroke='#64c7ed'/>"));
            return;
        }
        const int segments = 64;
        float x = cx + r, y = cy;
        for (int i = 1; i <= segments; ++i)
        {
            float angle = 2 * Mathf.PI * i / segments;
            float nx = cx + r * Mathf.Cos(angle), ny = cy + r * Mathf.Sin(angle);
            Stroke(x, y, nx, ny, circleColor, null);
            x = nx; y = ny;
        }
    }

    static void Stroke(float x, float y, float ex, float ey, Color color, StringBuilder svg)
    {
        if (svg != null)
        {
            svg.AppendLine(FormattableString.Invariant($"<line x1='{x:F2}' y1='{y:F2}' x2='{ex:F2}' y2='{ey:F2}' stroke='#{ColorUtility.ToHtmlStringRGB(color)}'/>"));
            return;
        }
        var matrix = GUI.matrix;
        Color previous = GUI.color;
        var delta = new Vector2(ex - x, ey - y);
        GUI.color = color;
        GUIUtility.RotateAroundPivot(Mathf.Atan2(delta.y, delta.x) * Mathf.Rad2Deg, new Vector2(x, y));
        GUI.DrawTexture(new Rect(x, y, delta.magnitude, 1.3f), Texture2D.whiteTexture);
        GUI.matrix = matrix;
        GUI.color = previous;
    }

    static void Caption(float x, float y, string content, StringBuilder svg)
    {
        if (svg == null) GUI.Label(new Rect(x, y, 850, 20), content);
        else svg.AppendLine(FormattableString.Invariant($"<text x='{x:F2}' y='{y + 14:F2}' fill='#ecf1f5'>{System.Security.SecurityElement.Escape(content)}</text>"));
    }
}
