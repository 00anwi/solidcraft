//! Per-face cached evaluator for [`EvalSurface::derivs`] in hot mesher loops.
//!
//! Produces the exact bit-for-bit output of [`EvalSurface::derivs`] while avoiding repeated
//! parameter validation, binary knot-span searches, full-`W` zero-fills, and redundant 1D basis
//! evaluations when consecutive queries share a `u` or `v` coordinate or stay in the same knot
//! span.

use crate::vec::VecExt as _;

use solidcore::Vec3;
use solidcore::eval::plan::{EvalSurface, MAX_SPLINE_DEGREE, W, basis_ders, span_of};

/// Cached surface evaluator for repeated [`EvalSurface::derivs`] calls on one face.
pub(crate) struct FastSurface<'a>(FastSurfaceInner<'a>);

enum FastSurfaceInner<'a> {
    /// Plane, revolved, or malformed NURBS: delegates directly to [`EvalSurface::derivs`].
    Direct(&'a EvalSurface),
    /// Validated NURBS surface with per-axis span and 2-entry exact-bit basis caches.
    Nurbs(Box<NurbsFast<'a>>),
}

impl<'a> FastSurface<'a> {
    /// Wrap `surface` in a per-face cached evaluator.
    pub(crate) fn new(surface: &'a EvalSurface) -> Self {
        if let EvalSurface::Nurbs {
            degree,
            knots,
            count,
            ctrl,
            closed,
        } = surface
            && let Some(fast) = NurbsFast::new(surface, *degree, knots, *count, ctrl, *closed)
        {
            return Self(FastSurfaceInner::Nurbs(Box::new(fast)));
        }
        Self(FastSurfaceInner::Direct(surface))
    }

    /// Exact point and first partials at `(u, v)`, bit-for-bit identical to
    /// [`EvalSurface::derivs`].
    #[inline]
    pub(crate) fn derivs(&mut self, u: f64, v: f64) -> Option<(Vec3, Vec3, Vec3)> {
        match &mut self.0 {
            FastSurfaceInner::Direct(s) => s.derivs(u, v),
            FastSurfaceInner::Nurbs(n) => n.derivs(u, v),
        }
    }
}

/// One cached 1D basis evaluation at an exact `f64::to_bits()` parameter.
struct AxisEntry {
    /// Exact parameter bits (`u64::MAX` = empty slot; NaN is rejected before lookup).
    bits: u64,
    span: usize,
    vals: [f64; W],
    ders: [f64; W],
    sum_vals: f64,
    sum_ders: f64,
}

impl AxisEntry {
    const EMPTY: Self = Self {
        bits: u64::MAX,
        span: 0,
        vals: [0.0; W],
        ders: [0.0; W],
        sum_vals: 0.0,
        sum_ders: 0.0,
    };
}

/// 2-entry exact-bit basis cache plus last knot span for one parameter direction.
struct AxisCache {
    entries: [AxisEntry; 2],
    next_is_one: bool,
    last_span: usize,
}

impl AxisCache {
    fn new(p: usize) -> Self {
        Self {
            entries: [AxisEntry::EMPTY, AxisEntry::EMPTY],
            next_is_one: false,
            last_span: p,
        }
    }

    #[inline]
    fn eval(&mut self, knots: &[f64], p: usize, n: usize, t: f64, monotonic: bool) -> Option<&AxisEntry> {
        let bits = t.to_bits();
        if self.entries[0].bits == bits {
            return Some(&self.entries[0]);
        }
        if self.entries[1].bits == bits {
            return Some(&self.entries[1]);
        }
        let span = find_span(knots, p, n, t, monotonic, &mut self.last_span);
        let entry = if self.next_is_one {
            self.next_is_one = false;
            &mut self.entries[1]
        } else {
            self.next_is_one = true;
            &mut self.entries[0]
        };
        compute_basis_ders(knots, span, p, t, &mut entry.vals, &mut entry.ders)?;
        entry.bits = bits;
        entry.span = span;
        entry.sum_vals = entry.vals.get(..=p)?.iter().map(|x| x.abs()).sum();
        entry.sum_ders = entry.ders.get(..=p)?.iter().map(|x| x.abs()).sum();
        Some(entry)
    }
}

struct NurbsFast<'a> {
    surface: &'a EvalSurface,
    degree: [usize; 2],
    knots: &'a [Vec<f64>; 2],
    count: [usize; 2],
    ctrl: &'a [[f64; 4]],
    closed: [bool; 2],
    range: [(f64, f64); 2],
    monotonic: [bool; 2],
    axis: [AxisCache; 2],
    patch_spans: [usize; 2],
    patch_max_xyz: f64,
    patch_max_weight: f64,
}

impl<'a> NurbsFast<'a> {
    fn new(
        surface: &'a EvalSurface,
        degree: [usize; 2],
        knots: &'a [Vec<f64>; 2],
        count: [usize; 2],
        ctrl: &'a [[f64; 4]],
        closed: [bool; 2],
    ) -> Option<Self> {
        let [pu, pv] = degree;
        let [nu, nv] = count;
        let ok = |p: usize, n: usize, k: &[f64]| {
            (1..=MAX_SPLINE_DEGREE).contains(&p) && n > p && k.len() == n + p + 1
        };
        if !ok(pu, nu, &knots[0]) || !ok(pv, nv, &knots[1]) || nu.checked_mul(nv) != Some(ctrl.len()) {
            return None;
        }
        let u_lo = *knots[0].get(pu)?;
        let u_hi = *knots[0].get(nu)?;
        let v_lo = *knots[1].get(pv)?;
        let v_hi = *knots[1].get(nv)?;
        let is_mono = |k: &[f64], p: usize, n: usize| {
            k.get(p..=n)
                .is_some_and(|s| s.windows(2).all(|w| matches!(w, [a, b] if a <= b)))
        };
        let monotonic = [is_mono(&knots[0], pu, nu), is_mono(&knots[1], pv, nv)];
        Some(Self {
            surface,
            degree,
            knots,
            count,
            ctrl,
            closed,
            range: [(u_lo, u_hi), (v_lo, v_hi)],
            monotonic,
            axis: [AxisCache::new(pu), AxisCache::new(pv)],
            patch_spans: [usize::MAX, usize::MAX],
            patch_max_xyz: 0.0,
            patch_max_weight: 0.0,
        })
    }

    #[inline]
    fn derivs(&mut self, orig_u: f64, orig_v: f64) -> Option<(Vec3, Vec3, Vec3)> {
        if !(orig_u.is_finite() && orig_v.is_finite()) {
            return None;
        }
        let [u, v] = if (self.closed[0] && !(self.range[0].0..=self.range[0].1).contains(&orig_u))
            || (self.closed[1] && !(self.range[1].0..=self.range[1].1).contains(&orig_v))
        {
            self.surface.wrap([orig_u, orig_v])
        } else {
            [orig_u, orig_v]
        };
        let [pu, pv] = self.degree;
        let [nu, nv] = self.count;
        let [ax_u, ax_v] = &mut self.axis;
        let Some(bu) = ax_u.eval(&self.knots[0], pu, nu, u, self.monotonic[0]) else {
            return self.surface.derivs(orig_u, orig_v);
        };
        let Some(bv) = ax_v.eval(&self.knots[1], pv, nv, v, self.monotonic[1]) else {
            return self.surface.derivs(orig_u, orig_v);
        };
        let (su, sv) = (bu.span, bv.span);
        let (Some(u0), Some(v0)) = (su.checked_sub(pu), sv.checked_sub(pv)) else {
            return self.surface.derivs(orig_u, orig_v);
        };
        let (mut s, mut s_u, mut s_v) = ([0.0; 4], [0.0; 4], [0.0; 4]);
        let summed = match pu {
            3 => sum_rows::<4>(self.ctrl, nu, u0, v0, pv, &bu.vals, &bu.ders, &bv.vals, &bv.ders, &mut s, &mut s_u, &mut s_v),
            2 => sum_rows::<3>(self.ctrl, nu, u0, v0, pv, &bu.vals, &bu.ders, &bv.vals, &bv.ders, &mut s, &mut s_u, &mut s_v),
            1 => sum_rows::<2>(self.ctrl, nu, u0, v0, pv, &bu.vals, &bu.ders, &bv.vals, &bv.ders, &mut s, &mut s_u, &mut s_v),
            _ => sum_rows_general(self.ctrl, nu, u0, v0, pu, pv, &bu.vals, &bu.ders, &bv.vals, &bv.ders, &mut s, &mut s_u, &mut s_v),
        };
        if !summed {
            return self.surface.derivs(orig_u, orig_v);
        }
        let bu_sum_vals = bu.sum_vals;
        let bu_sum_ders = bu.sum_ders;
        let bv_sum_vals = bv.sum_vals;
        let bv_sum_ders = bv.sum_ders;
        if self.patch_spans != [su, sv] {
            let mut max_xyz = 0.0_f64;
            let mut max_weight = 0.0_f64;
            for b in 0..=pv {
                let start = (v0 + b) * nu + u0;
                let Some(row) = self.ctrl.get(start..start + pu + 1) else {
                    return self.surface.derivs(orig_u, orig_v);
                };
                for c in row {
                    max_xyz = max_xyz.max(c[0].abs()).max(c[1].abs()).max(c[2].abs());
                    max_weight = max_weight.max(c[3].abs());
                }
            }
            self.patch_spans = [su, sv];
            self.patch_max_xyz = max_xyz;
            self.patch_max_weight = max_weight;
        }
        let w = s[3];
        if w.abs() > 1e-300 {
            let point = Vec3::new(s[0] / w, s[1] / w, s[2] / w);
            let du = (Vec3::new(s_u[0], s_u[1], s_u[2]) - point * s_u[3]) * (1.0 / w);
            let dv = (Vec3::new(s_v[0], s_v[1], s_v[2]) - point * s_v[3]) * (1.0 / w);
            if point.is_finite() && du.is_finite() && dv.is_finite() {
                let norm = |q: Vec3| q.x.abs().max(q.y.abs()).max(q.z.abs());
                let scale = (self.patch_max_xyz + norm(point) * self.patch_max_weight) / w.abs()
                    * f64::EPSILON.sqrt();
                if norm(du) > scale * bu_sum_ders * bv_sum_vals
                    && norm(dv) > scale * bv_sum_ders * bu_sum_vals
                {
                    return Some((point, du, dv));
                }
            }
        }
        // Cancellation or tiny weight: exact kernel fallback.
        self.surface.derivs(orig_u, orig_v)
    }
}

#[inline]
fn find_span(knots: &[f64], p: usize, n: usize, t: f64, monotonic: bool, last: &mut usize) -> usize {
    if monotonic {
        let cur = *last;
        if let (Some(&lo), Some(&hi)) = (knots.get(cur), knots.get(cur + 1)) {
            if lo <= t && t < hi {
                return cur;
            }
            if t >= hi {
                if cur + 1 < n
                    && let Some(&next_hi) = knots.get(cur + 2)
                    && hi <= t
                    && t < next_hi
                {
                    *last = cur + 1;
                    return cur + 1;
                }
            } else if cur > p
                && let Some(&prev_lo) = knots.get(cur - 1)
                && prev_lo <= t
                && t < lo
            {
                *last = cur - 1;
                return cur - 1;
            }
        }
    }
    let s = span_of(knots, p, n, t);
    *last = s;
    s
}

#[inline]
fn sum_rows<const PU1: usize>(
    ctrl: &[[f64; 4]],
    nu: usize,
    u0: usize,
    v0: usize,
    pv: usize,
    bu_vals: &[f64; W],
    bu_ders: &[f64; W],
    bv_vals: &[f64; W],
    bv_ders: &[f64; W],
    s: &mut [f64; 4],
    s_u: &mut [f64; 4],
    s_v: &mut [f64; 4],
) -> bool {
    let Some(bu0) = bu_vals.get(..PU1).and_then(|sl| <&[f64; PU1]>::try_from(sl).ok()) else {
        return false;
    };
    let Some(bu1) = bu_ders.get(..PU1).and_then(|sl| <&[f64; PU1]>::try_from(sl).ok()) else {
        return false;
    };
    for (b, (&nv0, &nv1)) in bv_vals.iter().zip(bv_ders).take(pv + 1).enumerate() {
        let start = (v0 + b) * nu + u0;
        let Some(row) = ctrl
            .get(start..start + PU1)
            .and_then(|sl| <&[[f64; 4]; PU1]>::try_from(sl).ok())
        else {
            return false;
        };
        for ((c, &nu0), &nu1) in row.iter().zip(bu0.iter()).zip(bu1.iter()) {
            let w00 = nu0 * nv0;
            let w10 = nu1 * nv0;
            let w01 = nu0 * nv1;
            s[0] += w00 * c[0];
            s[1] += w00 * c[1];
            s[2] += w00 * c[2];
            s[3] += w00 * c[3];
            s_u[0] += w10 * c[0];
            s_u[1] += w10 * c[1];
            s_u[2] += w10 * c[2];
            s_u[3] += w10 * c[3];
            s_v[0] += w01 * c[0];
            s_v[1] += w01 * c[1];
            s_v[2] += w01 * c[2];
            s_v[3] += w01 * c[3];
        }
    }
    true
}

fn sum_rows_general(
    ctrl: &[[f64; 4]],
    nu: usize,
    u0: usize,
    v0: usize,
    pu: usize,
    pv: usize,
    bu_vals: &[f64; W],
    bu_ders: &[f64; W],
    bv_vals: &[f64; W],
    bv_ders: &[f64; W],
    s: &mut [f64; 4],
    s_u: &mut [f64; 4],
    s_v: &mut [f64; 4],
) -> bool {
    for (b, (&nv0, &nv1)) in bv_vals.iter().zip(bv_ders).take(pv + 1).enumerate() {
        let start = (v0 + b) * nu + u0;
        let Some(row) = ctrl.get(start..start + pu + 1) else {
            return false;
        };
        for ((&nu0, &nu1), c) in bu_vals.iter().zip(bu_ders).take(pu + 1).zip(row) {
            let w00 = nu0 * nv0;
            let w10 = nu1 * nv0;
            let w01 = nu0 * nv1;
            s[0] += w00 * c[0];
            s[1] += w00 * c[1];
            s[2] += w00 * c[2];
            s[3] += w00 * c[3];
            s_u[0] += w10 * c[0];
            s_u[1] += w10 * c[1];
            s_u[2] += w10 * c[2];
            s_u[3] += w10 * c[3];
            s_v[0] += w01 * c[0];
            s_v[1] += w01 * c[1];
            s_v[2] += w01 * c[2];
            s_v[3] += w01 * c[3];
        }
    }
    true
}

/// Bit-identical to `solidcore::eval::plan::basis_ders_into`, unrolled for degrees 1, 2, 3.
#[inline]
fn compute_basis_ders(
    knots: &[f64],
    span: usize,
    p: usize,
    t: f64,
    vals: &mut [f64; W],
    ders: &mut [f64; W],
) -> Option<()> {
    match p {
        3 => {
            let k: &[f64; 6] = knots.get(span.checked_sub(2)?..span + 4)?.try_into().ok()?;
            let (r0, r1, r2) = (k[3] - t, k[4] - t, k[5] - t);
            let (l0, l1, l2) = (t - k[0], t - k[1], t - k[2]);
            // Degree 1 (j = 1).
            let den = r0 + l2;
            let temp = if den != 0.0 { 1.0 / den } else { 0.0 };
            let s0 = 0.0 + r0 * temp;
            let s1 = l2 * temp;
            // Degree 2 (j = 2).
            let den = r0 + l1;
            let temp = if den != 0.0 { s0 / den } else { 0.0 };
            let s0 = 0.0 + r0 * temp;
            let saved = l1 * temp;
            let den = r1 + l2;
            let temp = if den != 0.0 { s1 / den } else { 0.0 };
            let s1 = saved + r1 * temp;
            let s2 = l2 * temp;
            // Degree 3 values.
            let den = r0 + l0;
            let temp = if den != 0.0 { s0 / den } else { 0.0 };
            vals[0] = 0.0 + r0 * temp;
            let saved = l0 * temp;
            let den = r1 + l1;
            let temp = if den != 0.0 { s1 / den } else { 0.0 };
            vals[1] = saved + r1 * temp;
            let saved = l1 * temp;
            let den = r2 + l2;
            let temp = if den != 0.0 { s2 / den } else { 0.0 };
            vals[2] = saved + r2 * temp;
            vals[3] = l2 * temp;
            // First derivatives (r = 3, 2, 1, 0).
            let den0 = k[3] - k[0];
            let den1 = k[4] - k[1];
            let den2 = k[5] - k[2];
            let mut d = 0.0;
            if den2 != 0.0 {
                d += s2 / den2;
            }
            ders[3] = d * 3.0;
            let mut d = 0.0;
            if den1 != 0.0 {
                d += s1 / den1;
            }
            if den2 != 0.0 {
                d -= s2 / den2;
            }
            ders[2] = d * 3.0;
            let mut d = 0.0;
            if den0 != 0.0 {
                d += s0 / den0;
            }
            if den1 != 0.0 {
                d -= s1 / den1;
            }
            ders[1] = d * 3.0;
            let mut d = 0.0;
            if den0 != 0.0 {
                d -= s0 / den0;
            }
            ders[0] = d * 3.0;
            Some(())
        }
        2 => {
            let k: &[f64; 4] = knots.get(span.checked_sub(1)?..span + 3)?.try_into().ok()?;
            let (r0, r1) = (k[2] - t, k[3] - t);
            let (l0, l1) = (t - k[0], t - k[1]);
            // Degree 1 (j = 1).
            let den = r0 + l1;
            let temp = if den != 0.0 { 1.0 / den } else { 0.0 };
            let s0 = 0.0 + r0 * temp;
            let s1 = l1 * temp;
            // Degree 2 values.
            let den = r0 + l0;
            let temp = if den != 0.0 { s0 / den } else { 0.0 };
            vals[0] = 0.0 + r0 * temp;
            let saved = l0 * temp;
            let den = r1 + l1;
            let temp = if den != 0.0 { s1 / den } else { 0.0 };
            vals[1] = saved + r1 * temp;
            vals[2] = l1 * temp;
            // First derivatives (r = 2, 1, 0).
            let den0 = k[2] - k[0];
            let den1 = k[3] - k[1];
            let mut d = 0.0;
            if den1 != 0.0 {
                d += s1 / den1;
            }
            ders[2] = d * 2.0;
            let mut d = 0.0;
            if den0 != 0.0 {
                d += s0 / den0;
            }
            if den1 != 0.0 {
                d -= s1 / den1;
            }
            ders[1] = d * 2.0;
            let mut d = 0.0;
            if den0 != 0.0 {
                d -= s0 / den0;
            }
            ders[0] = d * 2.0;
            Some(())
        }
        1 => {
            let k: &[f64; 2] = knots.get(span..span + 2)?.try_into().ok()?;
            let r0 = k[1] - t;
            let l0 = t - k[0];
            let den = r0 + l0;
            let temp = if den != 0.0 { 1.0 / den } else { 0.0 };
            vals[0] = 0.0 + r0 * temp;
            vals[1] = l0 * temp;
            let den0 = k[1] - k[0];
            let mut d = 0.0;
            if den0 != 0.0 {
                d += 1.0 / den0;
            }
            ders[1] = d * 1.0;
            let mut d = 0.0;
            if den0 != 0.0 {
                d -= 1.0 / den0;
            }
            ders[0] = d * 1.0;
            Some(())
        }
        _ => {
            let [v, d] = basis_ders(knots, span, p, t)?;
            *vals = v;
            *ders = d;
            Some(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use solidcore::math::det;

    fn bits_eq(a: Option<(Vec3, Vec3, Vec3)>, b: Option<(Vec3, Vec3, Vec3)>) -> bool {
        let v_eq = |x: Vec3, y: Vec3| {
            x.x.to_bits() == y.x.to_bits()
                && x.y.to_bits() == y.y.to_bits()
                && x.z.to_bits() == y.z.to_bits()
        };
        match (a, b) {
            (None, None) => true,
            (Some((p0, u0, v0)), Some((p1, u1, v1))) => v_eq(p0, p1) && v_eq(u0, u1) && v_eq(v0, v1),
            _ => false,
        }
    }

    #[test]
    fn fast_surface_matches_eval_surface_derivs_bit_for_bit() {
        let clamped = |p: usize, n: usize| {
            let mut k = vec![0.0; p + 1];
            let inner = n - p - 1;
            k.extend((1..=inner).map(|i| i as f64 / (inner + 1) as f64));
            k.extend(vec![1.0; p + 1]);
            k
        };
        // Degrees (1,1), (2,1), (2,2), (3,2), (3,3), (4,3), including rational weights and poles.
        for (pu, pv, nu, nv) in [(1, 1, 4, 3), (2, 1, 7, 4), (2, 2, 7, 6), (3, 2, 10, 6), (3, 3, 12, 8), (4, 3, 10, 7)] {
            let ku = clamped(pu, nu);
            let kv = clamped(pv, nv);
            let mut ctrl = Vec::with_capacity(nu * nv);
            for j in 0..nv {
                for i in 0..nu {
                    let w = 0.7 + 0.3 * det::cos((i + j) as f64);
                    let x = if j == 0 { 0.0 } else { i as f64 * 1.3 + 0.2 * det::sin(j as f64) };
                    let y = if j == 0 { 0.0 } else { j as f64 * 0.9 - 0.1 * i as f64 };
                    let z = if j == 0 { 1.0 } else { det::sin(i as f64 * 0.5) * det::cos(j as f64 * 0.4) };
                    ctrl.push([x * w, y * w, z * w, w]);
                }
            }
            let s = EvalSurface::nurbs([pu, pv], [ku, kv], [nu, nv], ctrl);
            let mut fast = FastSurface::new(&s);
            let samples = [-0.1, 0.0, 1e-12, 0.13, 0.25, 0.37, 0.5, 0.61, 0.89, 1.0, 1.15, f64::NAN];
            for &v in &samples {
                for &u in &samples {
                    assert!(bits_eq(fast.derivs(u, v), s.derivs(u, v)), "({pu},{pv}) at ({u}, {v})");
                }
            }
            // Repeated same-v and alternating-v queries exercise the 2-entry basis cache.
            for &u in &[0.11, 0.22, 0.33, 0.22, 0.11, 0.77] {
                for &v in &[0.3, 0.6, 0.3, 0.6, 0.3] {
                    assert!(bits_eq(fast.derivs(u, v), s.derivs(u, v)), "cache ({pu},{pv}) at ({u}, {v})");
                }
            }
        }
        // Real fixtures (coil, sphere, torus, cylinder) with closed/periodic/rational NURBS.
        for name in ["smlib_coil_lower_half", "sphere_r4", "torus_6_1_5", "cylinder_r10_h5"] {
            for face in &crate::fixtures::fixture(name).faces {
                let Ok((s, _)) = super::super::surface::eval_surface(face.parameters(), face.domain) else {
                    continue;
                };
                let mut fast = FastSurface::new(&s);
                let dom = super::super::uv::domain(&s);
                let [(u0, u1), (v0, v1)] = dom.range.map(|r| r.unwrap_or((0.0, 1.0)));
                for j in 0..=8 {
                    let v = v0 + (v1 - v0) * j as f64 / 8.0;
                    for i in -1..=9 {
                        let u = u0 + (u1 - u0) * i as f64 / 8.0;
                        assert!(bits_eq(fast.derivs(u, v), s.derivs(u, v)), "{name} at ({u}, {v})");
                    }
                }
            }
        }
    }
}
