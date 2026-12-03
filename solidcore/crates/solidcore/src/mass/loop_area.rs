//! A certified enclosure `[lo, hi]` of the signed area of a closed loop of planar NURBS
//! curves, and the area's sign decided from it (not upstream).
//!
//! The loop is the curves in turn, each taken forwards or backwards, and the straight
//! segments from each curve's end to the next one's start (the last back to the first):
//! a closed curve, whatever gaps its curves leave. Its signed area (positive counter-
//! clockwise, each point counted by its winding number) is, by Green's theorem,
//! `oint (x - x0) dy` for any `x0`; `x0` is taken at the loop's first point, so no term
//! carries the loop's distance from the origin.
//!
//! - **Polynomial pieces.** On a non-rational (or uniform positive weight) knot span of
//!   degree `p <= 8`, the curve is a polynomial of degree `p`, so `(x(t) - x0) y'(t)` is a
//!   polynomial of degree at most `2p - 1`. Its Bézier control points on the span are
//!   enclosed in difference form (shifted by the span's first control point so far-from-origin
//!   coordinates cancel before interpolation) via Boehm knot insertion, and the exact
//!   parameterization-invariant integral `int_0^1 (x(s) - x0) y'(s) ds` is enclosed in
//!   closed form from the Bernstein integral weights `C(p, i) C(p - 1, k) / (2 C(2p - 1, i + k))`
//!   in rounded interval arithmetic ([`Ivl`]), with no remainder and no subdivision.
//! - **Rational and high-degree pieces.** On a rational span (or `p > 8`), the integrand
//!   `f(t) = (x(t) - x0) y'(t)` is enclosed by a Taylor model on a cell `[a, b]` of the span
//!   [1, 2]: its Taylor polynomial of degree `ord - 1` at the cell's middle `m`, every
//!   coefficient enclosed at `m` (with the rational quotient centred about `m`'s point and
//!   shared between `m` and `[a, b]`) and integrated exactly, plus the Lagrange remainder
//!   from `f^(ord)` enclosed over the whole cell (signed without symmetrization when `ord`
//!   is even, since `(t - m)^ord >= 0`). Starting cells are evaluated at low order
//!   ([`FIRST_ORDER`]) and promoted to [`ORDER`] on demand before bisection.
//! - **Closing segments.** From `P` to `Q`, `((P_x - x0) + (Q_x - x0)) (Q_y - P_y) / 2`
//!   exactly, with `P` and `Q` the curves' end points enclosed.
//!
//! The enclosure refines the cell of widest enclosure, one promotion or bisection at a time,
//! until the sign is decided (the enclosure excludes 0), or [`CELL_BUDGET`] refinement cells
//! are spent, or no cell is left to cut; then the sign is [`LoopAreaSign::Undecided`]. A
//! loop whose area is 0 (a curve and its way back, two equal lobes of opposite sense) never
//! decides: every enclosure holds its area.
//!
//! References: [1] G. F. Corliss, L. B. Rall, Adaptive, self-validating numerical
//! quadrature, *SIAM J. Sci. Stat. Comput.* 8(5) (1987); [2] K. Makino, M. Berz, Taylor
//! models and other validated functional inclusion methods, *Int. J. Pure Appl. Math.* 4
//! (2003).
//!
//! - **Lifted loops.** [`lifted_loop_area_sign`] takes each curve translated by a
//!   constant `(sx, sy)`, each given as an interval that holds it (a loop on a periodic
//!   surface, its trims moved by whole periods to close across the seam), without
//!   rewriting the curve: the translation enters only the integrand's `x - x0`, as
//!   `x - (x0 - sx)` with `x0 - sx` enclosed, and the curve's ends, enclosed as `p + s`;
//!   `y'` does not change. So the enclosure holds the area of the exact translated loop. A
//!   curve with no translation (the point interval 0) is computed as by [`loop_area_sign`].
//!
//! Deviations: none (not upstream). Bounded work: at most [`CELL_BUDGET`] refinement cells
//! and [`MAX_DEPTH`] bisections of one cell, no recursion (a work list ordered by width,
//! then by insertion), the kernel's cancel token polled every 64 evaluations.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::blend::fillet_section::certificate::{curve_derivs_over, NurbsCurve};
use crate::blend::fillet_section::interval::Ivl;
use crate::blend::fillet_section::station::{ders_basis_into, knot, MAX_STACK_DEG};
use crate::geom::nurbs_enclosure::pw_at;
use crate::kernel::Kernel;
use crate::{Result, SolidError};

const OP: &str = "mass::loop_area";

/// The degree of a rational cell's full remainder: its Taylor polynomial has degree
/// `ORDER - 1`.
pub const ORDER: usize = 8;

/// The remainder degree a rational starting cell is first evaluated at: low and even (so
/// `(t - m)^2 >= 0` keeps the remainder signed), promoted to [`ORDER`] on demand before
/// bisection.
const FIRST_ORDER: usize = 2;

/// Highest polynomial degree enclosed in closed form via Bézier extraction on stack buffers.
const MAX_BEZIER_DEG: usize = MAX_STACK_DEG;

/// The cells past which an enclosure is no longer refined. A bound on the work of one
/// decision, not fitted to a case: a loop whose area is not near 0 decides on its starting
/// cells or within a few bisections of each (the quarter annulus of radius 1e4 and width
/// 1e-3, area 15.7 against a box of 1e8, takes under a hundred).
pub const CELL_BUDGET: usize = 1 << 12;

/// The most bisections from a starting cell to one of its cells: past it a cell is kept
/// as it is.
pub const MAX_DEPTH: u32 = 60;

/// Exact zero interval.
const IZ: Ivl = Ivl::new(0.0, 0.0);

/// Outward-rounded enclosure of `1 / n` for a positive integer `n` (exact for powers of two,
/// widened by `2.3e-16 * q + 1e-300` otherwise, matching [`Ivl::checked`]).
const fn inv_nat(n: u64) -> Ivl {
    let q = 1.0 / (n as f64);
    if n.is_power_of_two() {
        Ivl::new(q, q)
    } else {
        let w = q * 2.3e-16 + 1.0e-300;
        Ivl::new(q - w, q + w)
    }
}

/// Precomputed `1 / k!` for `0 <= k <= ORDER + 1`.
const INV_FACTORIAL: [Ivl; ORDER + 2] = [
    inv_nat(1),
    inv_nat(1),
    inv_nat(2),
    inv_nat(6),
    inv_nat(24),
    inv_nat(120),
    inv_nat(720),
    inv_nat(5_040),
    inv_nat(40_320),
    inv_nat(362_880),
];

/// Precomputed `1 / (k + 1)` for `0 <= k <= ORDER`.
const INV_SUCC: [Ivl; ORDER + 1] = [
    inv_nat(1),
    inv_nat(2),
    inv_nat(3),
    inv_nat(4),
    inv_nat(5),
    inv_nat(6),
    inv_nat(7),
    inv_nat(8),
    inv_nat(9),
];

/// Enclosed `1 / 6` for quadratic Bézier Green's integral.
const INV_6: Ivl = inv_nat(6);

/// Enclosed `1 / 20` for cubic Bézier Green's integral.
const INV_20: Ivl = inv_nat(20);

/// An enclosure of a loop's signed area.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoopArea {
    /// A lower bound of the area.
    pub lo: f64,
    /// An upper bound of the area.
    pub hi: f64,
    /// Cells evaluated, the starting ones included.
    pub cells: usize,
}

/// A loop's signed area's sign, with the enclosure that decides it (or does not).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LoopAreaSign {
    /// The area is above 0 (`lo > 0`): the loop runs counter-clockwise.
    Positive(LoopArea),
    /// The area is below 0 (`hi < 0`): the loop runs clockwise.
    Negative(LoopArea),
    /// The enclosure holds 0 (or is not finite) when the budget is spent or no cell is
    /// left to cut.
    Undecided(LoopArea),
}

/// One cell of a rational (or high-degree) curve piece.
#[derive(Clone, Copy, Debug)]
struct Cell {
    /// The curve.
    curve: usize,
    /// Its knot span.
    span: usize,
    /// The parameter range.
    a: f64,
    b: f64,
    depth: u32,
    /// The remainder order at which `enc` was evaluated ([`FIRST_ORDER`] or [`ORDER`]).
    order: usize,
    /// Whether this cell should be promoted to [`ORDER`] before bisection.
    promote: bool,
    /// The order children start at once this cell is bisected.
    child_order: usize,
    /// The enclosure of `int (x - x0) y' dt` over `[a, b]`, signed by the curve's sense.
    enc: Ivl,
}

/// Whether `a` is the exact point interval `[0, 0]`.
#[inline]
fn is_zero(a: Ivl) -> bool {
    a.lo == 0.0 && a.hi == 0.0
}

/// `a + b`, avoiding `1e-300` widening when either operand is exact zero.
#[inline]
fn add_nz(a: Ivl, b: Ivl) -> Ivl {
    if is_zero(b) {
        a
    } else if is_zero(a) {
        b
    } else {
        a + b
    }
}

/// `a - b`, avoiding `1e-300` widening when either operand is exact zero.
#[inline]
fn sub_nz(a: Ivl, b: Ivl) -> Ivl {
    if is_zero(b) {
        a
    } else if is_zero(a) {
        Ivl::new(-b.hi, -b.lo)
    } else {
        a - b
    }
}

/// Enclosed `a - b` for finite `f64` values, exact zero when `a == b`.
#[inline]
fn sub_f64(a: f64, b: f64) -> Ivl {
    if a == b {
        IZ
    } else {
        Ivl::from(a) - Ivl::from(b)
    }
}

/// `x^2` over `x`, kept non-negative when `x` is finite (avoids negative lower bounds when
/// `x` contains 0).
#[inline]
fn sq(x: Ivl) -> Ivl {
    if !x.is_finite() {
        return x * x;
    }
    let lo = Ivl::from(x.mig());
    let hi = Ivl::from(x.mag());
    Ivl::new((lo * lo).lo.max(0.0), (hi * hi).hi)
}

/// Intersection of two enclosures of the same true value.
#[inline]
fn intersect_ivl(a: Ivl, b: Ivl) -> Ivl {
    if a.lo.is_nan() || a.hi.is_nan() {
        return b;
    }
    if b.lo.is_nan() || b.hi.is_nan() {
        return a;
    }
    let lo = a.lo.max(b.lo);
    let hi = a.hi.min(b.hi);
    if lo <= hi {
        Ivl::new(lo, hi)
    } else {
        a
    }
}

/// `1 / n!`, enclosed.
#[inline]
fn inv_factorial(n: usize) -> Ivl {
    if let Some(&v) = INV_FACTORIAL.get(n) {
        return v;
    }
    let mut f = 1.0_f64;
    for i in 2..=n {
        f *= i as f64; // exact through 22!
    }
    Ivl::from(1.0) / Ivl::from(f)
}

/// `1 / (n + 1)`, enclosed.
#[inline]
fn inv_succ(n: usize) -> Ivl {
    if let Some(&v) = INV_SUCC.get(n) {
        return v;
    }
    Ivl::from(1.0) / Ivl::from((n + 1) as f64)
}

/// `C(n, i)`, exact for the degrees used here (`n <= 2 * MAX_BEZIER_DEG`).
fn binomial(n: usize, i: usize) -> f64 {
    let k = i.min(n - i);
    let mut c = 1.0_f64;
    for j in 1..=k {
        c = c * (n - j + 1) as f64 / j as f64;
    }
    c
}

/// Enclosed ratio `(num_hi - num_lo) / (den_hi - den_lo)` for finite knots satisfying
/// `den_lo <= num_lo <= num_hi <= den_hi` and `den_lo < den_hi`, clamped to `[0, 1]`.
#[inline]
fn knot_ratio(num_hi: f64, num_lo: f64, den_hi: f64, den_lo: f64) -> Ivl {
    if num_hi == num_lo {
        return IZ;
    }
    if num_hi == den_hi && num_lo == den_lo {
        return Ivl::new(1.0, 1.0);
    }
    let r = (Ivl::from(num_hi) - Ivl::from(num_lo)) / (Ivl::from(den_hi) - Ivl::from(den_lo));
    if r.is_finite() {
        Ivl::new(r.lo.max(0.0), r.hi.min(1.0))
    } else {
        Ivl::new(0.0, 1.0)
    }
}

/// Affine combination `(1 - alpha) * a + alpha * b = a + alpha * (b - a)`.
#[inline]
fn lerp_ivl(a: Ivl, b: Ivl, alpha: Ivl) -> Ivl {
    if is_zero(alpha) {
        return a;
    }
    if alpha.lo == 1.0 && alpha.hi == 1.0 {
        return b;
    }
    if is_zero(a) {
        return if is_zero(b) { IZ } else { alpha * b };
    }
    if a.lo == a.hi && b.lo == b.hi && a.lo == b.lo && a.lo.is_finite() && alpha.is_finite() {
        return a;
    }
    add_nz(a, alpha * sub_nz(b, a))
}

/// Classification of one knot span for integral evaluation.
enum SpanKind {
    /// Degree `<= MAX_BEZIER_DEG`, all active control points finite with uniform positive
    /// weight `w0`, and all active knots finite and non-decreasing.
    Poly(f64),
    /// Rational or degree `> MAX_BEZIER_DEG` (or non-monotonic knots): use Taylor models.
    General,
    /// An active control point coordinate, weight, or knot is non-finite: the integral is
    /// unbounded and no refinement can decide.
    NonFinite,
}

/// Classifies `span` of `cn` for closed-form Bézier evaluation vs Taylor-model refinement.
fn classify_span(cn: &NurbsCurve, span: usize) -> SpanKind {
    let p = cn.p;
    if span < p || span >= cn.n {
        return SpanKind::General;
    }
    let base = span - p;
    let w0 = pw_at(&cn.pw, 4 * base + 3);
    if !w0.is_finite() {
        return SpanKind::NonFinite;
    }
    let mut uniform = w0 > 0.0;
    for j in 0..=p {
        let li = 4 * (base + j);
        let x = pw_at(&cn.pw, li);
        let y = pw_at(&cn.pw, li + 1);
        let w = pw_at(&cn.pw, li + 3);
        if !(x.is_finite() && y.is_finite() && w.is_finite()) {
            return SpanKind::NonFinite;
        }
        if w != w0 {
            uniform = false;
        }
    }
    if p >= 1 {
        let k_start = span + 1 - p;
        let k_end = span + p;
        let mut prev = knot(&cn.u, k_start as isize);
        if !prev.is_finite() {
            return SpanKind::NonFinite;
        }
        for idx in (k_start + 1)..=k_end {
            let cur = knot(&cn.u, idx as isize);
            if !cur.is_finite() {
                return SpanKind::NonFinite;
            }
            if cur < prev || (idx == span + 1 && cur <= prev) {
                uniform = false;
            }
            prev = cur;
        }
    }
    if uniform && p <= MAX_BEZIER_DEG {
        SpanKind::Poly(w0)
    } else {
        SpanKind::General
    }
}

/// Finishes a locally-shifted Bézier Green's integral given the reference `rx`, total
/// homogeneous `y` displacement `dy_total`, local homogeneous integral `local`, uniform
/// weight `w0`, and global reference `x0`.
#[inline]
fn finish_bezier_integral(rx: f64, dy_total: Ivl, local: Ivl, w0: f64, x0: Ivl) -> Ivl {
    if w0 == 1.0 {
        let linear = if is_zero(dy_total) {
            IZ
        } else {
            (Ivl::from(rx) - x0) * dy_total
        };
        add_nz(linear, local)
    } else {
        let inv_w = Ivl::from(1.0) / Ivl::from(w0);
        let ref_x = Ivl::from(rx) * inv_w;
        let linear = if is_zero(dy_total) {
            IZ
        } else {
            (ref_x - x0) * (dy_total * inv_w)
        };
        let scaled_local = if is_zero(local) {
            IZ
        } else {
            local * (inv_w * inv_w)
        };
        add_nz(linear, scaled_local)
    }
}

/// Exact closed-form enclosure of `int (x(t) - x0) y'(t) dt` over polynomial span `span`
/// (validated by [`classify_span`] with uniform positive weight `w0`).
fn bezier_span_integral(cn: &NurbsCurve, span: usize, x0: Ivl, w0: f64) -> Ivl {
    if !x0.is_finite() {
        return Ivl::whole();
    }
    let p = cn.p;
    if p == 0 {
        return IZ;
    }
    let base = span - p;
    let rx = pw_at(&cn.pw, 4 * base);
    let ry = pw_at(&cn.pw, 4 * base + 1);

    // Fast path: constant y on the span means y'(t) == 0 identically (partition of unity).
    let mut const_y = true;
    for j in 1..=p {
        if pw_at(&cn.pw, 4 * (base + j) + 1) != ry {
            const_y = false;
            break;
        }
    }
    if const_y {
        return IZ;
    }

    if p == 1 {
        let xb = pw_at(&cn.pw, 4 * span);
        let yb = pw_at(&cn.pw, 4 * span + 1);
        let dx = sub_f64(xb, rx);
        let dy = sub_f64(yb, ry);
        if w0 == 1.0 {
            let mid_x = add_nz(Ivl::from(rx) - x0, dx.mul_f64(0.5));
            return mid_x * dy;
        }
        let inv_w = Ivl::from(1.0) / Ivl::from(w0);
        let half_dx = if is_zero(dx) {
            IZ
        } else {
            (dx * inv_w).mul_f64(0.5)
        };
        let mid_x = add_nz(Ivl::from(rx) * inv_w - x0, half_dx);
        return mid_x * (dy * inv_w);
    }

    if p == 2 {
        let qx1 = sub_f64(pw_at(&cn.pw, 4 * (base + 1)), rx);
        let qy1 = sub_f64(pw_at(&cn.pw, 4 * (base + 1) + 1), ry);
        let qx2 = sub_f64(pw_at(&cn.pw, 4 * span), rx);
        let qy2 = sub_f64(pw_at(&cn.pw, 4 * span + 1), ry);
        let um1 = knot(&cn.u, span as isize - 1);
        let u0 = knot(&cn.u, span as isize);
        let u1 = knot(&cn.u, span as isize + 1);
        let u2 = knot(&cn.u, span as isize + 2);
        let a0 = knot_ratio(u0, um1, u1, um1);
        let b1 = knot_ratio(u1, u0, u2, u0);
        let bx0 = lerp_ivl(IZ, qx1, a0);
        let by0 = lerp_ivl(IZ, qy1, a0);
        let bx1 = qx1;
        let by1 = qy1;
        let bx2 = lerp_ivl(qx1, qx2, b1);
        let by2 = lerp_ivl(qy1, qy2, b1);
        let dy0 = sub_nz(by1, by0);
        let dy1 = sub_nz(by2, by1);
        let dy_total = sub_nz(by2, by0);
        let s0 = add_nz(add_nz(bx0.mul_f64(3.0), bx1.mul_f64(2.0)), bx2);
        let s1 = add_nz(add_nz(bx0, bx1.mul_f64(2.0)), bx2.mul_f64(3.0));
        let local = add_nz(
            if is_zero(dy0) { IZ } else { s0 * dy0 },
            if is_zero(dy1) { IZ } else { s1 * dy1 },
        ) * INV_6;
        return finish_bezier_integral(rx, dy_total, local, w0, x0);
    }

    if p == 3 {
        let qx1 = sub_f64(pw_at(&cn.pw, 4 * (base + 1)), rx);
        let qy1 = sub_f64(pw_at(&cn.pw, 4 * (base + 1) + 1), ry);
        let qx2 = sub_f64(pw_at(&cn.pw, 4 * (base + 2)), rx);
        let qy2 = sub_f64(pw_at(&cn.pw, 4 * (base + 2) + 1), ry);
        let qx3 = sub_f64(pw_at(&cn.pw, 4 * span), rx);
        let qy3 = sub_f64(pw_at(&cn.pw, 4 * span + 1), ry);
        let um2 = knot(&cn.u, span as isize - 2);
        let um1 = knot(&cn.u, span as isize - 1);
        let u0 = knot(&cn.u, span as isize);
        let u1 = knot(&cn.u, span as isize + 1);
        let u2 = knot(&cn.u, span as isize + 2);
        let u3 = knot(&cn.u, span as isize + 3);
        let al = knot_ratio(u0, um2, u1, um2);
        let (a1, a2) = if u0 == um1 && u1 == u2 {
            (IZ, Ivl::new(1.0, 1.0))
        } else if u0 == um1 {
            (IZ, knot_ratio(u1, um1, u2, um1))
        } else if u1 == u2 {
            (knot_ratio(u0, um1, u2, um1), Ivl::new(1.0, 1.0))
        } else {
            let inv_d1 = Ivl::from(1.0) / (Ivl::from(u2) - Ivl::from(um1));
            let clamp01 = |r: Ivl| {
                if r.is_finite() {
                    Ivl::new(r.lo.max(0.0), r.hi.min(1.0))
                } else {
                    Ivl::new(0.0, 1.0)
                }
            };
            (
                clamp01((Ivl::from(u0) - Ivl::from(um1)) * inv_d1),
                clamp01((Ivl::from(u1) - Ivl::from(um1)) * inv_d1),
            )
        };
        let ar = knot_ratio(u1, u0, u3, u0);
        let ab0 = knot_ratio(u0, um1, u1, um1);
        let ab3 = knot_ratio(u1, u0, u2, u0);

        let lx = lerp_ivl(IZ, qx1, al);
        let ly = lerp_ivl(IZ, qy1, al);
        let bx1 = lerp_ivl(qx1, qx2, a1);
        let by1 = lerp_ivl(qy1, qy2, a1);
        let bx2 = lerp_ivl(qx1, qx2, a2);
        let by2 = lerp_ivl(qy1, qy2, a2);
        let rx0 = lerp_ivl(qx2, qx3, ar);
        let ry0 = lerp_ivl(qy2, qy3, ar);
        let bx0 = lerp_ivl(lx, bx1, ab0);
        let by0 = lerp_ivl(ly, by1, ab0);
        let bx3 = lerp_ivl(bx2, rx0, ab3);
        let by3 = lerp_ivl(by2, ry0, ab3);

        let dy0 = sub_nz(by1, by0);
        let dy1 = sub_nz(by2, by1);
        let dy2 = sub_nz(by3, by2);
        let dy_total = sub_nz(by3, by0);
        let s0 = add_nz(
            add_nz(add_nz(bx0.mul_f64(10.0), bx1.mul_f64(6.0)), bx2.mul_f64(3.0)),
            bx3,
        );
        let s1 = add_nz(
            add_nz(bx0, bx3).mul_f64(4.0),
            add_nz(bx1, bx2).mul_f64(6.0),
        );
        let s2 = add_nz(
            add_nz(add_nz(bx0, bx1.mul_f64(3.0)), bx2.mul_f64(6.0)),
            bx3.mul_f64(10.0),
        );
        let local = add_nz(
            add_nz(
                if is_zero(dy0) { IZ } else { s0 * dy0 },
                if is_zero(dy1) { IZ } else { s1 * dy1 },
            ),
            if is_zero(dy2) { IZ } else { s2 * dy2 },
        ) * INV_20;
        return finish_bezier_integral(rx, dy_total, local, w0, x0);
    }

    // General degree `4 <= p <= MAX_BEZIER_DEG`: Boehm knot insertion on stack buffers.
    const MAX_PTS: usize = MAX_BEZIER_DEG + 1;
    const MAX_KNOTS: usize = 2 * MAX_BEZIER_DEG;
    let mut bx = [IZ; MAX_PTS];
    let mut by = [IZ; MAX_PTS];
    for j in 1..=p {
        let li = 4 * (base + j);
        if let Some(slot) = bx.get_mut(j) {
            *slot = sub_f64(pw_at(&cn.pw, li), rx);
        }
        if let Some(slot) = by.get_mut(j) {
            *slot = sub_f64(pw_at(&cn.pw, li + 1), ry);
        }
    }
    let mut kt = [0.0_f64; MAX_KNOTS];
    let k_start = span + 1 - p;
    for m in 0..(2 * p) {
        if let Some(slot) = kt.get_mut(m) {
            *slot = knot(&cn.u, (k_start + m) as isize);
        }
    }
    let a = knot(&cn.u, span as isize);
    let b = knot(&cn.u, span as isize + 1);

    // Insert `a` until its multiplicity at the left of the span is `p`.
    for r in 1..p {
        for i in 0..(p - r) {
            let t_lo = kt.get(i).copied().unwrap_or(f64::NAN);
            let t_hi = kt.get(i + p).copied().unwrap_or(f64::NAN);
            if t_lo < a {
                let alpha = knot_ratio(a, t_lo, t_hi, t_lo);
                let x_lo = bx.get(i).copied().unwrap_or(Ivl::whole());
                let x_hi = bx.get(i + 1).copied().unwrap_or(Ivl::whole());
                let y_lo = by.get(i).copied().unwrap_or(Ivl::whole());
                let y_hi = by.get(i + 1).copied().unwrap_or(Ivl::whole());
                if let Some(slot) = bx.get_mut(i) {
                    *slot = lerp_ivl(x_lo, x_hi, alpha);
                }
                if let Some(slot) = by.get_mut(i) {
                    *slot = lerp_ivl(y_lo, y_hi, alpha);
                }
            }
        }
        for m in 0..(p - 1) {
            let next = kt.get(m + 1).copied().unwrap_or(f64::NAN);
            if let Some(slot) = kt.get_mut(m) {
                *slot = next;
            }
        }
        if let Some(slot) = kt.get_mut(p - 1) {
            *slot = a;
        }
    }

    // Insert `b` until its multiplicity at the right of the span is `p`.
    for r in 1..p {
        for i in ((r + 1)..=p).rev() {
            let t_hi = kt.get(i + p - 1).copied().unwrap_or(f64::NAN);
            if t_hi > b {
                let alpha = knot_ratio(b, a, t_hi, a);
                let x_lo = bx.get(i - 1).copied().unwrap_or(Ivl::whole());
                let x_hi = bx.get(i).copied().unwrap_or(Ivl::whole());
                let y_lo = by.get(i - 1).copied().unwrap_or(Ivl::whole());
                let y_hi = by.get(i).copied().unwrap_or(Ivl::whole());
                if let Some(slot) = bx.get_mut(i) {
                    *slot = lerp_ivl(x_lo, x_hi, alpha);
                }
                if let Some(slot) = by.get_mut(i) {
                    *slot = lerp_ivl(y_lo, y_hi, alpha);
                }
            }
        }
        for m in ((p + 1)..(2 * p)).rev() {
            let prev = kt.get(m - 1).copied().unwrap_or(f64::NAN);
            if let Some(slot) = kt.get_mut(m) {
                *slot = prev;
            }
        }
        if let Some(slot) = kt.get_mut(p) {
            *slot = b;
        }
    }

    // Closed-form Bernstein integral: sum_k (sum_i W[i, k] * bx[i]) * (by[k + 1] - by[k]).
    let mut local = IZ;
    for kk in 0..p {
        let dy = sub_nz(
            by.get(kk + 1).copied().unwrap_or(Ivl::whole()),
            by.get(kk).copied().unwrap_or(Ivl::whole()),
        );
        if is_zero(dy) {
            continue;
        }
        let c_pm1_k = binomial(p - 1, kk);
        let mut row = IZ;
        for i in 0..=p {
            let bxi = bx.get(i).copied().unwrap_or(Ivl::whole());
            if is_zero(bxi) {
                continue;
            }
            let num = binomial(p, i) * c_pm1_k;
            let den = 2.0 * binomial(2 * p - 1, i + kk);
            let w_ik = Ivl::from(num) / Ivl::from(den);
            row = add_nz(row, bxi * w_ik);
        }
        if !is_zero(row) {
            local = add_nz(local, row * dy);
        }
    }
    let dy_total = sub_nz(
        by.get(p).copied().unwrap_or(Ivl::whole()),
        by.first().copied().unwrap_or(Ivl::whole()),
    );
    finish_bezier_integral(rx, dy_total, local, w0, x0)
}

/// 2D rational quotient derivatives `dst_x[0..=ld]`, `dst_y[0..=ld]` from homogeneous
/// derivatives `av_x, av_y, wv` of degree `p` (NURBS Book A4.4).
fn quotient_2d(
    av_x: &[Ivl],
    av_y: &[Ivl],
    wv: &[Ivl],
    p: usize,
    ld: usize,
    dst_x: &mut [Ivl; ORDER + 2],
    dst_y: &mut [Ivl; ORDER + 2],
) {
    let w0 = wv.first().copied().unwrap_or(IZ);
    let excludes_zero = w0.lo > 0.0 || w0.hi < 0.0;
    if !excludes_zero {
        for slot in dst_x.iter_mut().take(ld + 1) {
            *slot = Ivl::whole();
        }
        for slot in dst_y.iter_mut().take(ld + 1) {
            *slot = Ivl::whole();
        }
        return;
    }
    let inv_w0 = Ivl::checked(1.0 / w0.hi, 1.0 / w0.lo);
    for d in 0..=ld {
        let mut vx = if d <= p {
            av_x.get(d).copied().unwrap_or(IZ)
        } else {
            IZ
        };
        let mut vy = if d <= p {
            av_y.get(d).copied().unwrap_or(IZ)
        } else {
            IZ
        };
        let mut c = 1.0_f64;
        let i_max = d.min(p);
        for i in 1..=i_max {
            c = c * (d - i + 1) as f64 / i as f64;
            let wi = wv.get(i).copied().unwrap_or(IZ);
            let prev_x = dst_x.get(d - i).copied().unwrap_or(Ivl::whole());
            let prev_y = dst_y.get(d - i).copied().unwrap_or(Ivl::whole());
            if is_zero(wi) && prev_x.is_finite() && prev_y.is_finite() {
                continue;
            }
            let ci = wi.mul_f64(c);
            if !(is_zero(prev_x) && ci.is_finite()) {
                vx = vx - ci * prev_x;
            }
            if !(is_zero(prev_y) && ci.is_finite()) {
                vy = vy - ci * prev_y;
            }
        }
        if let Some(slot) = dst_x.get_mut(d) {
            *slot = vx * inv_w0;
        }
        if let Some(slot) = dst_y.get_mut(d) {
            *slot = vy * inv_w0;
        }
    }
}

/// Stack-allocated 2D homogeneous derivatives `(A_x, A_y, W)` at a span midpoint.
struct HomogDerivs {
    x: [Ivl; MAX_STACK_DEG + 1],
    y: [Ivl; MAX_STACK_DEG + 1],
    w: [Ivl; MAX_STACK_DEG + 1],
}

/// Stack-allocated 2D curve derivatives at `m` and over `[a, b]`, centred about `ox`.
struct Derivs2dPair {
    mid_x: [Ivl; ORDER + 2],
    mid_y: [Ivl; ORDER + 2],
    over_x: [Ivl; ORDER + 2],
    over_y: [Ivl; ORDER + 2],
    x0_eff: Ivl,
}

/// Evaluates 2D homogeneous derivatives `(am_x, am_y, wm)` of `cn` at `m` on `span` using
/// stack buffers (`p <= MAX_STACK_DEG`).
fn homog_derivs_at_mid(cn: &NurbsCurve, span: usize, m: f64) -> HomogDerivs {
    const MAX_DIM: usize = MAX_STACK_DEG + 1;
    let p = cn.p;
    let stride = p + 1;
    let mut am_x = [IZ; MAX_DIM];
    let mut am_y = [IZ; MAX_DIM];
    let mut wm = [IZ; MAX_DIM];

    let accum = |nb: &[Ivl],
                 am_x: &mut [Ivl; MAX_DIM],
                 am_y: &mut [Ivl; MAX_DIM],
                 wm: &mut [Ivl; MAX_DIM]| {
        for d in 0..=p {
            let (mut x, mut y, mut w) = (IZ, IZ, IZ);
            let row = d * stride;
            for j in 0..=p {
                let nj = nb.get(row + j).copied().unwrap_or(IZ);
                let li = 4 * (span + j - p);
                let vx = pw_at(&cn.pw, li);
                let vy = pw_at(&cn.pw, li + 1);
                let vw = pw_at(&cn.pw, li + 3);
                if is_zero(nj) && vx.is_finite() && vy.is_finite() && vw.is_finite() {
                    continue;
                }
                x = add_nz(x, nj.mul_f64(vx));
                y = add_nz(y, nj.mul_f64(vy));
                w = add_nz(w, nj.mul_f64(vw));
            }
            if let Some(slot) = am_x.get_mut(d) {
                *slot = x;
            }
            if let Some(slot) = am_y.get_mut(d) {
                *slot = y;
            }
            if let Some(slot) = wm.get_mut(d) {
                *slot = w;
            }
        }
    };

    if p <= 3 {
        let mut nb = [IZ; 16];
        ders_basis_into(&cn.u, span, p, Ivl::from(m), p, &mut nb);
        accum(&nb, &mut am_x, &mut am_y, &mut wm);
    } else {
        let mut nb = [IZ; MAX_DIM * MAX_DIM];
        ders_basis_into(&cn.u, span, p, Ivl::from(m), p, &mut nb);
        accum(&nb, &mut am_x, &mut am_y, &mut wm);
    }
    HomogDerivs {
        x: am_x,
        y: am_y,
        w: wm,
    }
}

/// Evaluates 2D curve derivatives at `m` (up to `order`) and over `[a, b]` (up to
/// `order + 1`) on `span`, sharing the basis evaluation and homogeneous derivatives at `m`
/// and centring the rational quotient about the midpoint's value.
fn curve_derivs_2d_pair(
    cn: &NurbsCurve,
    span: usize,
    a: f64,
    b: f64,
    m: f64,
    x0: Ivl,
    order: usize,
) -> Result<Derivs2dPair> {
    const MAX_DIM: usize = MAX_STACK_DEG + 1;
    let mut mid_x = [IZ; ORDER + 2];
    let mut mid_y = [IZ; ORDER + 2];
    let mut over_x = [IZ; ORDER + 2];
    let mut over_y = [IZ; ORDER + 2];
    let p = cn.p;
    if p > MAX_STACK_DEG || order > ORDER || span < p || span >= cn.n {
        let at_m = curve_derivs_over(cn, Ivl::from(m), order, Some(span))?;
        let over = curve_derivs_over(cn, Ivl::new(a, b), order + 1, Some(span))?;
        for ((dx, dy), v) in mid_x.iter_mut().zip(&mut mid_y).zip(&at_m) {
            *dx = v.x;
            *dy = v.y;
        }
        for ((dx, dy), v) in over_x.iter_mut().zip(&mut over_y).zip(&over) {
            *dx = v.x;
            *dy = v.y;
        }
        return Ok(Derivs2dPair {
            mid_x,
            mid_y,
            over_x,
            over_y,
            x0_eff: x0,
        });
    }

    let HomogDerivs {
        x: mut am_x,
        y: mut am_y,
        w: wm,
    } = homog_derivs_at_mid(cn, span, m);

    // Centre the rational quotient about the midpoint's curve value `o = (ox, oy)`:
    // `(A - o W) / W = C - o` keeps derivatives far narrower on curves far from the origin.
    let w0_mid = wm.first().copied().unwrap_or(IZ).mid();
    let ox = am_x.first().copied().unwrap_or(IZ).mid() / w0_mid;
    let oy = am_y.first().copied().unwrap_or(IZ).mid() / w0_mid;
    let x0_eff = if ox.is_finite() && oy.is_finite() {
        for d in 0..=p {
            let wd = wm.get(d).copied().unwrap_or(IZ);
            if !is_zero(wd) {
                if let Some(ax) = am_x.get_mut(d) {
                    *ax = *ax - wd.mul_f64(ox);
                }
                if let Some(ay) = am_y.get_mut(d) {
                    *ay = *ay - wd.mul_f64(oy);
                }
            }
        }
        x0 - Ivl::from(ox)
    } else {
        x0
    };

    quotient_2d(&am_x, &am_y, &wm, p, order, &mut mid_x, &mut mid_y);

    // Homogeneous Taylor expansion over `[a, b]` using `sq(dt)` for even powers.
    let dt = Ivl::new(a, b) - Ivl::from(m);
    let dt_sq = sq(dt);
    let mut dt_pow = [IZ; MAX_DIM];
    let mut dt_scaled = [IZ; MAX_DIM];
    if let Some(p0) = dt_pow.first_mut() {
        *p0 = Ivl::new(1.0, 1.0);
    }
    if let Some(s0) = dt_scaled.first_mut() {
        *s0 = Ivl::new(1.0, 1.0);
    }
    if p >= 1 {
        if let Some(p1) = dt_pow.get_mut(1) {
            *p1 = dt;
        }
        if let Some(s1) = dt_scaled.get_mut(1) {
            *s1 = dt;
        }
    }
    for k in 2..=p {
        let pk = if k == 2 {
            dt_sq
        } else if k % 2 == 0 {
            dt_pow.get(k - 2).copied().unwrap_or(IZ) * dt_sq
        } else {
            dt_pow.get(k - 1).copied().unwrap_or(IZ) * dt
        };
        if let Some(slot) = dt_pow.get_mut(k) {
            *slot = pk;
        }
        if let Some(slot) = dt_scaled.get_mut(k) {
            *slot = pk * inv_factorial(k);
        }
    }

    let mut av_x = [IZ; MAX_DIM];
    let mut av_y = [IZ; MAX_DIM];
    let mut wv = [IZ; MAX_DIM];
    for d in 0..=p {
        let (mut x, mut y, mut w) = (
            am_x.get(d).copied().unwrap_or(IZ),
            am_y.get(d).copied().unwrap_or(IZ),
            wm.get(d).copied().unwrap_or(IZ),
        );
        for j in (d + 1)..=p {
            let c = dt_scaled.get(j - d).copied().unwrap_or(IZ);
            let axj = am_x.get(j).copied().unwrap_or(IZ);
            let ayj = am_y.get(j).copied().unwrap_or(IZ);
            let wj = wm.get(j).copied().unwrap_or(IZ);
            if !(is_zero(axj) && c.is_finite()) {
                x = add_nz(x, axj * c);
            }
            if !(is_zero(ayj) && c.is_finite()) {
                y = add_nz(y, ayj * c);
            }
            if !(is_zero(wj) && c.is_finite()) {
                w = add_nz(w, wj * c);
            }
        }
        if let Some(slot) = av_x.get_mut(d) {
            *slot = x;
        }
        if let Some(slot) = av_y.get_mut(d) {
            *slot = y;
        }
        if let Some(slot) = wv.get_mut(d) {
            *slot = w;
        }
    }

    quotient_2d(&av_x, &av_y, &wv, p, order + 1, &mut over_x, &mut over_y);
    Ok(Derivs2dPair {
        mid_x,
        mid_y,
        over_x,
        over_y,
        x0_eff,
    })
}

/// The `n`-th derivative of `f = (x - x0) y'` from 2D curve derivatives `(dx, dy)` (to
/// order `n + 1`), by Leibniz's rule.
fn f_deriv_2d(dx: &[Ivl], dy: &[Ivl], x0_eff: Ivl, n: usize) -> Ivl {
    let x0_val = dx.first().copied().unwrap_or(Ivl::whole()) - x0_eff;
    let y_top = dy.get(n + 1).copied().unwrap_or(Ivl::whole());
    let mut s = if (is_zero(x0_val) && y_top.is_finite()) || (is_zero(y_top) && x0_val.is_finite())
    {
        IZ
    } else {
        x0_val * y_top
    };
    let mut c = 1.0_f64;
    for i in 1..=n {
        c = c * (n - i + 1) as f64 / i as f64;
        let xi = dx.get(i).copied().unwrap_or(Ivl::whole());
        let yi = dy.get(n - i + 1).copied().unwrap_or(Ivl::whole());
        if (is_zero(xi) && yi.is_finite()) || (is_zero(yi) && xi.is_finite()) {
            continue;
        }
        s = add_nz(s, (xi * yi).mul_f64(c));
    }
    s
}

/// The Taylor-model enclosure of `int (x - x0) y' dt` over `[a, b]` on the curve's piece
/// `span` at remainder order `order`.
fn piece_integral_order(
    cn: &NurbsCurve,
    span: usize,
    a: f64,
    b: f64,
    x0: Ivl,
    order: usize,
) -> Result<Ivl> {
    let m = 0.5 * (a + b);
    let Derivs2dPair {
        mid_x,
        mid_y,
        over_x,
        over_y,
        x0_eff,
    } = curve_derivs_2d_pair(cn, span, a, b, m, x0, order)?;

    // Knuth's TwoSum checks whether `2 * m == a + b` exactly in real arithmetic: when it
    // holds, `b - m == m - a == (b - a) / 2` exactly, so every odd moment `int (t - m)^j dt`
    // is identically 0 and only even terms need evaluation.
    let s = a + b;
    let v = s - a;
    let err = (a - (s - v)) + (b - v);
    let exact_mid = a.is_finite()
        && b.is_finite()
        && a < b
        && s.is_finite()
        && v.is_finite()
        && err == 0.0
        && m.is_finite()
        && 2.0 * m == s;

    if exact_mid {
        let h_raw = (Ivl::from(b) - Ivl::from(a)).mul_f64(0.5);
        let h = if h_raw.is_finite() {
            Ivl::new(h_raw.lo.max(0.0), h_raw.hi)
        } else {
            h_raw
        };
        let h_sq = sq(h);
        let mut h_pow = h; // h^(j + 1) for even j
        let mut sum = IZ;
        let mut j = 0usize;
        while j < order {
            let mom = h_pow.mul_f64(2.0) * inv_succ(j);
            let term = f_deriv_2d(&mid_x, &mid_y, x0_eff, j) * inv_factorial(j) * mom;
            sum = add_nz(sum, term);
            h_pow = h_pow * h_sq;
            j += 2;
        }
        // `j == order` when `order` is even (h_pow == h^(order + 1)); for odd `order`,
        // `j == order + 1`, so recompute h^(order + 1).
        let rem_h_pow = if order % 2 == 0 {
            h_pow
        } else {
            let mut pwr = h;
            for _ in 0..order {
                pwr = pwr * h;
            }
            pwr
        };
        let rem_mom = rem_h_pow.mul_f64(2.0) * inv_succ(order);
        let top = f_deriv_2d(&over_x, &over_y, x0_eff, order);
        let rem = if order % 2 == 0 {
            // `(t - m)^order >= 0` everywhere on `[a, b]`, so the sign of `top` is kept.
            let r = top * inv_factorial(order) * rem_mom;
            if r.is_finite() {
                r
            } else {
                Ivl::whole()
            }
        } else {
            let r = Ivl::from(top.mag()) * inv_factorial(order) * rem_mom;
            if r.hi.is_nan() {
                Ivl::whole()
            } else {
                Ivl::new(-r.hi, r.hi)
            }
        };
        return Ok(add_nz(sum, rem));
    }

    let (xl, xh) = (Ivl::from(a) - Ivl::from(m), Ivl::from(b) - Ivl::from(m));
    let nl = Ivl::from(0.0) - xl;
    let (mut ph, mut pl, mut pnl) = (xh, xl, nl);
    let mut sum = IZ;
    for j in 0..order {
        let mom = (ph - pl) * inv_succ(j);
        let term = f_deriv_2d(&mid_x, &mid_y, x0_eff, j) * inv_factorial(j) * mom;
        sum = add_nz(sum, term);
        ph = ph * xh;
        pl = pl * xl;
        pnl = pnl * nl;
    }
    let abs_mom = (ph + pnl) * inv_succ(order);
    let top = f_deriv_2d(&over_x, &over_y, x0_eff, order);
    let rem = if order % 2 == 0 {
        let r = top * inv_factorial(order) * abs_mom;
        if r.is_finite() {
            r
        } else {
            Ivl::whole()
        }
    } else {
        let r = Ivl::from(top.mag()) * inv_factorial(order) * abs_mom;
        if r.hi.is_nan() {
            Ivl::whole()
        } else {
            Ivl::new(-r.hi, r.hi)
        }
    };
    Ok(add_nz(sum, rem))
}

/// First and last non-empty knot spans `(span, a, b)` of `cn`, without allocating.
fn first_and_last_span(cn: &NurbsCurve) -> Option<((usize, f64, f64), (usize, f64, f64))> {
    let mut first = None;
    for k in cn.p..cn.n {
        let (a, b) = (knot(&cn.u, k as isize), knot(&cn.u, k as isize + 1));
        if a < b {
            first = Some((k, a, b));
            break;
        }
    }
    let first = first?;
    for k in (cn.p..cn.n).rev() {
        let (a, b) = (knot(&cn.u, k as isize), knot(&cn.u, k as isize + 1));
        if a < b {
            return Some((first, (k, a, b)));
        }
    }
    Some((first, first))
}

/// Encloses one endpoint of `cn` at knot `t` of span `span` (`at_left`: left end `u[span]`,
/// else right end `u[span + 1]`).
fn eval_end_point(cn: &NurbsCurve, span: usize, t: f64, at_left: bool) -> Result<[Ivl; 2]> {
    let p = cn.p;
    if t.is_finite() && span >= p && span < cn.n {
        let clamped = if p == 0 {
            true
        } else if at_left {
            let b = knot(&cn.u, span as isize + 1);
            b.is_finite()
                && t < b
                && ((span + 1 - p)..=span).all(|idx| knot(&cn.u, idx as isize) == t)
                && ((span + 1)..=(span + p)).all(|idx| {
                    let v = knot(&cn.u, idx as isize);
                    v.is_finite() && v >= b
                })
        } else {
            let a = knot(&cn.u, span as isize);
            a.is_finite()
                && a < t
                && ((span + 1)..=(span + p)).all(|idx| knot(&cn.u, idx as isize) == t)
                && ((span + 1 - p)..=span).all(|idx| {
                    let v = knot(&cn.u, idx as isize);
                    v.is_finite() && v <= a
                })
        };
        if clamped {
            let cp = if at_left { span - p } else { span };
            let xw = pw_at(&cn.pw, 4 * cp);
            let yw = pw_at(&cn.pw, 4 * cp + 1);
            let w = pw_at(&cn.pw, 4 * cp + 3);
            let coord = |c: f64| {
                if !c.is_finite() || !w.is_finite() || w == 0.0 {
                    Ivl::whole()
                } else if w == 1.0 {
                    Ivl::from(c)
                } else {
                    Ivl::from(c) / Ivl::from(w)
                }
            };
            return Ok([coord(xw), coord(yw)]);
        }
        if p <= MAX_STACK_DEG {
            let mut nb = [IZ; MAX_STACK_DEG + 1];
            ders_basis_into(&cn.u, span, p, Ivl::from(t), 0, &mut nb);
            let (mut x, mut y, mut w) = (IZ, IZ, IZ);
            for j in 0..=p {
                let nj = nb.get(j).copied().unwrap_or(IZ);
                let li = 4 * (span + j - p);
                let vx = pw_at(&cn.pw, li);
                let vy = pw_at(&cn.pw, li + 1);
                let vw = pw_at(&cn.pw, li + 3);
                if is_zero(nj) && vx.is_finite() && vy.is_finite() && vw.is_finite() {
                    continue;
                }
                x = add_nz(x, nj.mul_f64(vx));
                y = add_nz(y, nj.mul_f64(vy));
                w = add_nz(w, nj.mul_f64(vw));
            }
            return Ok([x / w, y / w]);
        }
    }
    let d = curve_derivs_over(cn, Ivl::from(t), 0, Some(span))?;
    let pt = d
        .first()
        .ok_or_else(|| SolidError::invalid_input(OP, "a curve point not evaluated"))?;
    Ok([pt.x, pt.y])
}

/// The curve's start and end points `(x, y)`, enclosed.
fn ends(cn: &NurbsCurve) -> Result<([Ivl; 2], [Ivl; 2])> {
    let Some(((k0, a, _), (k1, _, b))) = first_and_last_span(cn) else {
        return Err(SolidError::invalid_input(OP, "a curve with no knot span"));
    };
    Ok((
        eval_end_point(cn, k0, a, true)?,
        eval_end_point(cn, k1, b, false)?,
    ))
}

/// [`LoopAreaMemo`]'s cap on the words its keys hold (8 bytes each): past it the memo
/// starts again. A guard on memory only: clearing the memo changes no result.
const LOOP_AREA_MEMO_WORDS: usize = 1 << 20;

/// The memo of loop area signs a kernel keeps (not upstream): [`loop_area_sign`]'s result
/// for each loop it certified, by every bit of the loop's input (each curve's degree,
/// knots and homogeneous control points, and its sense). The certificate is a function of
/// that input alone (the kernel is read only for its cancel token), so a hit returns, to
/// the bit, what certifying the loop again returns. A body's check certifies each face's
/// loops twice (both of its pointer checks), and the checks of a body and of the bodies
/// made from it meet the same loops again; each is certified once. Only a certificate that
/// finished is kept (a cancelled one is not). [`Kernel::memoize_curve_caches`] turns it
/// off, with the curve cache memo.
///
/// Since a sign is a function of the loop's bits alone, kernels may share one memo
/// ([`crate::kernel::SharedMemos`], [`LoopAreaMemo::shared`]): a loop one kernel certified
/// is then answered on every kernel holding it, with the same certificate.
#[derive(Debug, Default)]
pub struct LoopAreaMemo(std::sync::Arc<std::sync::Mutex<LoopAreaSigns>>);

/// The signs a [`LoopAreaMemo`] keeps, by loop.
#[derive(Debug, Default)]
struct LoopAreaSigns {
    signs: std::collections::HashMap<Vec<u64>, LoopAreaSign>,
    words: usize,
}

impl LoopAreaMemo {
    /// The signs, locked; a panic elsewhere while they were held left only whole entries
    /// (each insert is one), so they are read on.
    fn lock(&self) -> std::sync::MutexGuard<'_, LoopAreaSigns> {
        self.0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The loops the memo keeps.
    #[must_use]
    pub fn len(&self) -> usize {
        self.lock().signs.len()
    }

    /// Whether it keeps none.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.lock().signs.is_empty()
    }

    /// A memo holding the same signs as this one: what either certifies, both answer.
    #[must_use]
    pub fn shared(&self) -> LoopAreaMemo {
        LoopAreaMemo(std::sync::Arc::clone(&self.0))
    }
}

/// The memo key of a loop: every bit of its input, each curve's sense, degree and counts
/// first so that no two inputs share a key.
fn memo_key(curves: &[(&NurbsCurve, bool)]) -> Vec<u64> {
    let cap = curves
        .iter()
        .map(|(cn, _)| 5 + cn.u.len() + cn.pw.len())
        .sum();
    let mut key = Vec::with_capacity(cap);
    for &(cn, forwards) in curves {
        key.push(u64::from(forwards));
        key.push(cn.p as u64);
        key.push(cn.n as u64);
        key.push(cn.u.len() as u64);
        key.push(cn.pw.len() as u64);
        key.extend(cn.u.iter().map(|x| x.to_bits()));
        key.extend(cn.pw.iter().map(|x| x.to_bits()));
    }
    key
}

/// The certified signed area of the closed loop of `curves` (each `(curve, forwards)`) and
/// the straight segments joining each curve's end to the next one's start, and its sign
/// (see the module). A loop the kernel certified before is answered from its memo
/// ([`LoopAreaMemo`]), to the bit as certifying it again.
///
/// # Errors
///
/// [`SolidError::InvalidInput`] for no curves or a curve with no knot span;
/// [`SolidError::Cancelled`] when the kernel's cancel token fires.
pub fn loop_area_sign(k: &Kernel, curves: &[(&NurbsCurve, bool)]) -> Result<LoopAreaSign> {
    if !k.memoize_curve_caches || curves.is_empty() {
        return certify(k, curves);
    }
    let key = memo_key(curves);
    if let Some(&hit) = k.loop_area_memo.borrow().lock().signs.get(&key) {
        return Ok(hit);
    }
    let sign = certify(k, curves)?;
    let shared = k.loop_area_memo.borrow();
    let mut memo = shared.lock();
    if memo.words + key.len() > LOOP_AREA_MEMO_WORDS {
        memo.signs.clear();
        memo.words = 0;
    }
    memo.words += key.len();
    memo.signs.insert(key, sign);
    Ok(sign)
}

/// [`loop_area_sign`] computed: the certificate itself.
fn certify(k: &Kernel, curves: &[(&NurbsCurve, bool)]) -> Result<LoopAreaSign> {
    area_sign(k, curves, &[])
}

/// [`loop_area_sign`] of the loop with curve `i` translated by a vector in `shifts[i]`
/// (intervals `(sx, sy)` holding it; no translation for a curve past the end of `shifts`),
/// enclosed for the exact translation (see the module).
///
/// # Errors
///
/// As [`loop_area_sign`].
pub fn lifted_loop_area_sign(
    k: &Kernel,
    curves: &[(&NurbsCurve, bool)],
    shifts: &[(Ivl, Ivl)],
) -> Result<LoopAreaSign> {
    area_sign(k, curves, shifts)
}

/// `p + s` enclosed, `p` unchanged where `s` is the point interval 0.
fn shifted(p: [Ivl; 2], s: (Ivl, Ivl)) -> [Ivl; 2] {
    let zero = Ivl::from(0.0);
    let [x, y] = p;
    [
        if s.0 == zero { x } else { x + s.0 },
        if s.1 == zero { y } else { y + s.1 },
    ]
}

/// Decides the sign from a certified enclosure `t`, if it excludes 0 and is finite.
#[inline]
fn decide(t: Ivl, cells: usize) -> Option<LoopAreaSign> {
    let area = LoopArea {
        lo: t.lo,
        hi: t.hi,
        cells,
    };
    // written so that a NaN end decides nothing
    if t.lo > 0.0 && t.hi.is_finite() {
        return Some(LoopAreaSign::Positive(area));
    }
    if t.hi < 0.0 && t.lo.is_finite() {
        return Some(LoopAreaSign::Negative(area));
    }
    None
}

/// [`lifted_loop_area_sign`]; [`loop_area_sign`] with no shifts.
fn area_sign(
    k: &Kernel,
    curves: &[(&NurbsCurve, bool)],
    shifts: &[(Ivl, Ivl)],
) -> Result<LoopAreaSign> {
    let zero = Ivl::from(0.0);
    let shift = |i: usize| shifts.get(i).copied().unwrap_or((zero, zero));
    if curves.is_empty() {
        return Err(SolidError::invalid_input(OP, "a loop with no curves"));
    }
    // each curve's start and end in the loop's direction
    let mut loop_ends = Vec::with_capacity(curves.len());
    for (i, &(cn, forwards)) in curves.iter().enumerate() {
        let (s, e) = ends(cn)?;
        let (s, e) = (shifted(s, shift(i)), shifted(e, shift(i)));
        loop_ends.push(if forwards { (s, e) } else { (e, s) });
    }
    let x0 = Ivl::from(loop_ends.first().map_or(f64::NAN, |(s, _)| s[0].mid()));
    if !x0.lo.is_finite() {
        return Ok(LoopAreaSign::Undecided(LoopArea {
            lo: f64::NEG_INFINITY,
            hi: f64::INFINITY,
            cells: 0,
        }));
    }

    // the closing segments, from each curve's end to the next one's start
    let mut fixed = IZ;
    for ((_, p), (q, _)) in loop_ends.iter().zip(loop_ends.iter().cycle().skip(1)) {
        if p[1].lo == p[1].hi
            && q[1].lo == q[1].hi
            && p[1].lo == q[1].lo
            && p[1].lo.is_finite()
            && p[0].is_finite()
            && q[0].is_finite()
        {
            continue;
        }
        let seg = ((p[0] - x0) + (q[0] - x0)) * (q[1] - p[1]) * Ivl::from(0.5);
        fixed = add_nz(fixed, seg);
    }
    if !fixed.is_finite() {
        return Ok(LoopAreaSign::Undecided(LoopArea {
            lo: fixed.lo,
            hi: fixed.hi,
            cells: 0,
        }));
    }

    let mut eval_count: usize = 0;
    let mut cells: Vec<Cell> = Vec::new();
    let mut alive: Vec<bool> = Vec::new();
    let mut heap: BinaryHeap<(u64, Reverse<usize>)> = BinaryHeap::new();
    let push_cell = |cells: &mut Vec<Cell>,
                     alive: &mut Vec<bool>,
                     heap: &mut BinaryHeap<(u64, Reverse<usize>)>,
                     curve: usize,
                     span: usize,
                     a: f64,
                     b: f64,
                     depth: u32,
                     order: usize,
                     promote: bool,
                     child_order: usize,
                     prior: Ivl|
     -> Result<Ivl> {
        let (cn, forwards) = curves
            .get(curve)
            .copied()
            .ok_or_else(|| SolidError::invalid_input(OP, "a cell of no curve"))?;
        // (x + sx) - x0 = x - (x0 - sx)
        let sx = shift(curve).0;
        let x0_curve = if sx == zero { x0 } else { x0 - sx };
        let mut enc = piece_integral_order(cn, span, a, b, x0_curve, order)?;
        if !forwards {
            enc = Ivl::new(-enc.hi, -enc.lo);
        }
        enc = intersect_ivl(enc, prior);
        // Raising `order` cannot narrow an unbounded cell (weights not proved non-zero):
        // bisect directly instead of wasting an ORDER evaluation.
        let promote = promote && enc.is_finite() && order < ORDER;
        let w = enc.hi - enc.lo;
        // the widest first; an unbounded or undefined one before every bounded one
        let key = if w >= 0.0 { w } else { f64::INFINITY };
        heap.push((key.to_bits(), Reverse(cells.len())));
        cells.push(Cell {
            curve,
            span,
            a,
            b,
            depth,
            order,
            promote,
            child_order,
            enc,
        });
        alive.push(true);
        Ok(enc)
    };

    for (ci, &(cn, forwards)) in curves.iter().enumerate() {
        let sx = shift(ci).0;
        let x0_curve = if sx == zero { x0 } else { x0 - sx };
        for span in cn.p..cn.n {
            let (a, b) = (knot(&cn.u, span as isize), knot(&cn.u, span as isize + 1));
            if a < b {
                eval_count += 1;
                if eval_count % 64 == 0 {
                    k.check_cancelled(OP)?;
                }
                match classify_span(cn, span) {
                    SpanKind::Poly(w0) => {
                        let mut enc = bezier_span_integral(cn, span, x0_curve, w0);
                        if !forwards {
                            enc = Ivl::new(-enc.hi, -enc.lo);
                        }
                        fixed = add_nz(fixed, enc);
                        if !fixed.is_finite() {
                            return Ok(LoopAreaSign::Undecided(LoopArea {
                                lo: fixed.lo,
                                hi: fixed.hi,
                                cells: eval_count,
                            }));
                        }
                    }
                    SpanKind::NonFinite => {
                        return Ok(LoopAreaSign::Undecided(LoopArea {
                            lo: f64::NEG_INFINITY,
                            hi: f64::INFINITY,
                            cells: eval_count,
                        }));
                    }
                    SpanKind::General => {
                        push_cell(
                            &mut cells,
                            &mut alive,
                            &mut heap,
                            ci,
                            span,
                            a,
                            b,
                            0,
                            FIRST_ORDER,
                            true,
                            ORDER,
                            Ivl::whole(),
                        )?;
                    }
                }
            }
        }
    }

    // Fast path: all spans were enclosed in exact closed form (no rational cells to refine).
    if cells.is_empty() {
        if let Some(sign) = decide(fixed, eval_count) {
            return Ok(sign);
        }
        return Ok(LoopAreaSign::Undecided(LoopArea {
            lo: fixed.lo,
            hi: fixed.hi,
            cells: eval_count,
        }));
    }

    let total = |fixed: Ivl, cells: &[Cell], alive: &[bool]| {
        let mut sum = fixed;
        for (c, &on) in cells.iter().zip(alive) {
            if on {
                sum = add_nz(sum, c.enc);
            }
        }
        sum
    };

    let mut best = total(fixed, &cells, &alive);
    if let Some(sign) = decide(best, eval_count) {
        return Ok(sign);
    }

    // Running f64 estimate of live cells' sum + `fixed` (with non-finite cells tracked
    // separately) avoids O(N^2) re-summation while checking exact interval sums on demand.
    let mut est_lo = fixed.lo;
    let mut est_hi = fixed.hi;
    let mut inf_count: usize = 0;
    for (c, &on) in cells.iter().zip(&alive) {
        if on {
            if c.enc.lo.is_finite() && c.enc.hi.is_finite() {
                est_lo += c.enc.lo;
                est_hi += c.enc.hi;
            } else {
                inf_count += 1;
            }
        }
    }
    let mut checked = eval_count;
    let mut next_check = eval_count + (cells.len() / 4).max(32);

    loop {
        if cells.len() >= CELL_BUDGET {
            best = intersect_ivl(total(fixed, &cells, &alive), best);
            if let Some(sign) = decide(best, eval_count) {
                return Ok(sign);
            }
            return Ok(LoopAreaSign::Undecided(LoopArea {
                lo: best.lo,
                hi: best.hi,
                cells: eval_count,
            }));
        }

        // Pop the widest live cell that can be promoted or cut.
        let Some((i, c)) = (loop {
            let Some((_, Reverse(i))) = heap.pop() else {
                break None;
            };
            if !alive.get(i).copied().unwrap_or(false) {
                continue;
            }
            let Some(c) = cells.get(i).copied() else {
                continue;
            };
            if c.promote && c.order < ORDER {
                break Some((i, c));
            }
            let tm = 0.5 * (c.a + c.b);
            if c.depth < MAX_DEPTH && c.a < tm && tm < c.b {
                break Some((i, c));
            }
        }) else {
            best = intersect_ivl(total(fixed, &cells, &alive), best);
            if let Some(sign) = decide(best, eval_count) {
                return Ok(sign);
            }
            return Ok(LoopAreaSign::Undecided(LoopArea {
                lo: best.lo,
                hi: best.hi,
                cells: eval_count,
            }));
        };

        if let Some(on) = alive.get_mut(i) {
            *on = false;
        }
        if c.enc.lo.is_finite() && c.enc.hi.is_finite() {
            est_lo -= c.enc.lo;
            est_hi -= c.enc.hi;
        } else {
            inf_count = inf_count.saturating_sub(1);
        }

        if c.promote && c.order < ORDER {
            let new_enc = push_cell(
                &mut cells,
                &mut alive,
                &mut heap,
                c.curve,
                c.span,
                c.a,
                c.b,
                c.depth,
                ORDER,
                false,
                ORDER,
                c.enc,
            )?;
            eval_count += 1;
            // Full order pays for children only where it narrowed this cell at least as
            // much as a bisection would.
            if let Some(last) = cells.last_mut() {
                let old_w = c.enc.hi - c.enc.lo;
                let new_w = new_enc.hi - new_enc.lo;
                let paid = new_w <= 0.5 * old_w;
                last.child_order = if paid { ORDER } else { FIRST_ORDER };
            }
            if new_enc.lo.is_finite() && new_enc.hi.is_finite() {
                est_lo += new_enc.lo;
                est_hi += new_enc.hi;
            } else {
                inf_count += 1;
            }
        } else {
            let tm = 0.5 * (c.a + c.b);
            let (child_ord, child_promote, grand_ord) = if c.enc.is_finite() {
                (c.child_order, false, c.child_order)
            } else {
                (FIRST_ORDER, true, ORDER)
            };
            for (ca, cb) in [(c.a, tm), (tm, c.b)] {
                let child_enc = push_cell(
                    &mut cells,
                    &mut alive,
                    &mut heap,
                    c.curve,
                    c.span,
                    ca,
                    cb,
                    c.depth + 1,
                    child_ord,
                    child_promote,
                    grand_ord,
                    Ivl::whole(),
                )?;
                eval_count += 1;
                if child_enc.lo.is_finite() && child_enc.hi.is_finite() {
                    est_lo += child_enc.lo;
                    est_hi += child_enc.hi;
                } else {
                    inf_count += 1;
                }
            }
        }

        if eval_count % 64 < 2 {
            k.check_cancelled(OP)?;
        }

        let looks_done = inf_count == 0 && (est_lo > 0.0 || est_hi < 0.0);
        let cooldown = if cells.len() <= 64 { 0 } else { 8 };
        let due = eval_count >= next_check || (looks_done && eval_count >= checked + cooldown);
        if due {
            let t = total(fixed, &cells, &alive);
            best = intersect_ivl(t, best);
            if let Some(sign) = decide(best, eval_count) {
                return Ok(sign);
            }
            if inf_count == 0 {
                est_lo = t.lo;
                est_hi = t.hi;
            }
            checked = eval_count;
            next_check = eval_count + (cells.len() / 4).max(32);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The straight segment from `a` to `z` as a degree 1 curve on `[0, 1]`.
    fn segment(a: [f64; 2], z: [f64; 2]) -> NurbsCurve {
        NurbsCurve {
            p: 1,
            n: 2,
            u: vec![0.0, 0.0, 1.0, 1.0],
            pw: vec![a[0], a[1], 0.0, 1.0, z[0], z[1], 0.0, 1.0],
        }
    }

    /// The quarter circle of radius `r` about `(cx, cy)` from angle 0 to 90 degrees, as a
    /// rational quadratic.
    fn quarter_arc(cx: f64, cy: f64, r: f64) -> NurbsCurve {
        let w = std::f64::consts::FRAC_1_SQRT_2;
        NurbsCurve {
            p: 2,
            n: 3,
            u: vec![0.0, 0.0, 0.0, 1.0, 1.0, 1.0],
            pw: vec![
                cx + r,
                cy,
                0.0,
                1.0,
                (cx + r) * w,
                (cy + r) * w,
                0.0,
                w,
                cx,
                cy + r,
                0.0,
                1.0,
            ],
        }
    }

    fn holds(a: &LoopArea, v: f64) -> bool {
        a.lo <= v && v <= a.hi
    }

    /// A square decides positive counter-clockwise and negative clockwise, its enclosure
    /// holding +-16, the same far from the origin.
    #[test]
    fn a_square_decides_both_ways() {
        let k = Kernel::default();
        for o in [0.0, 1e6] {
            let c = [[o, o], [o + 4.0, o], [o + 4.0, o + 4.0], [o, o + 4.0]];
            let sides: Vec<NurbsCurve> = (0..4).map(|i| segment(c[i], c[(i + 1) % 4])).collect();
            let ccw: Vec<(&NurbsCurve, bool)> = sides.iter().map(|s| (s, true)).collect();
            match loop_area_sign(&k, &ccw).unwrap() {
                LoopAreaSign::Positive(a) => assert!(holds(&a, 16.0), "{a:?}"),
                other => panic!("{other:?}"),
            }
            let cw: Vec<(&NurbsCurve, bool)> = sides.iter().rev().map(|s| (s, false)).collect();
            match loop_area_sign(&k, &cw).unwrap() {
                LoopAreaSign::Negative(a) => assert!(holds(&a, -16.0), "{a:?}"),
                other => panic!("{other:?}"),
            }
        }
    }

    /// The quarter annulus between radii 1e4 and 1e4 + 1e-3 about the origin (area
    /// `pi/4 ((r + t)^2 - r^2)` = 15.708, its box 1e8): positive, its enclosure holding the
    /// closed form; the same loop reversed is negative.
    #[test]
    fn a_far_thin_quarter_annulus_decides_around_its_closed_form() {
        let k = Kernel::default();
        let (r, t) = (1e4, 1e-3);
        let area = std::f64::consts::FRAC_PI_4 * ((r + t) * (r + t) - r * r);
        let outer = quarter_arc(0.0, 0.0, r + t);
        let inner = quarter_arc(0.0, 0.0, r);
        let bottom = segment([r, 0.0], [r + t, 0.0]);
        let left = segment([0.0, r + t], [0.0, r]);
        let ccw = [
            (&bottom, true),
            (&outer, true),
            (&left, true),
            (&inner, false),
        ];
        match loop_area_sign(&k, &ccw).unwrap() {
            LoopAreaSign::Positive(a) => {
                assert!(holds(&a, area), "{a:?} misses {area}");
                assert!(a.cells < 200, "{a:?}");
            }
            other => panic!("{other:?}"),
        }
        let cw = [
            (&inner, true),
            (&left, false),
            (&outer, false),
            (&bottom, false),
        ];
        match loop_area_sign(&k, &cw).unwrap() {
            LoopAreaSign::Negative(a) => assert!(holds(&a, -area), "{a:?} misses {}", -area),
            other => panic!("{other:?}"),
        }
    }

    /// Loops of area 0 never decide: a curve and its way back, and a figure of eight of two
    /// equal squares of opposite sense. Their enclosures hold 0.
    #[test]
    fn a_loop_of_zero_area_stays_undecided() {
        let k = Kernel::default();
        let arc = quarter_arc(1e4, 0.0, 3.0);
        match loop_area_sign(&k, &[(&arc, true), (&arc, false)]).unwrap() {
            LoopAreaSign::Undecided(a) => assert!(holds(&a, 0.0), "{a:?}"),
            other => panic!("{other:?}"),
        }
        let c = [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [1.0, 2.0],
            [2.0, 2.0],
            [2.0, 1.0],
            [1.0, 1.0],
            [0.0, 1.0],
        ];
        let sides: Vec<NurbsCurve> = (0..8).map(|i| segment(c[i], c[(i + 1) % 8])).collect();
        let eight: Vec<(&NurbsCurve, bool)> = sides.iter().map(|s| (s, true)).collect();
        match loop_area_sign(&k, &eight).unwrap() {
            LoopAreaSign::Undecided(a) => assert!(holds(&a, 0.0), "{a:?}"),
            other => panic!("{other:?}"),
        }
    }

    /// A NaN in a curve decides nothing.
    #[test]
    fn a_nan_point_decides_nothing() {
        let k = Kernel::default();
        let a = segment([0.0, 0.0], [1.0, 0.0]);
        let b = segment([1.0, 0.0], [f64::NAN, 1.0]);
        let c = segment([f64::NAN, 1.0], [0.0, 0.0]);
        let r = loop_area_sign(&k, &[(&a, true), (&b, true), (&c, true)]).unwrap();
        assert!(matches!(r, LoopAreaSign::Undecided(_)), "{r:?}");
    }
    /// A unit square on a strip of period 1 written with its top side at its other copy
    /// (`x` 1 lower) decides as the square, its enclosure holding 1, once the top is
    /// shifted back by one period; written with its left side one period up in `y` and
    /// shifted back, likewise. No shifts give exactly [`loop_area_sign`].
    #[test]
    fn a_lifted_square_decides_as_the_square() {
        let k = Kernel::default();
        let sides = [
            segment([0.0, 0.0], [1.0, 0.0]),
            segment([1.0, 0.0], [1.0, 1.0]),
            segment([0.0, 1.0], [-1.0, 1.0]),
            segment([0.0, 1.0], [0.0, 0.0]),
        ];
        let lp: Vec<(&NurbsCurve, bool)> = sides.iter().map(|c| (c, true)).collect();
        let (o, one) = (Ivl::from(0.0), Ivl::from(1.0));
        let shifts = [(o, o), (o, o), (one, o), (o, o)];
        let LoopAreaSign::Positive(a) = lifted_loop_area_sign(&k, &lp, &shifts).unwrap() else {
            panic!("the lifted square is counter-clockwise");
        };
        assert!(holds(&a, 1.0), "{a:?}");
        // no shifts: the same as loop_area_sign
        assert_eq!(
            lifted_loop_area_sign(&k, &lp, &[]).unwrap(),
            loop_area_sign(&k, &lp).unwrap()
        );
        // the square with its left side written one period up in y
        let top = segment([1.0, 1.0], [0.0, 1.0]);
        let left_up = segment([0.0, 2.0], [0.0, 1.0]);
        let lp: Vec<(&NurbsCurve, bool)> = [&sides[0], &sides[1], &top, &left_up]
            .into_iter()
            .map(|c| (c, true))
            .collect();
        let shifts = [(o, o), (o, o), (o, o), (o, Ivl::new(-1.0, -1.0))];
        let LoopAreaSign::Positive(a) = lifted_loop_area_sign(&k, &lp, &shifts).unwrap() else {
            panic!("the square shifted in y is counter-clockwise");
        };
        assert!(holds(&a, 1.0), "{a:?}");
    }

    /// The lifted form never meets the memo: a unit square written with its right side two
    /// periods left (`x` 2 lower) is, unshifted, the clockwise loop (0,0) (1,0) (-1,0)
    /// (-1,1) (1,1) (0,1) of area -1, and shifted back by 2 the square of area 1. With the
    /// memo on, either call first, each gives its own answer and the lifted one keeps nothing.
    #[test]
    fn a_lifted_loop_is_not_answered_from_the_memo() {
        let sides = [
            segment([0.0, 0.0], [1.0, 0.0]),
            segment([-1.0, 0.0], [-1.0, 1.0]),
            segment([1.0, 1.0], [0.0, 1.0]),
            segment([0.0, 1.0], [0.0, 0.0]),
        ];
        let lp: Vec<(&NurbsCurve, bool)> = sides.iter().map(|c| (c, true)).collect();
        let o = Ivl::from(0.0);
        let shifts = [(o, o), (Ivl::from(2.0), o), (o, o), (o, o)];
        for unshifted_first in [true, false] {
            let k = Kernel {
                memoize_curve_caches: true,
                ..Kernel::default()
            };
            let (plain, lifted) = if unshifted_first {
                let plain = loop_area_sign(&k, &lp).unwrap();
                (plain, lifted_loop_area_sign(&k, &lp, &shifts).unwrap())
            } else {
                let lifted = lifted_loop_area_sign(&k, &lp, &shifts).unwrap();
                (loop_area_sign(&k, &lp).unwrap(), lifted)
            };
            let LoopAreaSign::Negative(a) = plain else {
                panic!("unshifted, the loop is clockwise: {plain:?}");
            };
            assert!(holds(&a, -1.0), "{a:?}");
            let LoopAreaSign::Positive(a) = lifted else {
                panic!("lifted, the loop is the square: {lifted:?}");
            };
            assert!(holds(&a, 1.0), "{a:?}");
            assert_eq!(
                k.loop_area_memo.borrow().len(),
                1,
                "only the unshifted loop is kept"
            );
            assert_eq!(loop_area_sign(&k, &lp).unwrap(), plain);
        }
    }

    /// The kernel's memo answers a loop it certified before with the certificate itself, to
    /// the bit (the enclosure and its cell count too): a positive, a negative and an
    /// undecided loop, each certified with the memo off, then twice with it on. A loop and
    /// its reverse are two entries; with the memo off nothing is kept.
    #[test]
    fn a_remembered_loop_area_is_the_certificate() {
        let (r, t) = (1e4, 1e-3);
        let outer = quarter_arc(0.0, 0.0, r + t);
        let inner = quarter_arc(0.0, 0.0, r);
        let bottom = segment([r, 0.0], [r + t, 0.0]);
        let left = segment([0.0, r + t], [0.0, r]);
        let arc = quarter_arc(1e4, 0.0, 3.0);
        let loops: [Vec<(&NurbsCurve, bool)>; 3] = [
            vec![
                (&bottom, true),
                (&outer, true),
                (&left, true),
                (&inner, false),
            ],
            vec![
                (&inner, true),
                (&left, false),
                (&outer, false),
                (&bottom, false),
            ],
            vec![(&arc, true), (&arc, false)],
        ];
        let off = Kernel {
            memoize_curve_caches: false,
            ..Kernel::default()
        };
        let on = Kernel {
            memoize_curve_caches: true,
            ..Kernel::default()
        };
        for (i, lp) in loops.iter().enumerate() {
            let fresh = format!("{:?}", loop_area_sign(&off, lp).unwrap());
            let first = format!("{:?}", loop_area_sign(&on, lp).unwrap());
            assert_eq!(on.loop_area_memo.borrow().len(), i + 1);
            let again = format!("{:?}", loop_area_sign(&on, lp).unwrap());
            assert_eq!(
                on.loop_area_memo.borrow().len(),
                i + 1,
                "a hit adds nothing"
            );
            assert_eq!(first, fresh);
            assert_eq!(again, fresh);
        }
        assert!(off.loop_area_memo.borrow().is_empty());
        assert!(matches!(
            loop_area_sign(&on, &loops[2]).unwrap(),
            LoopAreaSign::Undecided(_)
        ));
    }

    /// A kernel sharing another's memos (`Kernel::share_memos`) answers a loop the other
    /// certified with the other's certificate, to the bit, and adds no entry; a kernel of its
    /// own keeps nothing of it.
    #[test]
    fn a_loop_area_another_kernel_certified_is_the_certificate() {
        let (r, t) = (1e4, 1e-3);
        let outer = quarter_arc(0.0, 0.0, r + t);
        let inner = quarter_arc(0.0, 0.0, r);
        let bottom = segment([r, 0.0], [r + t, 0.0]);
        let left = segment([0.0, r + t], [0.0, r]);
        let lp = vec![
            (&bottom, true),
            (&outer, true),
            (&left, true),
            (&inner, false),
        ];
        let off = Kernel {
            memoize_curve_caches: false,
            ..Kernel::default()
        };
        let first = Kernel::default();
        let mut second = Kernel::default();
        second.share_memos(&first.shared_memos());
        let fresh = format!("{:?}", loop_area_sign(&off, &lp).unwrap());
        assert_eq!(format!("{:?}", loop_area_sign(&first, &lp).unwrap()), fresh);
        assert_eq!(
            second.loop_area_memo.borrow().len(),
            1,
            "the first kernel's entry"
        );
        assert_eq!(
            format!("{:?}", loop_area_sign(&second, &lp).unwrap()),
            fresh
        );
        assert_eq!(first.loop_area_memo.borrow().len(), 1, "a hit adds nothing");
        assert!(Kernel::default().loop_area_memo.borrow().is_empty());
    }

    /// Builds an exact B-spline of degree `p` for `(o + t, o + y_scale * t^p)` on
    /// `[u[p], u[n]]` from the blossom of `t` and `t^p`, with uniform weight `w`.
    fn monomial_spline(p: usize, u: Vec<f64>, o: f64, y_scale: f64, w: f64) -> NurbsCurve {
        let n = u.len() - p - 1;
        let mut pw = Vec::with_capacity(4 * n);
        for i in 0..n {
            let mut sum = 0.0_f64;
            let mut prod = 1.0_f64;
            for m in 1..=p {
                let km = u[i + m];
                sum += km;
                prod *= km;
            }
            let x = o + sum / (p as f64);
            let y = o + y_scale * prod;
            pw.extend_from_slice(&[x * w, y * w, 0.0, w]);
        }
        NurbsCurve { p, n, u, pw }
    }

    /// Multi-span non-rational B-splines of degrees 2 (unclamped), 3 (dense 256-span,
    /// far from origin, and uniform non-unit weight), and 5 enclose their exact closed-form
    /// areas in one evaluation per span with zero subdivision.
    #[test]
    fn polynomial_splines_enclose_closed_form_areas_without_subdivision() {
        let k = Kernel::default();

        // Degree 2 unclamped: (t, t^2) on [0, 6], exact area with closing chord = 36.
        let quad = monomial_spline(2, vec![-2.0, -1.0, 0.0, 2.0, 4.0, 6.0, 7.0, 8.0], 0.0, 1.0, 1.0);
        let quad_chord = segment([6.0, 36.0], [0.0, 0.0]);
        match loop_area_sign(&k, &[(&quad, true), (&quad_chord, true)]).unwrap() {
            LoopAreaSign::Positive(a) => {
                assert!(holds(&a, 36.0), "{a:?}");
                assert_eq!(a.cells, 4, "3 quadratic spans + 1 chord, no subdivision");
            }
            other => panic!("{other:?}"),
        }

        // Degree 3 dense 256-span B-spline: (o + t, o + t^3) on [0, 3], exact area = 20.25.
        let spans = 256usize;
        let step = 3.0 / (spans as f64);
        let mut u3 = vec![0.0; 4];
        for i in 1..spans {
            u3.push(step * (i as f64));
        }
        u3.extend_from_slice(&[3.0; 4]);
        for (o, w) in [(0.0, 1.0), (1e5, 1.0), (0.0, 3.5)] {
            let cubic = monomial_spline(3, u3.clone(), o, 1.0, w);
            let chord = segment([o + 3.0, o + 27.0], [o, o]);
            match loop_area_sign(&k, &[(&cubic, true), (&chord, true)]).unwrap() {
                LoopAreaSign::Positive(a) => {
                    assert!(holds(&a, 20.25), "o={o}, w={w}: {a:?}");
                    assert_eq!(a.cells, spans + 1, "one exact evaluation per span");
                }
                other => panic!("o={o}, w={w}: {other:?}"),
            }
            match loop_area_sign(&k, &[(&chord, false), (&cubic, false)]).unwrap() {
                LoopAreaSign::Negative(a) => {
                    assert!(holds(&a, -20.25), "reversed o={o}, w={w}: {a:?}");
                    assert_eq!(a.cells, spans + 1);
                }
                other => panic!("reversed o={o}, w={w}: {other:?}"),
            }
        }

        // Degree 5 general Boehm path: (t, 3 t^5) on [0, 5], exact area = 15625.
        let u5 = vec![
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.5, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0,
        ];
        let quintic = monomial_spline(5, u5, 0.0, 3.0, 1.0);
        let chord5 = segment([5.0, 9375.0], [0.0, 0.0]);
        match loop_area_sign(&k, &[(&quintic, true), (&chord5, true)]).unwrap() {
            LoopAreaSign::Positive(a) => {
                assert!(holds(&a, 15_625.0), "{a:?}");
                assert_eq!(a.cells, 3, "2 quintic spans + 1 chord, no subdivision");
            }
            other => panic!("{other:?}"),
        }
    }

    /// A NaN in an interior control point of a cubic spline (finite endpoints) stays
    /// undecided immediately without burning the refinement budget.
    #[test]
    fn interior_nan_on_cubic_stays_undecided() {
        let k = Kernel::default();
        let mut cubic = monomial_spline(3, vec![0.0, 0.0, 0.0, 0.0, 3.0, 3.0, 3.0, 3.0], 0.0, 1.0, 1.0);
        cubic.pw[4] = f64::NAN;
        let chord = segment([3.0, 27.0], [0.0, 0.0]);
        match loop_area_sign(&k, &[(&cubic, true), (&chord, true)]).unwrap() {
            LoopAreaSign::Undecided(a) => assert!(a.cells <= 2, "{a:?}"),
            other => panic!("{other:?}"),
        }
    }

    /// A rational arc far from the origin decides tightly around its exact area `(pi - 2)`.
    #[test]
    fn far_rational_arc_decides_tightly() {
        let k = Kernel::default();
        let o = 1e5;
        let arc = quarter_arc(o, o, 2.0);
        let chord = segment([o, o + 2.0], [o + 2.0, o]);
        let exact = std::f64::consts::PI - 2.0;
        match loop_area_sign(&k, &[(&arc, true), (&chord, true)]).unwrap() {
            LoopAreaSign::Positive(a) => {
                assert!(holds(&a, exact), "{a:?} misses {exact}");
                assert!(a.cells < 20, "{a:?}");
            }
            other => panic!("{other:?}"),
        }
    }

    /// A lifted cubic B-spline with a non-point interval shift encloses the true shifted area.
    #[test]
    fn lifted_cubic_with_interval_shift_encloses_true_area() {
        let k = Kernel::default();
        let u3 = vec![0.0, 0.0, 0.0, 0.0, 1.5, 3.0, 3.0, 3.0, 3.0];
        let mut cubic = monomial_spline(3, u3, 0.0, 1.0, 1.0);
        // Shift curve left by 1.0 in x, then lift back by an interval holding 1.0.
        for i in 0..cubic.n {
            cubic.pw[4 * i] -= 1.0;
        }
        let chord = segment([3.0, 27.0], [0.0, 0.0]);
        let o = Ivl::from(0.0);
        let shifts = [(Ivl::new(0.99, 1.01), o), (o, o)];
        match lifted_loop_area_sign(&k, &[(&cubic, true), (&chord, true)], &shifts).unwrap() {
            LoopAreaSign::Positive(a) => assert!(holds(&a, 20.25), "{a:?}"),
            other => panic!("{other:?}"),
        }
    }
}
