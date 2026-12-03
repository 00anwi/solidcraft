//! The chord tolerance over a face's finished triangulation, whatever layout made it. A grid
//! divides each parameter direction within the tolerance, but on a doubly curved surface the
//! two sags add up in the middle of a cell, along its diagonal; a patch blended from its sides
//! has no lines along the surface's own directions at all. Every triangle is checked against
//! the surface (at its centroid and at the middle of each side inside the face) and the sides
//! that leave it are split in two, both triangles on them together, so the face stays
//! conforming. Sides on the face's boundary are never split: they are the edges' own nodes,
//! which the neighbouring face shares.

use std::cmp::Ordering;
use std::collections::hash_map::Entry;

use crate::hash::{BitsMap, BitsSet};
use crate::vec::VecExt as _;

use solidcore::Vec3;
use solidcore::math::det;

use super::fast_eval::FastSurface;
use super::rot3;

/// Sentinel in [`EdgeMap`] for an empty second triangle slot.
const EMPTY_TRI: u32 = u32::MAX;
/// Sentinel in [`EdgeMap`] when an edge has more than two triangles (stored in `overflow`).
const OVERFLOW_TRI: u32 = u32::MAX - 1;

/// Allocation-free edge-to-triangles map for manifold (1- or 2-triangle) edges, spilling only
/// edges with 3+ incident triangles to `overflow`.
struct EdgeMap {
    map: BitsMap<u64, [u32; 2]>,
    overflow: BitsMap<u64, Vec<u32>>,
}

/// Triangles removed from an edge when splitting it, inline for 0..=2 triangles.
enum RemovedTris {
    Inline([u32; 2], usize),
    Many(Vec<u32>),
}

impl RemovedTris {
    fn as_slice(&self) -> &[u32] {
        match self {
            Self::Inline(buf, len) => buf.get(..*len).unwrap_or(&[]),
            Self::Many(v) => v.as_slice(),
        }
    }
}

impl EdgeMap {
    fn with_capacity(cap: usize) -> Self {
        Self {
            map: BitsMap::with_capacity_and_hasher(cap, std::hash::BuildHasherDefault::default()),
            overflow: BitsMap::default(),
        }
    }

    fn from_tris(tris: &[[u32; 3]]) -> Self {
        let mut sides = Self::with_capacity(tris.len().saturating_add(tris.len() >> 1).saturating_add(16));
        for (ti, t) in tris.iter().enumerate() {
            let ti = ti as u32;
            sides.push(edge_key(t[0], t[1]), ti);
            sides.push(edge_key(t[1], t[2]), ti);
            sides.push(edge_key(t[2], t[0]), ti);
        }
        sides
    }

    #[inline]
    fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    fn contains_key(&self, e: u64) -> bool {
        self.map.contains_key(&e)
    }

    #[inline]
    fn push(&mut self, e: u64, ti: u32) {
        match self.map.entry(e) {
            Entry::Vacant(v) => {
                if ti < OVERFLOW_TRI {
                    v.insert([ti, EMPTY_TRI]);
                } else {
                    v.insert([OVERFLOW_TRI, OVERFLOW_TRI]);
                    self.overflow.entry(e).or_default().push(ti);
                }
            }
            Entry::Occupied(mut o) => {
                let slot = o.get_mut();
                if slot[1] == EMPTY_TRI && ti < OVERFLOW_TRI {
                    slot[1] = ti;
                } else if slot[0] == OVERFLOW_TRI {
                    self.overflow.entry(e).or_default().push(ti);
                } else {
                    let mut ts = Vec::with_capacity(3);
                    ts.push(slot[0]);
                    if slot[1] != EMPTY_TRI {
                        ts.push(slot[1]);
                    }
                    ts.push(ti);
                    *slot = [OVERFLOW_TRI, OVERFLOW_TRI];
                    self.overflow.insert(e, ts);
                }
            }
        }
    }

    #[inline]
    fn insert_two(&mut self, e: u64, t1: u32, t2: u32) {
        if t1 < OVERFLOW_TRI && t2 < OVERFLOW_TRI {
            self.map.insert(e, [t1, t2]);
        } else {
            self.map.insert(e, [OVERFLOW_TRI, OVERFLOW_TRI]);
            self.overflow.insert(e, vec![t1, t2]);
        }
    }

    #[inline]
    fn two(&self, e: u64) -> Option<[u32; 2]> {
        let &[a, b] = self.map.get(&e)?;
        if a != OVERFLOW_TRI {
            (b != EMPTY_TRI).then_some([a, b])
        } else if let Some(ts) = self.overflow.get(&e)
            && let &[x, y] = ts.as_slice()
        {
            Some([x, y])
        } else {
            None
        }
    }

    #[inline]
    fn has_two(&self, e: u64) -> bool {
        self.two(e).is_some()
    }

    #[inline]
    fn remove(&mut self, e: u64) {
        if let Some([a, _]) = self.map.remove(&e)
            && a == OVERFLOW_TRI
        {
            self.overflow.remove(&e);
        }
    }

    fn remove_all(&mut self, e: u64) -> RemovedTris {
        let Some([a, b]) = self.map.remove(&e) else {
            return RemovedTris::Inline([0, 0], 0);
        };
        if a == OVERFLOW_TRI {
            RemovedTris::Many(self.overflow.remove(&e).unwrap_or_default())
        } else if b == EMPTY_TRI {
            RemovedTris::Inline([a, 0], 1)
        } else {
            RemovedTris::Inline([a, b], 2)
        }
    }

    #[inline]
    fn retag(&mut self, e: u64, from: u32, to: u32) {
        let Some(slot) = self.map.get_mut(&e) else { return };
        if slot[0] == OVERFLOW_TRI {
            if let Some(ts) = self.overflow.get_mut(&e) {
                for t in ts.iter_mut() {
                    if *t == from {
                        *t = to;
                    }
                }
            }
            return;
        }
        if to < OVERFLOW_TRI {
            if slot[0] == from {
                slot[0] = to;
            }
            if slot[1] == from {
                slot[1] = to;
            }
        } else {
            let mut ts = Vec::with_capacity(2);
            ts.push(if slot[0] == from { to } else { slot[0] });
            if slot[1] != EMPTY_TRI {
                ts.push(if slot[1] == from { to } else { slot[1] });
            }
            *slot = [OVERFLOW_TRI, OVERFLOW_TRI];
            self.overflow.insert(e, ts);
        }
    }

    /// Sort every 2-triangle pair into ascending triangle-index order (matching a fresh scan of
    /// `0..tris.len()`) and return all interior edges sorted ascending.
    fn normalize_and_collect_interior(&mut self) -> Vec<u64> {
        let mut queue = Vec::with_capacity(self.map.len());
        for (&e, slot) in self.map.iter_mut() {
            if slot[0] != OVERFLOW_TRI {
                if slot[1] != EMPTY_TRI {
                    if slot[0] > slot[1] {
                        slot.swap(0, 1);
                    }
                    queue.push(e);
                }
            } else if let Some(ts) = self.overflow.get_mut(&e) {
                ts.sort_unstable();
                if ts.len() == 2 {
                    queue.push(e);
                }
            }
        }
        queue.sort_unstable();
        queue
    }
}

/// Per-vertex cache of [`Poles::at`]: `0` = uncached, otherwise `1 | (u_pole << 1) | (v_pole << 2)`.
struct PoleCache {
    flags: Vec<u8>,
}

impl PoleCache {
    fn new(len: usize) -> Self {
        Self { flags: vec![0; len] }
    }

    #[inline]
    fn flags_of(&mut self, poles: &Poles, i: u32, q: [f64; 2]) -> u8 {
        let idx = i as usize;
        if let Some(&f) = self.flags.get(idx)
            && f != 0
        {
            return f;
        }
        let [pu, pv] = poles.at(q);
        let encoded = 1 | (u8::from(pu) << 1) | (u8::from(pv) << 2);
        if idx >= self.flags.len() {
            self.flags.resize(idx + 1, 0);
        }
        if let Some(slot) = self.flags.get_mut(idx) {
            *slot = encoded;
        }
        encoded
    }

    #[inline]
    fn mean2(&mut self, poles: &Poles, a: u32, qa: [f64; 2], b: u32, qb: [f64; 2]) -> [f64; 2] {
        let fa = self.flags_of(poles, a, qa);
        let fb = self.flags_of(poles, b, qb);
        if (fa | fb) == 1 {
            return [((0.0 + qa[0]) + qb[0]) / 2.0, ((0.0 + qa[1]) + qb[1]) / 2.0];
        }
        mean_with_flags(&[(qa, fa), (qb, fb)])
    }

    #[inline]
    fn mean3(
        &mut self,
        poles: &Poles,
        a: u32,
        qa: [f64; 2],
        b: u32,
        qb: [f64; 2],
        c: u32,
        qc: [f64; 2],
    ) -> [f64; 2] {
        let fa = self.flags_of(poles, a, qa);
        let fb = self.flags_of(poles, b, qb);
        let fc = self.flags_of(poles, c, qc);
        if (fa | fb | fc) == 1 {
            return [
                (((0.0 + qa[0]) + qb[0]) + qc[0]) / 3.0,
                (((0.0 + qa[1]) + qb[1]) + qc[1]) / 3.0,
            ];
        }
        mean_with_flags(&[(qa, fa), (qb, fb), (qc, fc)])
    }
}

fn mean_with_flags(qs: &[([f64; 2], u8)]) -> [f64; 2] {
    let mut free_sum = [0.0; 2];
    let mut free_cnt = [0usize; 2];
    let mut all_sum = [0.0; 2];
    for &(q, f) in qs {
        let flags = [(f & 2) != 0, (f & 4) != 0];
        for (((all, sum), cnt), (x, pole)) in all_sum
            .iter_mut()
            .zip(&mut free_sum)
            .zip(&mut free_cnt)
            .zip(q.into_iter().zip(flags))
        {
            *all += x;
            if !pole {
                *sum += x;
                *cnt += 1;
            }
        }
    }
    let n = qs.len().max(1) as f64;
    [
        if free_cnt[0] > 0 { free_sum[0] / free_cnt[0] as f64 } else { all_sum[0] / n },
        if free_cnt[1] > 0 { free_sum[1] / free_cnt[1] as f64 } else { all_sum[1] / n },
    ]
}

pub(crate) struct Refinement {
    pub(crate) capped: bool,
    pos: Vec<Vec3>,
    displaced: Vec<bool>,
    sides: Option<EdgeMap>,
    pole_flags: Vec<u8>,
}

impl Refinement {
    /// Flip interior edges reusing the 3D positions, edge map, and pole flags built by [`refine`].
    pub(crate) fn flip(&mut self, s: &super::poles::Face, tol: f64, poles: &Poles, uv: &[[f64; 2]], tris: &mut [[u32; 3]]) {
        flip_impl(s, tol, poles, &self.pos, uv, tris, self.sides.take(), &mut self.pole_flags);
    }

    /// Whether actual samples on triangles affected by a displaced held node miss the chord
    /// tolerance. Only those triangles need probing before deciding to measure the whole mesh.
    pub(crate) fn boundary_has_residual(&self, s: &super::poles::Face, tol: f64, poles: &Poles, fixed: &[Vec3], uv: &[[f64; 2]], tris: &[[u32; 3]]) -> bool {
        if !self.displaced.contains(&true) {
            return false;
        }
        let mut fast = FastSurface::new(s);
        let mut pole_cache = PoleCache { flags: self.pole_flags.clone() };
        tris.iter().filter(|t| t.iter().any(|&i| self.displaced.get(i as usize) == Some(&true))).any(|t| {
            triangle_sag_direct(&mut fast, poles, &mut pole_cache, fixed, uv, t).into_iter().any(|d| d.is_none_or(|d| d > tol))
        })
    }
}

/// Limits for the final refinement pass.
pub(crate) struct RefineLimits {
    pub(crate) points: usize,
    /// The mesh export path must keep distinct chart edges distinct when it welds the seam.
    pub(crate) seam_periods: [Option<f64>; 2],
}

#[inline]
fn at_fast(fast: &mut FastSurface<'_>, q: [f64; 2]) -> Vec3 {
    fast.derivs(q[0], q[1]).map_or(Vec3::ZERO, |d| d.0)
}

#[inline]
fn point_fast(fast: &mut FastSurface<'_>, q: [f64; 2]) -> Option<Vec3> {
    fast.derivs(q[0], q[1]).map(|(p, _, _)| p).filter(|p| p.is_finite())
}

#[inline]
fn off_fast(fast: &mut FastSurface<'_>, q: [f64; 2], c: Vec3) -> f64 {
    match fast.derivs(q[0], q[1]) {
        Some((p, su, sv)) => su.cross(sv).normalized().map_or_else(|| p.dist(c), |n| (p - c).dot(n).abs()),
        None => Vec3::ZERO.dist(c),
    }
}

/// Split triangles whose curvature takes them farther than `tol` from the surface, adding
/// at most the point limit. For the curvature comparison use the surface point at each corner's
/// parameters where it evaluates. Held positions still determine side lengths and shape.
pub(crate) fn refine(s: &super::poles::Face, tol: f64, poles: &Poles, fixed: &[Vec3], uv: &mut Vec<[f64; 2]>, tris: &mut Vec<[u32; 3]>, limits: RefineLimits) -> Refinement {
    let mut fast = FastSurface::new(s);
    if !(tol.is_finite() && tol > 0.0) || tris.is_empty() {
        let pos = uv.iter().enumerate().map(|(i, q)| fixed.get(i).copied().unwrap_or_else(|| at_fast(&mut fast, *q))).collect();
        return Refinement { capped: false, pos, displaced: Vec::new(), sides: None, pole_flags: Vec::new() };
    }
    let mut displaced = Vec::with_capacity(fixed.len());
    let surface_boundary: Vec<Vec3> = uv.iter().zip(fixed).map(|(&q, &held)| {
        // A changed chart or a degenerate node need not evaluate here. Its held position
        // still gives the existing comparison and the mesh is not refused for this probe.
        let point = point_fast(&mut fast, q).unwrap_or(held);
        displaced.push(point != held);
        point
    }).collect();
    let surface_corner = |i: u32, actual| surface_boundary.get(i as usize).copied().unwrap_or(actual);
    let mut pos: Vec<Vec3> = uv.iter().enumerate().map(|(i, q)| fixed.get(i).copied().unwrap_or_else(|| at_fast(&mut fast, *q))).collect();
    // No side is split below this length: a surface whose parameters bend sharply (at a pole) is
    // not chased to the last bit.
    let shortest = tol * 1e-3;
    let mut sides = EdgeMap::from_tris(tris);
    let mut sag_of: BitsMap<u64, f64> = BitsMap::with_capacity_and_hasher(sides.len(), std::hash::BuildHasherDefault::default());
    let mut pole_cache = PoleCache::new(uv.len());
    let limit = uv.len().saturating_add(limits.points);
    for edge in overlapping_seam_edges(uv, fixed, &sides, poles, limits.seam_periods) {
        let (ea, eb) = edge_ends(edge);
        let Some((a, b)) = uv.get(ea as usize).zip(uv.get(eb as usize)) else { continue };
        // Sample the midpoint of this lift in the chart. The short route around the seam
        // can have the same endpoints, so the straight 3D chord does not choose the route.
        let middle = [a[0].midpoint(b[0]), a[1].midpoint(b[1])];
        let Some(point) = point_fast(&mut fast, middle) else { continue };
        let Ok(vertex) = u32::try_from(uv.len()) else {
            return Refinement { capped: true, pos, displaced, sides: Some(sides), pole_flags: pole_cache.flags };
        };
        if uv.len() >= limit {
            return Refinement { capped: true, pos, displaced, sides: Some(sides), pole_flags: pole_cache.flags };
        }
        uv.push(middle);
        pos.push(point);
        split_side(tris, &mut sides, edge, vertex, None);
    }
    let cos_150 = det::cos(150.0_f64.to_radians());
    let cos_90 = det::cos(90.0_f64.to_radians());
    let mut queue: Vec<u32> = (0..tris.len() as u32).rev().collect();
    while let Some(ti) = queue.pop() {
        if uv.len() >= limit {
            return Refinement { capped: true, pos, displaced, sides: Some(sides), pole_flags: pole_cache.flags };
        }
        let Some(&t) = tris.get(ti as usize) else { continue };
        let (Some(pa), Some(pb), Some(pc), Some(qa), Some(qb), Some(qc)) = (
            pos.get(t[0] as usize).copied(),
            pos.get(t[1] as usize).copied(),
            pos.get(t[2] as usize).copied(),
            uv.get(t[0] as usize).copied(),
            uv.get(t[1] as usize).copied(),
            uv.get(t[2] as usize).copied(),
        ) else {
            continue;
        };
        // Sides inside the face (two triangles on them), long enough to split, with their sag.
        // Track the worst side directly (matching `Iterator::max_by`: ties pick the later side).
        let mut worst: Option<(f64, u64)> = None;
        for (a, b, xa, xb, ua, ub) in [
            (t[0], t[1], pa, pb, qa, qb),
            (t[1], t[2], pb, pc, qb, qc),
            (t[2], t[0], pc, pa, qc, qa),
        ] {
            let e = edge_key(a, b);
            if !sides.has_two(e) {
                continue;
            }
            let len = xa.dist(xb);
            if len <= shortest {
                continue;
            }
            let sag = match sag_of.entry(e) {
                Entry::Occupied(o) => *o.get(),
                Entry::Vacant(v) => {
                    let mid = pole_cache.mean2(poles, a, ua, b, ub);
                    let val = off_fast(&mut fast, mid, (surface_corner(a, xa) + surface_corner(b, xb)) * 0.5);
                    *v.insert(val)
                }
            };
            if worst.is_none_or(|(ws, _)| ws.total_cmp(&sag) != Ordering::Greater) {
                worst = Some((sag, e));
            }
        }
        // The surface's departure from a flat triangle is about quadratic over it: at the
        // centroid it is 4/9 of the sum of the sags at the sides' middles, which splitting a side
        // inside the face divides by four. A triangle whose middle is off splits its side inside
        // the face that sags most, while that side still contributes; what is left comes from
        // its boundary sides, which the edges' own sampling keeps within the tolerance.
        let split = match worst {
            Some((sag, e)) if sag > tol => e,
            Some((sag, e)) if sag > 0.25 * tol => {
                let [a, b, c] = t;
                let centroid = pole_cache.mean3(poles, a, qa, b, qb, c, qc);
                let center = (surface_corner(a, pa) + surface_corner(b, pb) + surface_corner(c, pc)) * (1.0 / 3.0);
                if off_fast(&mut fast, centroid, center) > tol {
                    e
                } else {
                    continue;
                }
            }
            _ => continue,
        };
        // Splitting a triangle's shorter side leaves a child with its long side and a wider
        // angle, and where the long side's middle lies on the surface (a section with an
        // inflection) the children flatten toward it without end. So a triangle flattened onto its
        // longest side (its widest angle past 150 degrees) splits that side, and a split never
        // goes across an obtuse triangle's shorter side: that triangle's longest side is split
        // first, and so on along the path (Rivara's longest-edge propagation, its lengths growing,
        // so it ends). Only sides inside the face are split.
        let mut split = flat_long_side(&t, &pos, &sides, shortest, cos_150).unwrap_or(split);
        let mut from = ti;
        while let Some(across) = sides.two(split).and_then(|[x, y]| if x != from { Some(x) } else if y != from { Some(y) } else { None }) {
            match tris.get(across as usize).and_then(|o| flat_long_side(o, &pos, &sides, shortest, cos_90)) {
                Some(long) if long != split => (split, from) = (long, across),
                _ => break,
            }
        }
        // The triangle is looked at again when the split was another's, on its way.
        if from != ti {
            queue.push(ti);
        }
        let (sa, sb) = edge_ends(split);
        let (Some(&ua), Some(&ub)) = (uv.get(sa as usize), uv.get(sb as usize)) else { continue };
        let m = pole_cache.mean2(poles, sa, ua, sb, ub);
        let mi = uv.len() as u32;
        uv.push(m);
        pos.push(at_fast(&mut fast, m));
        sag_of.remove(&split);
        split_side(tris, &mut sides, split, mi, Some(&mut queue));
    }
    Refinement { capped: false, pos, displaced, sides: Some(sides), pole_flags: pole_cache.flags }
}

/// Chart edges that become an interior edge with extra triangle uses when the seam is welded.
fn overlapping_seam_edges(
    uv: &[[f64; 2]],
    fixed: &[Vec3],
    sides: &EdgeMap,
    poles: &Poles<'_>,
    periods: [Option<f64>; 2],
) -> Vec<u64> {
    if periods.iter().all(Option::is_none) {
        return Vec::new();
    }
    let mut by_point = BitsMap::default();
    let mut copies = BitsMap::default();
    let mut shared = BitsSet::default();
    let span = |a: [f64; 2], b: [f64; 2]| {
        [(a[0] - b[0]).abs(), (a[1] - b[1]).abs()]
    };
    let same_seam = |a: [f64; 2], b: [f64; 2]| {
        let turns = span(a, b).into_iter().zip(periods).map(|(delta, period)| match period {
            Some(period) => (delta / period, true),
            None => (delta, false),
        });
        let mut wrapped = false;
        for (axis, (gap, periodic)) in turns.enumerate() {
            if gap <= 1e-7 {
                continue;
            }
            if !periodic || (gap - gap.round()).abs() > 1e-7
                || poles.at(a).get(axis) != Some(&false) || poles.at(b).get(axis) != Some(&false)
            {
                return false;
            }
            wrapped = true;
        }
        wrapped
    };
    for (i, (&p, &q)) in fixed.iter().zip(uv).enumerate() {
        let Ok(i) = u32::try_from(i) else { break };
        let point = [p.x, p.y, p.z].map(|x| (x + 0.0).to_bits());
        let (first, at) = *by_point.entry(point).or_insert((i, q));
        if i != first && same_seam(q, at) {
            copies.insert(i, first);
            shared.insert(first);
        }
    }
    if shared.is_empty() {
        return Vec::new();
    }
    let mut by_ends = std::collections::BTreeMap::<u64, (bool, Vec<(u32, u32)>)>::new();
    for &e in sides.map.keys() {
        let (a, b) = edge_ends(e);
        let (pa, pb) = (copies.get(&a).copied().unwrap_or(a), copies.get(&b).copied().unwrap_or(b));
        if pa == pb || !(shared.contains(&pa) || shared.contains(&pb)) {
            continue;
        }
        let (boundary, interior) = by_ends.entry(edge_key(pa, pb)).or_default();
        if sides.has_two(e) {
            interior.push((a, b));
        } else {
            *boundary = true;
        }
    }
    let turns = |(a, b): (u32, u32)| {
        uv.get(a as usize).zip(uv.get(b as usize)).map_or(0.0, |(&a, &b)| {
            span(a, b).into_iter().zip(periods).filter_map(|(delta, period)| Some(delta / period?)).sum::<f64>()
        })
    };
    let mut split = Vec::new();
    for (boundary, mut inner) in by_ends.into_values() {
        // Leave boundary edges shared by their neighbouring face or the other seam copy.
        // When all lifts are interior, keep the shortest lift and split the others.
        let keep = usize::from(!boundary);
        if inner.len() > keep {
            inner.sort_unstable_by(|&a, &b| turns(a).total_cmp(&turns(b)).then_with(|| a.cmp(&b)));
            split.extend(inner.into_iter().skip(keep).map(|(a, b)| edge_key(a, b)));
        }
    }
    split
}

/// The farthest the finished triangles lie from the surface (mm) at their middles and their
/// sides' middles, along the surface normal there, using the held boundary positions. Also
/// counts how many of those middles could not be measured (a shared side counts twice).
pub(crate) fn worst(s: &super::poles::Face, poles: &Poles, fixed: &[Vec3], uv: &[[f64; 2]], tris: &[[u32; 3]]) -> (f64, usize) {
    let mut fast = FastSurface::new(s);
    let mut pole_cache = PoleCache::new(uv.len());
    let pos: Vec<Option<Vec3>> = uv.iter().enumerate().map(|(i, q)| fixed.get(i).copied().or_else(|| point_fast(&mut fast, *q))).collect();
    let (mut worst, mut unmeasured) = (0.0f64, 0usize);
    for t in tris {
        for d in triangle_sag_pos(&mut fast, poles, &mut pole_cache, &pos, uv, t) {
            match d {
                Some(d) => worst = worst.max(d),
                None => unmeasured += 1,
            }
        }
    }
    (worst, unmeasured)
}

fn triangle_sag_direct(
    fast: &mut FastSurface<'_>,
    poles: &Poles,
    pole_cache: &mut PoleCache,
    fixed: &[Vec3],
    uv: &[[f64; 2]],
    t: &[u32; 3],
) -> [Option<f64>; 4] {
    let [i0, i1, i2] = *t;
    let (Some(&qa), Some(&qb), Some(&qc)) = (uv.get(i0 as usize), uv.get(i1 as usize), uv.get(i2 as usize)) else {
        return [None; 4];
    };
    let Some(a) = fixed.get(i0 as usize).copied().or_else(|| point_fast(fast, qa)) else { return [None; 4] };
    let Some(b) = fixed.get(i1 as usize).copied().or_else(|| point_fast(fast, qb)) else { return [None; 4] };
    let Some(c) = fixed.get(i2 as usize).copied().or_else(|| point_fast(fast, qc)) else { return [None; 4] };
    triangle_sag_eval(fast, poles, pole_cache, (i0, a, qa), (i1, b, qb), (i2, c, qc))
}

fn triangle_sag_pos(
    fast: &mut FastSurface<'_>,
    poles: &Poles,
    pole_cache: &mut PoleCache,
    pos: &[Option<Vec3>],
    uv: &[[f64; 2]],
    t: &[u32; 3],
) -> [Option<f64>; 4] {
    let [i0, i1, i2] = *t;
    let (Some(a), Some(b), Some(c), Some(&qa), Some(&qb), Some(&qc)) = (
        pos.get(i0 as usize).copied().flatten(),
        pos.get(i1 as usize).copied().flatten(),
        pos.get(i2 as usize).copied().flatten(),
        uv.get(i0 as usize),
        uv.get(i1 as usize),
        uv.get(i2 as usize),
    ) else {
        return [None; 4];
    };
    triangle_sag_eval(fast, poles, pole_cache, (i0, a, qa), (i1, b, qb), (i2, c, qc))
}

fn triangle_sag_eval(
    fast: &mut FastSurface<'_>,
    poles: &Poles,
    pole_cache: &mut PoleCache,
    (ia, a, qa): (u32, Vec3, [f64; 2]),
    (ib, b, qb): (u32, Vec3, [f64; 2]),
    (ic, c, qc): (u32, Vec3, [f64; 2]),
) -> [Option<f64>; 4] {
    let mut off = |q: [f64; 2], x: Vec3| {
        let (p, su, sv) = fast.derivs(q[0], q[1])?;
        let d = su.cross(sv).normalized().map_or_else(|| p.dist(x), |n| (p - x).dot(n).abs());
        d.is_finite().then_some(d)
    };
    let m0 = pole_cache.mean3(poles, ia, qa, ib, qb, ic, qc);
    let m1 = pole_cache.mean2(poles, ia, qa, ib, qb);
    let m2 = pole_cache.mean2(poles, ib, qb, ic, qc);
    let m3 = pole_cache.mean2(poles, ic, qc, ia, qa);
    [
        off(m0, (a + b + c) * (1.0 / 3.0)),
        off(m1, (a + b) * 0.5),
        off(m2, (b + c) * 0.5),
        off(m3, (c + a) * 0.5),
    ]
}

/// Which parameter directions the surface is collapsed along at each node of a face's
/// triangulation (within `reach`): a property of the node's parameters, so it is asked once per
/// node however many triangles, sides and rounds of refinement and flipping look at it. Ported
/// from #13559, which did the same for solidcore-tess's own planner; the question itself is the
/// kernel's classifier's, asked once per iso-line ([`super::poles::Face::pole`]).
pub(crate) struct Poles<'a> {
    s: &'a super::poles::Face,
    reach: f64,
    /// The answers so far, by the node's parameters bit for bit.
    flags: std::cell::RefCell<BitsMap<[u64; 2], [bool; 2]>>,
    /// Pole questions asked of the surface, for the tests.
    #[cfg(test)]
    pub(crate) asked: std::cell::Cell<usize>,
}

impl<'a> Poles<'a> {
    /// The poles of `s`, a node within `reach` mm of one taken as one.
    pub(crate) fn new(s: &'a super::poles::Face, reach: f64) -> Self {
        Poles { s, reach, flags: std::cell::RefCell::new(BitsMap::default()), #[cfg(test)] asked: std::cell::Cell::new(0) }
    }

    /// Whether each direction is collapsed at the node of parameters `q`.
    fn at(&self, q: [f64; 2]) -> [bool; 2] {
        let key = [q[0].to_bits(), q[1].to_bits()];
        if let Some(f) = self.flags.borrow().get(&key) {
            return *f;
        }
        #[cfg(test)]
        self.asked.set(self.asked.get() + 2);
        let f = [0, 1].map(|d| self.s.pole(q, d, self.reach));
        self.flags.borrow_mut().insert(key, f);
        f
    }
}

/// The longest side of triangle `t` when the angle opposite it is past the angle whose cosine is
/// `cos_limit` and the side lies inside the face (two triangles on it) and is long enough to split.
fn flat_long_side(t: &[u32; 3], pos: &[Vec3], sides: &EdgeMap, shortest: f64, cos_limit: f64) -> Option<u64> {
    let [t0, t1, t2] = *t;
    let (Some(&p0), Some(&p1), Some(&p2)) = (pos.get(t0 as usize), pos.get(t1 as usize), pos.get(t2 as usize)) else {
        return None;
    };
    let lengths = [p0.dist(p1), p1.dist(p2), p2.dist(p0)];
    let k = lengths.iter().enumerate().max_by(|i, j| i.1.total_cmp(j.1))?.0;
    let [l, a, b] = rot3(lengths, k);
    if !(l > shortest && a > 0.0 && b > 0.0 && (a * a + b * b - l * l) / (2.0 * a * b) < cos_limit) {
        return None;
    }
    let [ta, tb, _] = rot3(*t, k);
    let side = edge_key(ta, tb);
    sides.has_two(side).then_some(side)
}

#[inline]
fn edge_key(a: u32, b: u32) -> u64 {
    let (lo, hi) = if a <= b { (a, b) } else { (b, a) };
    (u64::from(lo) << 32) | u64::from(hi)
}

#[inline]
fn edge_ends(e: u64) -> (u32, u32) {
    ((e >> 32) as u32, e as u32)
}

/// Split side `e` at the new point `m`: each triangle on it becomes two, in its own winding.
/// Appends touched triangles (old and new) directly to `queue` when provided.
fn split_side(tris: &mut Vec<[u32; 3]>, sides: &mut EdgeMap, e: u64, m: u32, mut queue: Option<&mut Vec<u32>>) {
    let on = sides.remove_all(e);
    for &ti in on.as_slice() {
        let Some(&t) = tris.get(ti as usize) else { continue };
        // Turn the triangle so the side comes first, as it winds: [a, b, c].
        let [a, b, c] = if edge_key(t[0], t[1]) == e {
            t
        } else if edge_key(t[1], t[2]) == e {
            [t[1], t[2], t[0]]
        } else if edge_key(t[2], t[0]) == e {
            [t[2], t[0], t[1]]
        } else {
            continue;
        };
        let new = tris.len() as u32;
        if let Some(slot) = tris.get_mut(ti as usize) {
            *slot = [a, m, c];
        }
        tris.push([m, b, c]);
        sides.retag(edge_key(b, c), ti, new);
        sides.push(edge_key(a, m), ti);
        sides.push(edge_key(m, b), new);
        let mc = edge_key(m, c);
        sides.push(mc, ti);
        sides.push(mc, new);
        if let Some(q) = queue.as_deref_mut() {
            q.push(ti);
            q.push(new);
        }
    }
}

/// The sharpest corner (radians) a flip may make.
const MIN_FLIP_ANGLE: f64 = 1e-3;
/// Safe lower cosine bound for [`MIN_FLIP_ANGLE`]: `acos(0.999999) ≈ 1.414e-3 > 1e-3`.
/// Any dot product `<= COS_MIN_FLIP_LO` is guaranteed to have angle `> MIN_FLIP_ANGLE`.
const COS_MIN_FLIP_LO: f64 = 0.999_999;

/// Centroid surface evaluation computed once per triangle: facet normal deviation cosine (and
/// lazily computed angle), alignment with surface normal (for upright check), and normal sag at
/// the centroid.
#[derive(Clone, Copy)]
struct TriMetrics {
    cos_dev: f64,
    dev: f64,
    dot_n: Option<f64>,
    off: f64,
}

impl TriMetrics {
    #[inline]
    fn dev_value(&mut self) -> f64 {
        if self.dev.is_nan() {
            self.dev = if self.cos_dev == 1.0 { 0.0 } else { det::acos(self.cos_dev) };
        }
        self.dev
    }
}

#[inline]
fn area_uv(uv: &[[f64; 2]], t: [u32; 3]) -> f64 {
    match (uv.get(t[0] as usize), uv.get(t[1] as usize), uv.get(t[2] as usize)) {
        (Some(&a), Some(&b), Some(&c)) => (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]),
        _ => 0.0,
    }
}

#[inline]
fn corner_sharp(u: Vec3, v: Vec3) -> bool {
    let d = u.dot(v).clamp(-1.0, 1.0);
    d > COS_MIN_FLIP_LO && det::acos(d) < MIN_FLIP_ANGLE
}

/// Whether either `n1 = [a, d, c]` or `n2 = [d, b, c]` has a corner sharper than [`MIN_FLIP_ANGLE`].
#[inline]
fn pair_has_sharp_angle(pa: Vec3, pb: Vec3, pc: Vec3, pd: Vec3) -> bool {
    let (Some(ad), Some(dc), Some(ca), Some(db), Some(bc)) = (
        (pd - pa).normalized(),
        (pc - pd).normalized(),
        (pa - pc).normalized(),
        (pb - pd).normalized(),
        (pc - pb).normalized(),
    ) else {
        return true;
    };
    corner_sharp(ad, -ca)
        || corner_sharp(dc, -ad)
        || corner_sharp(ca, -dc)
        || corner_sharp(db, dc)
        || corner_sharp(bc, -db)
        || corner_sharp(-dc, -bc)
}

#[inline]
fn metrics_fast(
    fast: &mut FastSurface<'_>,
    poles: &Poles,
    pole_cache: &mut PoleCache,
    pos: &[Vec3],
    uv: &[[f64; 2]],
    t: [u32; 3],
) -> TriMetrics {
    let (Some(&a), Some(&b), Some(&c), Some(&qa), Some(&qb), Some(&qc)) = (
        pos.get(t[0] as usize),
        pos.get(t[1] as usize),
        pos.get(t[2] as usize),
        uv.get(t[0] as usize),
        uv.get(t[1] as usize),
        uv.get(t[2] as usize),
    ) else {
        return TriMetrics { cos_dev: 1.0, dev: 0.0, dot_n: Some(0.0), off: f64::INFINITY };
    };
    let m = pole_cache.mean3(poles, t[0], qa, t[1], qb, t[2], qc);
    let cross_f = (b - a).cross(c - a);
    let center = (a + b + c) * (1.0 / 3.0);
    match fast.derivs(m[0], m[1]) {
        Some((x, su, sv)) => {
            let sn = su.cross(sv);
            let dot_n = Some(cross_f.dot(sn));
            match sn.normalized() {
                Some(n) => {
                    let (cos_dev, dev) = match cross_f.normalized() {
                        Some(f) => {
                            let c_dev = f.dot(n).abs().clamp(0.0, 1.0);
                            (c_dev, if c_dev == 1.0 { 0.0 } else { f64::NAN })
                        }
                        None => (1.0, 0.0),
                    };
                    TriMetrics { cos_dev, dev, dot_n, off: (x - center).dot(n).abs() }
                }
                None => TriMetrics { cos_dev: 1.0, dev: 0.0, dot_n, off: x.dist(center) },
            }
        }
        None => TriMetrics { cos_dev: 1.0, dev: 0.0, dot_n: None, off: Vec3::ZERO.dist(center) },
    }
}

/// Flip the sides inside a face's triangulation (as [`refine`] takes it) where the two triangles
/// on a side lie closer along the surface the other way: their facets turn less from the surface
/// normal. A layout can leave
/// slivers standing on their long side across the surface (their corners on it, their plane across
/// it), which count several times the area under them and which no split repairs; the flip lays
/// them down. A side is flipped only when both new triangles keep the orientation of the old ones
/// in (u, v) and against the surface normal (nothing folds), and the new side and the new
/// triangles' middles stay within `tol` of the surface, or no farther than the old side's middle.
/// Sides with one triangle (the face's boundary) are never flipped.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn flip(s: &super::poles::Face, tol: f64, poles: &Poles, fixed: &[Vec3], uv: &[[f64; 2]], tris: &mut [[u32; 3]]) {
    if !(tol.is_finite() && tol > 0.0) || tris.len() < 2 {
        return;
    }
    let mut fast = FastSurface::new(s);
    let pos: Vec<Vec3> = uv
        .iter()
        .enumerate()
        .map(|(i, q)| fixed.get(i).copied().unwrap_or_else(|| at_fast(&mut fast, *q)))
        .collect();
    flip_with_pos(s, tol, poles, &pos, uv, tris);
}

/// [`flip`] reusing the evaluated 3D vertex positions `pos` already computed by [`refine`].
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn flip_with_pos(s: &super::poles::Face, tol: f64, poles: &Poles, pos: &[Vec3], uv: &[[f64; 2]], tris: &mut [[u32; 3]]) {
    let mut pole_flags = Vec::new();
    flip_impl(s, tol, poles, pos, uv, tris, None, &mut pole_flags);
}

fn flip_impl(
    s: &super::poles::Face,
    tol: f64,
    poles: &Poles,
    pos: &[Vec3],
    uv: &[[f64; 2]],
    tris: &mut [[u32; 3]],
    reused_sides: Option<EdgeMap>,
    pole_flags: &mut Vec<u8>,
) {
    if !(tol.is_finite() && tol > 0.0) || tris.len() < 2 {
        return;
    }
    let mut fast = FastSurface::new(s);
    let mut pole_cache = PoleCache { flags: std::mem::take(pole_flags) };
    if pole_cache.flags.len() < uv.len() {
        pole_cache.flags.resize(uv.len(), 0);
    }
    let mut sides = reused_sides.unwrap_or_else(|| EdgeMap::from_tris(tris));
    let mut queue = sides.normalize_and_collect_interior();
    let mut budget = tris.len().saturating_mul(8);
    // Each triangle's centroid metrics, until it is flipped.
    let mut metrics_of: Vec<Option<TriMetrics>> = vec![None; tris.len()];
    let degree = 1f64.to_radians();
    // Safe upper cosine bound for `degree`: any `cos_dev >= cos_deg_hi` is guaranteed to have
    // `det::acos(cos_dev) < degree`, avoiding `acos` on smooth triangles.
    let cos_deg_hi = (det::cos(degree) + 1e-12).min(1.0);
    while let Some(e) = queue.pop() {
        if budget == 0 {
            break;
        }
        let Some([t1, t2]) = sides.two(e) else { continue };
        let (Some(&ta), Some(&tb)) = (tris.get(t1 as usize), tris.get(t2 as usize)) else { continue };
        // [a, b, c] on one side of a -> b, [b, a, d] on the other.
        let [a, b, c] = if edge_key(ta[0], ta[1]) == e {
            ta
        } else if edge_key(ta[1], ta[2]) == e {
            [ta[1], ta[2], ta[0]]
        } else if edge_key(ta[2], ta[0]) == e {
            [ta[2], ta[0], ta[1]]
        } else {
            continue;
        };
        let d = if tb[0] != a && tb[0] != b {
            tb[0]
        } else if tb[1] != a && tb[1] != b {
            tb[1]
        } else if tb[2] != a && tb[2] != b {
            tb[2]
        } else {
            continue;
        };
        if c == d {
            continue;
        }
        let (n1, n2) = ([a, d, c], [d, b, c]);
        let sign = area_uv(uv, ta).signum();
        if sign == 0.0 || area_uv(uv, tb).signum() != sign || area_uv(uv, n1) * sign <= 0.0 || area_uv(uv, n2) * sign <= 0.0 {
            continue;
        }
        let cd = edge_key(c, d);
        if sides.contains_key(cd) {
            continue;
        }
        // The pair the other way must lie closer along the surface (its facets turn less from
        // the surface normal), by more than a degree: a pair within a degree of the surface is
        // left as the layout made it.
        let mut ma = match metrics_of.get(t1 as usize).copied().flatten() {
            Some(m) => m,
            None => {
                let m = metrics_fast(&mut fast, poles, &mut pole_cache, pos, uv, ta);
                if let Some(slot) = metrics_of.get_mut(t1 as usize) {
                    *slot = Some(m);
                }
                m
            }
        };
        let mut mb = match metrics_of.get(t2 as usize).copied().flatten() {
            Some(m) => m,
            None => {
                let m = metrics_fast(&mut fast, poles, &mut pole_cache, pos, uv, tb);
                if let Some(slot) = metrics_of.get_mut(t2 as usize) {
                    *slot = Some(m);
                }
                m
            }
        };
        if ma.cos_dev >= cos_deg_hi && mb.cos_dev >= cos_deg_hi {
            continue;
        }
        let worse = if ma.cos_dev >= cos_deg_hi {
            let db = mb.dev_value();
            if let Some(slot) = metrics_of.get_mut(t2 as usize) {
                *slot = Some(mb);
            }
            if db < degree {
                continue;
            }
            db
        } else if mb.cos_dev >= cos_deg_hi {
            let da = ma.dev_value();
            if let Some(slot) = metrics_of.get_mut(t1 as usize) {
                *slot = Some(ma);
            }
            if da < degree {
                continue;
            }
            da
        } else {
            let da = ma.dev_value();
            let db = mb.dev_value();
            if let Some(slot) = metrics_of.get_mut(t1 as usize) {
                *slot = Some(ma);
            }
            if let Some(slot) = metrics_of.get_mut(t2 as usize) {
                *slot = Some(mb);
            }
            let w = da.max(db);
            if w < degree {
                continue;
            }
            w
        };
        let (Some(&pa), Some(&pb), Some(&pc), Some(&pd), Some(&qa), Some(&qb), Some(&qc), Some(&qd)) = (
            pos.get(a as usize),
            pos.get(b as usize),
            pos.get(c as usize),
            pos.get(d as usize),
            uv.get(a as usize),
            uv.get(b as usize),
            uv.get(c as usize),
            uv.get(d as usize),
        ) else {
            continue;
        };
        // Check 3D angle floor before evaluating candidate centroids on the surface.
        if pair_has_sharp_angle(pa, pb, pc, pd) {
            continue;
        }
        let limit_dev = worse - degree;
        let worse_cos = ma.cos_dev.min(mb.cos_dev);
        let mut m1 = metrics_fast(&mut fast, poles, &mut pole_cache, pos, uv, n1);
        if !m1.dot_n.is_none_or(|v| v * sign > 0.0) {
            continue;
        }
        if m1.cos_dev <= worse_cos || m1.dev_value() >= limit_dev {
            continue;
        }
        let mut m2 = metrics_fast(&mut fast, poles, &mut pole_cache, pos, uv, n2);
        if !m2.dot_n.is_none_or(|v| v * sign > 0.0) {
            continue;
        }
        if m2.cos_dev <= worse_cos || m2.dev_value() >= limit_dev {
            continue;
        }
        let base_allowed = tol.max(ma.off).max(mb.off);
        if m1.off <= base_allowed && m2.off <= base_allowed {
            let new_off = off_fast(&mut fast, pole_cache.mean2(poles, c, qc, d, qd), (pc + pd) * 0.5);
            if new_off > base_allowed {
                let old_off = off_fast(&mut fast, pole_cache.mean2(poles, a, qa, b, qb), (pa + pb) * 0.5);
                let allowed = tol.max(old_off).max(ma.off).max(mb.off);
                if new_off > allowed {
                    continue;
                }
            }
        } else {
            let old_off = off_fast(&mut fast, pole_cache.mean2(poles, a, qa, b, qb), (pa + pb) * 0.5);
            let allowed = tol.max(old_off).max(ma.off).max(mb.off);
            if m1.off > allowed || m2.off > allowed {
                continue;
            }
            let new_off = off_fast(&mut fast, pole_cache.mean2(poles, c, qc, d, qd), (pc + pd) * 0.5);
            if new_off > allowed {
                continue;
            }
        }
        budget -= 1;
        if let Some(slot) = metrics_of.get_mut(t1 as usize) {
            *slot = Some(m1);
        }
        if let Some(slot) = metrics_of.get_mut(t2 as usize) {
            *slot = Some(m2);
        }
        if let Some(slot) = tris.get_mut(t1 as usize) {
            *slot = n1;
        }
        if let Some(slot) = tris.get_mut(t2 as usize) {
            *slot = n2;
        }
        sides.remove(e);
        sides.insert_two(cd, t1, t2);
        // a-d moves from t2 to t1, b-c from t1 to t2.
        sides.retag(edge_key(a, d), t2, t1);
        sides.retag(edge_key(b, c), t1, t2);
        for next in [edge_key(a, d), edge_key(d, b), edge_key(b, c), edge_key(c, a)] {
            if sides.has_two(next) {
                queue.push(next);
            }
        }
    }
    *pole_flags = pole_cache.flags;
}

#[cfg(test)]
mod tests {
    use super::*;
    use solidcore::eval::plan::EvalSurface;

    /// Refining and flipping a coarse patch of a cylinder (every sag over the tolerance, so the
    /// nodes are looked at by many triangles, sides and rounds) asks the pole question once per
    /// node and direction, not once per look. Ported from #13559.
    #[test]
    fn the_pole_question_is_asked_once_per_node() {
        use solidcore::eval::plan::EvalCurve;
        let s = EvalSurface::Revolved {
            profile: EvalCurve { degree: 1, knots: vec![0.0, 0.0, 1.0, 1.0], ctrl: vec![[3.0, 0.0, 0.0, 1.0], [3.0, 0.0, 4.0, 1.0]] },
            origin: Vec3::ZERO,
            axis: Vec3::Z,
            transform: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            swap: false,
        };
        let n = 6u32;
        let mut uv: Vec<[f64; 2]> = Vec::new();
        for i in 0..=n {
            for j in 0..=n {
                uv.push([f64::from(i) / f64::from(n), 3.0 * f64::from(j) / f64::from(n)]);
            }
        }
        let mut tris: Vec<[u32; 3]> = Vec::new();
        for i in 0..n {
            for j in 0..n {
                let a = i * (n + 1) + j;
                let (b, c, d) = (a + 1, a + n + 1, a + n + 2);
                tris.push([a, c, d]);
                tris.push([a, d, b]);
            }
        }
        let s = super::super::poles::Face::new(s, 0.0);
        let poles = Poles::new(&s, 1e-9);
        let start = uv.len();
        refine(&s, 5e-2, &poles, &[], &mut uv, &mut tris, RefineLimits { points: 300, seam_periods: [None; 2] });
        flip(&s, 5e-2, &poles, &[], &uv, &mut tris);
        assert!(uv.len() > 2 * start, "{} nodes: not refined", uv.len());
        assert!(poles.asked.get() > 0);
        assert!(poles.asked.get() <= 2 * uv.len(), "{} questions for {} nodes", poles.asked.get(), uv.len());
    }
}
