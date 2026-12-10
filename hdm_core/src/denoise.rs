//! Light outlier removal for rain drops and dust: a point survives only if its
//! 3×3×3 voxel neighbourhood holds at least `min_points` points.

#[allow(unused_imports)]
use crate::prelude::*;

use crate::types::Point3;
use crate::prelude::HashMap;

#[derive(Default)]
pub struct VoxelDenoiser {
    /// Fallback for scans too large for the packed keys (never seen in practice).
    counts: HashMap<(i32, i32, i32), u16>,
    /// Sorted `(voxel key << 32) | point index`. The pipeline reuses this buffer afterwards
    /// (see `Hdm::process_scan`), so a microcontroller needs only one scratch array.
    pub(crate) scratch: Vec<u64>,
    /// One bit per point: keep it.
    keep: Vec<u32>,
}

/// Voxel indices packed into 32 bits: x and y 11 bits each, z 10 bits, z lowest, so the
/// three voxels (z−1, z, z+1) of one column are three consecutive keys. The margins
/// keep every ±1 neighbour inside the field (no carry into the next column).
#[inline]
fn pack(kx: i32, ky: i32, kz: i32) -> Option<u32> {
    let (ux, uy, uz) = (kx + 1024, ky + 1024, kz + 512);
    ((1..2047).contains(&ux) && (1..2047).contains(&uy) && (1..1023).contains(&uz))
        .then(|| ((ux as u32) << 21) | ((uy as u32) << 10) | uz as u32)
}

impl VoxelDenoiser {
    /// Scratch buffer reserved up front (microcontroller: no growth mid-run).
    pub fn with_capacity(n: usize) -> Self {
        Self { counts: HashMap::new(), scratch: Vec::with_capacity(n), keep: Vec::with_capacity(n.div_ceil(32)) }
    }

    /// Same result as counting the 27 neighbours in a hash map (kept as `filter_map`),
    /// without any map: the points are sorted by voxel key, and for each of the nine
    /// neighbour columns a pointer only moves forward through the sorted list (the
    /// wanted keys grow with the point's own key). Hash or B-tree lookups are slow on a
    /// microcontroller; this is one sort plus a linear pass.
    pub fn filter(&mut self, pts: &mut Vec<Point3>, voxel: f32, min_points: u16) {
        if pts.is_empty() || min_points <= 1 {
            return;
        }
        let inv = 1.0 / voxel.max(1e-3);
        let key = |p: &Point3| ((p.x * inv).floor() as i32, (p.y * inv).floor() as i32, (p.z * inv).floor() as i32);
        // (voxel key << 32) | point index, sorted
        let s = &mut self.scratch;
        s.clear();
        for (i, p) in pts.iter().enumerate() {
            let (kx, ky, kz) = key(p);
            match pack(kx, ky, kz) {
                Some(k) => s.push(((k as u64) << 32) | i as u64),
                None => return self.filter_map(pts, inv, min_points),
            }
        }
        s.sort_unstable();
        let n = s.len();
        let keep = &mut self.keep;
        keep.clear();
        keep.resize(n.div_ceil(32), 0);
        // key offsets of the nine neighbour columns (dx, dy), at z − 1
        let mut offs = [0i64; 9];
        for (o, d) in offs.iter_mut().zip((-1i64..=1).flat_map(|dx| (-1i64..=1).map(move |dy| (dx, dy)))) {
            *o = (d.0 << 21) + (d.1 << 10) - 1;
        }
        let mut ptr = [0usize; 9];
        let k_of = |e: u64| e >> 32;
        for i in 0..n {
            let k = k_of(s[i]) as i64;
            let mut cnt: u16 = 0;
            'cols: for c in 0..9 {
                let lo = (k + offs[c]) as u64; // in range: the margins in `pack`
                while ptr[c] < n && k_of(s[ptr[c]]) < lo {
                    ptr[c] += 1;
                }
                let mut j = ptr[c];
                while j < n && k_of(s[j]) <= lo + 2 {
                    cnt = cnt.saturating_add(1);
                    if cnt >= min_points {
                        let idx = (s[i] & 0xFFFF_FFFF) as usize;
                        keep[idx / 32] |= 1 << (idx % 32);
                        break 'cols;
                    }
                    j += 1;
                }
            }
        }
        let mut idx = 0usize;
        pts.retain(|_| {
            let k = (keep[idx / 32] >> (idx % 32)) & 1 == 1;
            idx += 1;
            k
        });
    }

    /// Reference version with a hash map of voxel counts.
    fn filter_map(&mut self, pts: &mut Vec<Point3>, inv: f32, min_points: u16) {
        let key = |p: &Point3| ((p.x * inv).floor() as i32, (p.y * inv).floor() as i32, (p.z * inv).floor() as i32);
        self.counts.clear();
        for p in pts.iter() {
            *self.counts.entry(key(p)).or_insert(0) += 1;
        }
        let counts = &self.counts;
        pts.retain(|p| {
            let (kx, ky, kz) = key(p);
            let mut n: u16 = 0;
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(c) = counts.get(&(kx + dx, ky + dy, kz + dz)) {
                            n = n.saturating_add(*c);
                            if n >= min_points {
                                return true;
                            }
                        }
                    }
                }
            }
            false
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolated_point_removed_cluster_kept() {
        let mut pts = vec![
            Point3::new(1.0, 1.0, 0.5),
            Point3::new(1.05, 1.0, 0.5),
            Point3::new(1.1, 1.02, 0.52),
            Point3::new(4.0, -2.0, 1.3), // lone rain drop
        ];
        VoxelDenoiser::default().filter(&mut pts, 0.2, 2);
        assert_eq!(pts.len(), 3);
    }

    #[test]
    fn sorted_keys_match_hash_map() {
        // pseudo-random cloud with clusters and lone points, several voxel sizes
        let mut seed = 0x9e37_79b9u32;
        let mut rnd = || {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            seed as f32 / u32::MAX as f32
        };
        for &(voxel, min_points) in &[(0.2f32, 2u16), (0.1, 3), (0.3, 5)] {
            let mut pts: Vec<Point3> = (0..3000)
                .map(|i| {
                    let c = (i % 40) as f32;
                    let spread = if i % 7 == 0 { 6.0 } else { 0.4 };
                    Point3::new(c * 0.3 + spread * (rnd() - 0.5), -3.0 + c * 0.15 + spread * (rnd() - 0.5), -1.2 + 2.5 * rnd())
                })
                .collect();
            let mut reference = pts.clone();
            let mut d = VoxelDenoiser::default();
            d.filter(&mut pts, voxel, min_points);
            VoxelDenoiser::default().filter_map(&mut reference, 1.0 / voxel, min_points);
            assert!(pts.len() < 3000 && !pts.is_empty());
            assert_eq!(pts.len(), reference.len());
            assert!(pts.iter().zip(&reference).all(|(a, b)| a.x == b.x && a.y == b.y && a.z == b.z));
        }
    }
}
