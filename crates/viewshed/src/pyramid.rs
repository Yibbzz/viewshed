//! A max-height pyramid: an upper bound on the heights in any block of cells, in a few reads.

use crate::Grid;

/// Maximum height over aligned 2^l x 2^l blocks, for every level l. No-data
/// counts as -infinity (it never blocks).
pub(crate) struct MaxPyramid {
    levels: Vec<(usize, usize, Vec<f64>)>, // (rows, cols, maxima), level 0 = the grid
}

impl MaxPyramid {
    pub(crate) fn new(grid: &Grid) -> Self {
        let base: Vec<f64> = grid
            .z
            .iter()
            .map(|&v| if v.is_nan() { f64::NEG_INFINITY } else { v })
            .collect();
        let mut levels = vec![(grid.rows, grid.cols, base)];
        while {
            let (r, c, _) = levels.last().unwrap();
            *r > 1 || *c > 1
        } {
            let (r, c, prev) = levels.last().unwrap();
            let (nr, nc) = ((r + 1) / 2, (c + 1) / 2);
            let mut next = vec![f64::NEG_INFINITY; nr * nc];
            for i in 0..*r {
                for j in 0..*c {
                    let k = (i / 2) * nc + j / 2;
                    next[k] = next[k].max(prev[i * c + j]);
                }
            }
            levels.push((nr, nc, next));
        }
        MaxPyramid { levels }
    }

    /// An upper bound on the height of any cell in rows r0..=r1, cols c0..=c1
    /// (clipped to the grid): the maximum of the few blocks that cover them.
    pub(crate) fn max_in(&self, r0: i64, r1: i64, c0: i64, c1: i64) -> f64 {
        let (rows, cols, _) = self.levels[0];
        let (r0, r1) = (r0.max(0), r1.min(rows as i64 - 1));
        let (c0, c1) = (c0.max(0), c1.min(cols as i64 - 1));
        if r0 > r1 || c0 > c1 {
            return f64::NEG_INFINITY;
        }
        let span = ((r1 - r0).max(c1 - c0) + 1) as u64;
        let l = ((63 - span.leading_zeros()) as usize).min(self.levels.len() - 1);
        let (_, nc, ref m) = self.levels[l];
        let mut best = f64::NEG_INFINITY;
        for i in (r0 >> l)..=(r1 >> l) {
            for j in (c0 >> l)..=(c1 >> l) {
                best = best.max(m[i as usize * nc + j as usize]);
            }
        }
        best
    }
}
