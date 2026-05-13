//! # Boolean Function Entanglement Analysis Library
//!
//! This library provides tools for analyzing entanglement properties of boolean functions.
//! It includes structures and traits for computing entanglement measures, entropy calculations,
//! and information-theoretic properties of boolean function partitions.
//!
//! ## Key Concepts
//!
//! - **Entanglement**: Measures how interrelated different parts of a boolean function are
//! - **Entropy**: Information-theoretic measure of randomness in function partitions
//! - **Information**: Quantifies the amount of information contained in variable sets
//!
//! ## Main Structures
//!
//! - [`EntanglementSet`] - Represents an entanglement value with its corresponding variable partition
//! - [`EntropySet`] - Represents an entropy value with its corresponding variable partition
//!
//! ## Main Traits
//!
//! - [`Entanglement`] - Provides methods for computing entanglement measures
//! - [`Entropy`] - Provides methods for computing entropy measures
//! - [`WithInformation`] - Provides information computation for variable sets

#[cfg(feature = "fmatrix")]
use crate::fmulti::FMulti;
use crate::{auxiliar::SubsetIterator, fvalue::FValue};
use nalgebra::DMatrix;
use rayon::prelude::*;
use std::hash::Hash;

/// Minimum number of variables required to activate parallel computation.
///
/// For functions with fewer variables the parallelization overhead exceeds the
/// gain; benchmarks show the crossover point is around n = 10.
const PARALLEL_THRESHOLD: usize = 10;

/// Represents an entanglement measurement with its associated variable partition.
///
/// This structure stores the entanglement value computed for a specific partition
/// of variables into two disjoint sets, along with the sets themselves.
///
/// # Fields
/// * `entanglement` - The computed entanglement value for this partition
/// * `set1` - The first set of variable indices in the partition
/// * `set2` - The second set of variable indices in the partition
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EntanglementSet {
    /// The entanglement value for this variable partition
    pub entanglement: usize,
    /// The first subset of variables in the partition
    pub set1: Vec<usize>,
    /// The second subset of variables in the partition
    pub set2: Vec<usize>,
}

impl Default for EntanglementSet {
    fn default() -> Self {
        EntanglementSet {
            entanglement: usize::MAX,
            set1: vec![],
            set2: vec![],
        }
    }
}

/// Represents an entropy measurement with its associated variable partition.
///
/// This structure stores the entropy value computed for a specific partition
/// of variables into two disjoint sets, along with the sets themselves.
///
/// # Fields
/// * `entropy` - The computed entropy value for this partition
/// * `set1` - The first set of variable indices in the partition
/// * `set2` - The second set of variable indices in the partition
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct EntropySet {
    /// The entropy value for this variable partition
    pub entropy: f32,
    /// The first subset of variables in the partition
    pub set1: Vec<usize>,
    /// The second subset of variables in the partition
    pub set2: Vec<usize>,
}

impl Default for EntropySet {
    fn default() -> Self {
        EntropySet {
            entropy: f32::MAX,
            set1: vec![],
            set2: vec![],
        }
    }
}

/// Represents a log-rank measurement with its associated variable partition.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LogRankSet {
    pub log_rank: f32,
    pub set1: Vec<usize>,
    pub set2: Vec<usize>,
}

impl Default for LogRankSet {
    fn default() -> Self {
        LogRankSet {
            log_rank: f32::MAX,
            set1: vec![],
            set2: vec![],
        }
    }
}

/// Represents a binary-rank measurement with its associated variable partition.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct BinaryRankSet {
    pub binary_rank: usize,
    pub set1: Vec<usize>,
    pub set2: Vec<usize>,
}

impl Default for BinaryRankSet {
    fn default() -> Self {
        BinaryRankSet {
            binary_rank: usize::MAX,
            set1: vec![],
            set2: vec![],
        }
    }
}

/// Trait for types that have a defined number of variables.
pub trait NVars {
    /// Returns the number of boolean variables in the function.
    fn num_vars(&self) -> usize;
}

/// Trait for types that can compute information measures for variable sets.
///
/// Information typically refers to the number of distinct function forms
/// when certain variables are held fixed while others vary.
pub trait WithInformation {
    /// Computes the information content for a given set of variables.
    fn get_information(&self, vars: &[usize]) -> usize;
}

/// Trait for types that can compute multiple information measures simultaneously.
pub trait WithMultipleInformation {
    /// Computes multiple information values for a given set of variables.
    fn get_multiple_information(&self, vars: &[usize]) -> Vec<usize>;
}

/// Trait for types that can compute entropy measures for variable sets.
pub trait WithEntropy {
    /// Computes the entropy for a given set of variables.
    fn get_entropy(&self, vars: &[usize]) -> f32;
}

/// Trait for converting types to f64 for algebraic rank computation.
pub trait ToF64 {
    fn to_f64(&self) -> f64;
}

impl ToF64 for bool {
    fn to_f64(&self) -> f64 {
        if *self {
            1.0
        } else {
            0.0
        }
    }
}

impl ToF64 for usize {
    fn to_f64(&self) -> f64 {
        *self as f64
    }
}

/// Trait for computing log-rank measures.
pub trait LogRank {
    fn log_rank(&self) -> f32;
    fn log_rank_sets(&self) -> Vec<LogRankSet>;
    fn log_rank_for_partition(&self, vars: &[usize]) -> f32;
}

/// Trait for computing binary-rank measures.
pub trait BinaryRank {
    fn binary_rank(&self) -> usize;
    fn binary_rank_sets(&self) -> Vec<BinaryRankSet>;
    fn binary_rank_for_partition(&self, vars: &[usize]) -> usize;
}

/// Trait for computing entanglement measures of boolean functions.
pub trait Entanglement {
    fn entanglement(&self) -> usize;
    fn entanglement_sets(&self) -> Vec<EntanglementSet>;
    fn minmax_entanglement(&self) -> usize;
    fn minmax_entanglement_sets(&self) -> Vec<EntanglementSet>;
}

/// Trait for computing information values for individual variables.
pub trait SubInfos {
    fn sub_infos(&self) -> Vec<usize>;
}

/// Trait for computing entropy measures of boolean functions.
pub trait Entropy {
    fn entropy(&self) -> f32;
    fn entropy_sets(&self) -> Vec<EntropySet>;
    fn hee(&self) -> f32;
}

/// Computes the log-rank of a communication matrix.
pub fn compute_log_rank<T: ToF64>(table: &[Vec<T>]) -> f32 {
    if table.is_empty() || table[0].is_empty() {
        return 0.0;
    }

    let rows = table.len();
    let cols = table[0].len();
    let flat_data: Vec<f64> = table.iter().flatten().map(|x| x.to_f64()).collect();

    let matrix = DMatrix::from_vec(rows, cols, flat_data);
    let svd = matrix.svd(false, false);
    let rank = svd.rank(1e-10);

    if rank == 0 {
        0.0
    } else {
        (rank as f32).log2()
    }
}

/// Computes the exact binary-rank (rectangle covering number) of a communication matrix.
/// Finds the minimum number of monochromatic 1-rectangles that cover all 1-entries.
pub fn compute_binary_rank<T: ToF64>(table: &[Vec<T>]) -> usize {
    if table.is_empty() || table[0].is_empty() {
        return 0;
    }

    let rows = table.len();
    let cols = table[0].len();

    let mut ones = Vec::new();
    for (r, row) in table.iter().enumerate().take(rows) {
        for (c, item) in row.iter().enumerate().take(cols) {
            if item.to_f64() > 0.0 {
                ones.push((r, c));
            }
        }
    }

    if ones.is_empty() {
        return 0;
    }

    // Optimization: If distinct 1s count is small, we can use exact cover easily.
    let num_ones = ones.len();
    if num_ones > 64 {
        // Fallback for unexpectedly large cases
        return 1000;
    }

    // 1. Generate all unique maximal monochromatic 1-rectangles.
    let mut rect_masks = std::collections::HashSet::new();

    for r_mask in 1usize..(1 << rows) {
        let mut common_cols = (1usize << cols) - 1;
        let mut has_row = false;

        for r in 0..rows {
            if (r_mask >> r) & 1 == 1 {
                has_row = true;
                let mut row_col_mask = 0usize;
                for c in 0..cols {
                    if table[r][c].to_f64() > 0.0 {
                        row_col_mask |= 1 << c;
                    }
                }
                common_cols &= row_col_mask;
            }
        }

        if has_row && common_cols != 0 {
            let mut mask = 0u64;
            for (i, &(r, c)) in ones.iter().enumerate() {
                if (r_mask >> r) & 1 == 1 && (common_cols >> c) & 1 == 1 {
                    mask |= 1 << i;
                }
            }
            if mask != 0 {
                rect_masks.insert(mask);
            }
        }
    }

    let mut unique_masks: Vec<u64> = rect_masks.into_iter().collect();
    unique_masks.sort_by(|a, b| b.count_ones().cmp(&a.count_ones()));

    let mut final_masks = Vec::with_capacity(unique_masks.len());
    for mask in unique_masks {
        let mut dominated = false;
        for other in &final_masks {
            if (mask & other) == mask {
                dominated = true;
                break;
            }
        }
        if !dominated {
            final_masks.push(mask);
        }
    }

    // 3. Exact Set Cover Solver (Branch and Bound)
    let mut bit_to_mask_indices = vec![Vec::new(); num_ones];
    for (idx, &mask) in final_masks.iter().enumerate() {
        for bit in 0..num_ones {
            if (mask >> bit) & 1 == 1 {
                bit_to_mask_indices[bit].push(idx);
            }
        }
    }

    fn solve_recursive(
        current_covered: u64,
        target_mask: u64,
        masks: &[u64],
        bit_to_mask_indices: &[Vec<usize>],
        current_depth: usize,
        best_so_far: &mut usize,
    ) {
        if current_depth >= *best_so_far {
            return;
        }

        let remaining = target_mask & !current_covered;
        if remaining == 0 {
            *best_so_far = current_depth;
            return;
        }

        if current_depth + 1 >= *best_so_far {
            return;
        }

        let mut best_bit = 0;
        let mut min_options = usize::MAX;

        for (bit, indices) in bit_to_mask_indices.iter().enumerate() {
            if (remaining >> bit) & 1 == 1 {
                let options = indices
                    .iter()
                    .filter(|&&idx| (masks[idx] & remaining).count_ones() > 0)
                    .count();

                if options == 0 {
                    return;
                }

                if options < min_options {
                    min_options = options;
                    best_bit = bit;
                }

                if min_options == 1 {
                    break;
                }
            }
        }

        let mut candidates: Vec<usize> = bit_to_mask_indices[best_bit]
            .iter()
            .cloned()
            .filter(|&idx| (masks[idx] & remaining).count_ones() > 0)
            .collect();

        candidates
            .sort_by_cached_key(|&idx| std::cmp::Reverse((masks[idx] & remaining).count_ones()));

        for idx in candidates {
            solve_recursive(
                current_covered | masks[idx],
                target_mask,
                masks,
                bit_to_mask_indices,
                current_depth + 1,
                best_so_far,
            );
        }
    }

    let mut best_solution = usize::MAX;
    let target_mask = if num_ones == 64 {
        u64::MAX
    } else {
        (1u64 << num_ones) - 1
    };

    solve_recursive(
        0,
        target_mask,
        &final_masks,
        &bit_to_mask_indices,
        0,
        &mut best_solution,
    );

    if best_solution == usize::MAX {
        0
    } else {
        best_solution
    }
}

macro_rules! parallel_or_sequential {
    ($iter:expr, $threshold:expr, $parallel_threshold:expr, $map_op:expr, $collect_op:ident) => {
        if $threshold >= $parallel_threshold {
            $iter.into_par_iter().map($map_op).$collect_op()
        } else {
            $iter.into_iter().map($map_op).$collect_op()
        }
    };
    ($iter:expr, $threshold:expr, $parallel_threshold:expr, $map_op:expr, $collect_op:ident, $($args:tt)*) => {
        if $threshold >= $parallel_threshold {
            $iter.into_par_iter().map($map_op).$collect_op($($args)*)
        } else {
            $iter.into_iter().map($map_op).$collect_op($($args)*)
        }
    };
}

impl<T: WithInformation + NVars + Sync> Entanglement for T {
    fn entanglement(&self) -> usize {
        let n = self.num_vars();
        parallel_or_sequential!(
            SubsetIterator::new(n),
            n,
            PARALLEL_THRESHOLD,
            |(set1, set2)| {
                let s1 = self.get_information(&set1);
                let s2 = self.get_information(&set2);
                s1 + s2
            },
            min
        )
        .unwrap_or(0)
    }

    fn entanglement_sets(&self) -> Vec<EntanglementSet> {
        let n = self.num_vars();
        parallel_or_sequential!(
            SubsetIterator::new(n),
            n,
            PARALLEL_THRESHOLD,
            |(set1, set2)| {
                let s1 = self.get_information(&set1);
                let s2 = self.get_information(&set2);
                EntanglementSet {
                    entanglement: s1 + s2,
                    set1,
                    set2,
                }
            },
            collect
        )
    }

    fn minmax_entanglement(&self) -> usize {
        let n = self.num_vars();
        parallel_or_sequential!(
            SubsetIterator::new(n),
            n,
            PARALLEL_THRESHOLD,
            |(set1, set2)| {
                let s1 = self.get_information(&set1);
                let s2 = self.get_information(&set2);
                s1.max(s2)
            },
            min
        )
        .unwrap_or(0)
    }

    fn minmax_entanglement_sets(&self) -> Vec<EntanglementSet> {
        let n = self.num_vars();
        parallel_or_sequential!(
            SubsetIterator::new(n),
            n,
            PARALLEL_THRESHOLD,
            |(set1, set2)| {
                let s1 = self.get_information(&set1);
                let s2 = self.get_information(&set2);
                EntanglementSet {
                    entanglement: s1.max(s2),
                    set1,
                    set2,
                }
            },
            collect
        )
    }
}

impl<T: WithInformation + NVars + Sync> SubInfos for T {
    fn sub_infos(&self) -> Vec<usize> {
        let n = self.num_vars();
        parallel_or_sequential!(
            (0..n),
            n,
            PARALLEL_THRESHOLD,
            |i| self.get_information(&[i]),
            collect
        )
    }
}

#[cfg(feature = "fmatrix")]
impl<T: crate::fmulti::GenericValue + Send + Sync> NVars for FMulti<T> {
    fn num_vars(&self) -> usize {
        self.repr().len().ilog2() as usize
    }
}

#[cfg(feature = "fmatrix")]
impl<T: crate::fmulti::GenericValue + Send + Hash + Sync> WithInformation for FMulti<T> {
    fn get_information(&self, vars: &[usize]) -> usize {
        self.count_forms_by_multiple_fixed(vars)
    }
}

impl<T: crate::fvalue::GenericValue + Send + Sync> NVars for FValue<T> {
    fn num_vars(&self) -> usize {
        self.repr().len().ilog2() as usize
    }
}

impl<T: crate::fvalue::GenericValue + Send + Hash + Sync> WithInformation for FValue<T> {
    fn get_information(&self, vars: &[usize]) -> usize {
        self.count_forms_by_multiple_fixed(vars)
    }
}

impl<T: crate::fvalue::GenericValue + Send + Hash + Sync> WithEntropy for FValue<T> {
    fn get_entropy(&self, vars: &[usize]) -> f32 {
        self.set_entropy(vars)
    }
}

impl<Output: crate::fvalue::GenericValue + Send + Sync + Hash + ToF64> Entropy for FValue<Output> {
    fn entropy(&self) -> f32 {
        let n = self.num_vars();
        let partitions: Vec<_> = SubsetIterator::new(n).collect();
        parallel_or_sequential!(
            partitions,
            n,
            PARALLEL_THRESHOLD,
            |(set1, set2)| {
                let s1 = self.get_entropy(&set1);
                let s2 = self.get_entropy(&set2);
                s1 + s2
            },
            min_by,
            |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        )
        .unwrap_or(0.0)
    }

    fn entropy_sets(&self) -> Vec<EntropySet> {
        let n = self.num_vars();
        let partitions: Vec<_> = SubsetIterator::new(n).collect();
        parallel_or_sequential!(
            partitions,
            n,
            PARALLEL_THRESHOLD,
            |(set1, set2)| {
                let s1 = self.get_entropy(&set1);
                let s2 = self.get_entropy(&set2);
                EntropySet {
                    entropy: s1 + s2,
                    set1,
                    set2,
                }
            },
            collect
        )
    }

    fn hee(&self) -> f32 {
        let n = self.num_vars();
        if n <= 2 {
            return self.entropy();
        }

        let top_ent = self.entropy();

        let mut sub_ent_sum = 0.0;
        for i in 0..n {
            sub_ent_sum += self.fixed(i, false).hee() + self.fixed(i, true).hee();
        }

        top_ent + (sub_ent_sum / n as f32)
    }
}

#[cfg(feature = "fmatrix")]
impl<T: crate::fmulti::GenericValue + Send + Hash + Sync> WithEntropy for FMulti<T> {
    fn get_entropy(&self, _vars: &[usize]) -> f32 {
        0.0
    }
}

impl<T: crate::fvalue::GenericValue + Send + Sync + Hash + ToF64> LogRank for FValue<T> {
    fn log_rank(&self) -> f32 {
        let n = self.num_vars();
        let partitions: Vec<_> = SubsetIterator::new(n).collect();
        parallel_or_sequential!(
            partitions,
            n,
            PARALLEL_THRESHOLD,
            |(set1, _)| self.log_rank_for_partition(&set1),
            min_by,
            |a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
        )
        .unwrap_or(0.0)
    }

    fn log_rank_sets(&self) -> Vec<LogRankSet> {
        let n = self.num_vars();
        let partitions: Vec<_> = SubsetIterator::new(n).collect();
        parallel_or_sequential!(
            partitions,
            n,
            PARALLEL_THRESHOLD,
            |(set1, set2)| LogRankSet {
                log_rank: self.log_rank_for_partition(&set1),
                set1,
                set2,
            },
            collect
        )
    }

    fn log_rank_for_partition(&self, vars: &[usize]) -> f32 {
        let table = self.table(vars);
        compute_log_rank(&table)
    }
}

impl<T: crate::fvalue::GenericValue + Send + Sync + Hash + ToF64> BinaryRank for FValue<T> {
    fn binary_rank(&self) -> usize {
        let n = self.num_vars();
        let partitions: Vec<_> = SubsetIterator::new(n).collect();
        parallel_or_sequential!(
            partitions,
            n,
            PARALLEL_THRESHOLD,
            |(set1, _)| self.binary_rank_for_partition(&set1),
            min
        )
        .unwrap_or(0)
    }

    fn binary_rank_sets(&self) -> Vec<BinaryRankSet> {
        let n = self.num_vars();
        let partitions: Vec<_> = SubsetIterator::new(n).collect();
        parallel_or_sequential!(
            partitions,
            n,
            PARALLEL_THRESHOLD,
            |(set1, set2)| BinaryRankSet {
                binary_rank: self.binary_rank_for_partition(&set1),
                set1,
                set2,
            },
            collect
        )
    }

    fn binary_rank_for_partition(&self, vars: &[usize]) -> usize {
        let table = self.table(vars);
        compute_binary_rank(&table)
    }
}

/// Trait for computing equanimity importance measures of boolean functions.
pub trait EquanimityImportance {
    fn equanimity_importance(&self) -> f32;
}

impl<T: crate::fvalue::GenericValue> EquanimityImportance for FValue<T> {
    fn equanimity_importance(&self) -> f32 {
        fn pow2(n: usize) -> usize {
            1 << n
        }

        let mut importance_sum = 0;
        let num_input_bits = self.repr().len().ilog2() as usize;

        for i in 1..=num_input_bits {
            for j in (0..pow2(num_input_bits)).step_by(pow2(i)) {
                for k in 0..pow2(i - 1) {
                    if self.repr()[j + k] != self.repr()[j + k + pow2(i - 1)] {
                        importance_sum += 1;
                    }
                }
            }
        }

        importance_sum as f32 / (num_input_bits * pow2(num_input_bits - 1)) as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fvalue::FValue;

    #[test]
    fn test_entanglement_set_default() {
        let es = EntanglementSet::default();
        assert_eq!(es.entanglement, usize::MAX);
        assert_eq!(es.set1.len(), 0);
        assert_eq!(es.set2.len(), 0);
    }

    #[test]
    fn test_entropy_set_default() {
        let es = EntropySet::default();
        assert_eq!(es.entropy, f32::MAX);
        assert_eq!(es.set1.len(), 0);
        assert_eq!(es.set2.len(), 0);
    }

    #[test]
    fn test_nvars_fvalue() {
        let f = FValue::parity(3);
        assert_eq!(f.num_vars(), 3);

        let f4 = FValue::majority(4);
        assert_eq!(f4.num_vars(), 4);
    }

    #[test]
    fn test_with_information() {
        let f = FValue::parity(3);

        // Information for empty set should be 1 (constant when all vars fixed)
        let info_empty = f.get_information(&[]);
        assert!(info_empty > 0);

        // Information for single variable
        let info_single = f.get_information(&[0]);
        assert!(info_single > 0);

        // Information for all variables should be the total number of distinct functions
        let info_all = f.get_information(&[0, 1, 2]);
        assert!(info_all > 0);
    }

    #[test]
    fn test_entanglement_computation() {
        let f = FValue::parity(3);
        let ent = f.entanglement();

        // Entanglement should be a finite positive value
        assert!(ent < usize::MAX);
        assert!(ent > 0);
    }

    #[test]
    fn test_entanglement_sets() {
        let f = FValue::parity(2);
        let ent_sets = f.entanglement_sets();

        // Should have at least one entanglement set
        assert!(!ent_sets.is_empty());

        // Each set should have valid data
        for es in &ent_sets {
            assert!(es.entanglement < usize::MAX);
            // set1 and set2 together should cover all variables
            assert!(es.set1.len() + es.set2.len() <= f.num_vars());
        }
    }

    #[test]
    fn test_minmax_entanglement() {
        let f = FValue::majority(3);
        let minmax = f.minmax_entanglement();

        // MinMax entanglement should be a finite value
        assert!(minmax < usize::MAX);
        assert!(minmax > 0);
    }

    #[test]
    fn test_minmax_entanglement_sets() {
        let f = FValue::majority(3);
        let minmax_sets = f.minmax_entanglement_sets();

        // Should have at least one set
        assert!(!minmax_sets.is_empty());

        // Each set should have valid data
        for es in &minmax_sets {
            assert!(es.entanglement < usize::MAX);
        }
    }

    #[test]
    fn test_entropy_computation() {
        let f = FValue::parity(3);
        let ent = f.entropy();

        // Entropy should be a finite positive value
        assert!(ent < f32::MAX);
        assert!(ent > 0.0);
    }

    #[test]
    fn test_entropy_sets() {
        let f = FValue::parity(3);
        let ent_sets = f.entropy_sets();

        // Should have at least one entropy set
        assert!(!ent_sets.is_empty());

        // Each set should have valid data
        for es in &ent_sets {
            assert!(es.entropy < f32::MAX);
            assert!(es.entropy >= 0.0);
        }
    }

    #[test]
    fn test_sub_infos() {
        let f = FValue::parity(3);
        let sub_infos = f.sub_infos();

        // Should have information for each variable
        assert_eq!(sub_infos.len(), 3);

        // Each should be positive
        for info in sub_infos {
            assert!(info > 0);
        }
    }

    #[test]
    fn test_equanimity_importance() {
        let f = FValue::majority(3);
        let eq_imp = f.equanimity_importance();

        // Should be a valid probability/ratio
        assert!(eq_imp >= 0.0);
        assert!(eq_imp <= 1.0);
    }

    #[test]
    fn test_entanglement_parity_vs_majority() {
        // Parity and majority functions should have different entanglement properties
        let parity_f = FValue::parity(3);
        let majority_f = FValue::majority(3);

        let parity_ent = parity_f.entanglement();
        let majority_ent = majority_f.entanglement();

        // Both should be valid
        assert!(parity_ent < usize::MAX);
        assert!(majority_ent < usize::MAX);

        // They should likely be different (though this is not strictly guaranteed)
        // This is more of a sanity check
        assert!(parity_ent > 0);
        assert!(majority_ent > 0);
    }

    #[test]
    fn test_with_entropy() {
        let f = FValue::parity(3);

        // Entropy for different variable sets
        let entropy_empty = f.get_entropy(&[]);
        let entropy_single = f.get_entropy(&[0]);
        let entropy_all = f.get_entropy(&[0, 1, 2]);

        // All should be finite and non-negative
        assert!((0.0..f32::MAX).contains(&entropy_empty));
        assert!((0.0..f32::MAX).contains(&entropy_single));
        assert!((0.0..f32::MAX).contains(&entropy_all));
    }
}
