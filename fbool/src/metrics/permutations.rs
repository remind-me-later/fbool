use crate::fvalue::{FValue, GenericValue};
use itertools::Itertools;
use std::collections::HashSet;
use std::hash::Hash;

/// Trait for computing repetitiveness metrics based on variable permutations.
pub trait Permutations {
    /// Counts distinct truth tables reachable via variable permutations.
    fn permutation_count(&self) -> usize;

    /// Computes the repetitiveness metric: M(f) = C(f) + sum(C(f_i+)) + sum(C(f_i-))
    /// where C is the permutation count.
    fn permutations_metric(&self) -> usize;
}

impl<T: GenericValue + Hash + Eq + Send + Sync> Permutations for FValue<T> {
    fn permutation_count(&self) -> usize {
        let n = self.n_vars();
        if n == 0 {
            return 1;
        }

        let mut distinct_tables = HashSet::new();
        let repr = self.repr();

        for p in (0..n).permutations(n) {
            let mut new_table = vec![repr[0].clone(); 1 << n];
            for j in 0..(1 << n) {
                let mut old_j = 0;
                for i in 0..n {
                    if (j >> i) & 1 == 1 {
                        old_j |= 1 << p[i];
                    }
                }
                new_table[j] = repr[old_j].clone();
            }
            distinct_tables.insert(new_table);
        }

        distinct_tables.len()
    }

    fn permutations_metric(&self) -> usize {
        let n = self.n_vars();
        let mut total = self.permutation_count();

        for i in 0..n {
            total += self.fixed(i, true).permutation_count();
            total += self.fixed(i, false).permutation_count();
        }

        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fvalue::FValue;

    #[test]
    fn test_permutation_count_symmetric() {
        // Majority is symmetric, so permutation count should be 1.
        let f = FValue::majority(3);
        assert_eq!(f.permutation_count(), 1);
    }

    #[test]
    fn test_permutation_count_identity() {
        // f(x0, x1, x2) = x0.
        // Permutations can yield f=x0, f=x1, f=x2.
        // So count should be 3.
        let f = FValue::new(vec![false, true, false, true, false, true, false, true]);
        assert_eq!(f.permutation_count(), 3);
    }
}
