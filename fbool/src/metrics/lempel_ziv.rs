use crate::fvalue::FValue;
use crate::fvalue::GenericValue;

use itertools::Itertools;

/// Trait for computing Lempel-Ziv complexity of a boolean function.
pub trait LempelZiv {
    /// Computes the Lempel-Ziv complexity of the truth table.
    ///
    /// This uses the LZ76 algorithm to measure the number of unique patterns
    /// in the truth table representation of the boolean function.
    fn lempel_ziv_complexity(&self) -> usize;

    /// Computes the minimum Lempel-Ziv complexity across all possible variable orderings.
    fn min_lempel_ziv_complexity(&self) -> usize;
}

impl<T: GenericValue + Send + Sync + std::hash::Hash> LempelZiv for FValue<T> {
    fn lempel_ziv_complexity(&self) -> usize {
        let s = self.repr();
        lz76_complexity(s)
    }

    fn min_lempel_ziv_complexity(&self) -> usize {
        let n_vars = self.n_vars();
        if n_vars == 0 {
            return self.lempel_ziv_complexity();
        }

        let repr = self.repr();
        (0..n_vars)
            .permutations(n_vars)
            .map(|p| {
                let mut permuted_repr = vec![T::default(); repr.len()];
                for i in 0..repr.len() {
                    let mut old_index = 0;
                    for (new_pos, &old_pos) in p.iter().enumerate() {
                        if (i >> new_pos) & 1 == 1 {
                            old_index |= 1 << old_pos;
                        }
                    }
                    permuted_repr[i] = repr[old_index].clone();
                }
                lz76_complexity(&permuted_repr)
            })
            .min()
            .unwrap_or(0)
    }
}

fn lz76_complexity<T: GenericValue>(s: &[T]) -> usize {
    let n = s.len();
    if n == 0 {
        return 0;
    }

    let mut complexity = 1;
    let mut i = 1;
    let _j = 0;
    let mut k = 1;

    while i + k <= n {
        if s[k - 1] == s[i + k - 1] {
            k += 1;
            if i + k > n {
                complexity += 1;
                break;
            }
        } else {
            let mut found = false;
            for start in 0..i {
                let mut matched = true;
                for offset in 0..k {
                    if s[start + offset] != s[i + offset] {
                        matched = false;
                        break;
                    }
                }
                if matched {
                    found = true;
                    break;
                }
            }

            if found {
                k += 1;
                if i + k > n {
                    complexity += 1;
                    break;
                }
            } else {
                complexity += 1;
                i += k;
                k = 1;
            }
        }
    }

    complexity
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fvalue::FValue;

    #[test]
    fn test_lempel_ziv_simple() {
        // All zeros: 0|000 -> complexity 2
        let f1 = FValue::new(vec![false, false, false, false]);
        assert_eq!(f1.lempel_ziv_complexity(), 2);

        // Alternating: 1|0|10 -> complexity 3
        let f2 = FValue::new(vec![true, false, true, false]);
        assert_eq!(f2.lempel_ziv_complexity(), 3);
    }
}
