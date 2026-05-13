use crate::fvalue::FValue;
use crate::fvalue::GenericValue;
use itertools::Itertools;
use std::collections::HashSet;
use std::hash::Hash;

/// Trait for computing Binary Decision Tree (BDT) and ROBDD complexity.
pub trait DecisionTree {
    /// Computes the number of nodes in the Reduced Ordered Binary Decision Diagram (ROBDD).
    ///
    /// This metric measures the total number of non-terminal nodes in an ROBDD
    /// for a given variable ordering.
    fn robdd_size(&self, ordering: &[usize]) -> usize;

    /// Computes the minimum ROBDD size across all possible variable orderings.
    ///
    /// Since the size of an ROBDD depends on the variable ordering, this metric
    /// finds the optimal ordering that minimizes the number of nodes.
    fn min_robdd_size(&self) -> usize;
}

impl<T: GenericValue + Send + Sync + Hash> DecisionTree for FValue<T> {
    fn robdd_size(&self, ordering: &[usize]) -> usize {
        use std::collections::HashMap;

        fn count_nodes<T: GenericValue + Hash + Send + Sync>(
            func: FValue<T>,
            vars_left: &[usize],
            memo: &mut HashMap<(FValue<T>, Vec<usize>), usize>,
            unique_nodes: &mut HashSet<(usize, FValue<T>, FValue<T>)>,
        ) {
            if vars_left.is_empty() {
                return;
            }

            // Check if this function (at this level) is constant
            let r = func.repr();
            let first = &r[0];
            if r.iter().all(|x| x == first) {
                return;
            }

            if memo.contains_key(&(func.clone(), vars_left.to_vec())) {
                return;
            }

            let var_idx = vars_left[0];
            let low = func.fixed(var_idx, false);
            let high = func.fixed(var_idx, true);

            if low != high {
                unique_nodes.insert((var_idx, low.clone(), high.clone()));
            }

            // We need to map the remaining variables to the new reduced function.
            // When we fix `var_idx` in `func`, the variables with index > `var_idx`
            // get their index shifted by -1.
            let next_vars: Vec<usize> = vars_left[1..]
                .iter()
                .map(|&v| if v > var_idx { v - 1 } else { v })
                .collect();

            count_nodes(low, &next_vars, memo, unique_nodes);
            count_nodes(high, &next_vars, memo, unique_nodes);

            memo.insert((func, vars_left.to_vec()), 0); // Just mark as visited
        }

        let mut unique_nodes = HashSet::new();
        let mut memo = HashMap::new();
        count_nodes(self.clone(), ordering, &mut memo, &mut unique_nodes);

        unique_nodes.len()
    }

    fn min_robdd_size(&self) -> usize {
        let n = self.n_vars();
        if n == 0 {
            return 0;
        }

        (0..n)
            .permutations(n)
            .map(|ordering| self.robdd_size(&ordering))
            .min()
            .unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fvalue::FValue;

    #[test]
    fn test_robdd_size_parity() {
        // Parity function ROBDD size is always 2n-1 nodes?
        // For n=2: x1 XOR x2.
        // Root x1 -> (x2, NOT x2). x2 and NOT x2 are distinct.
        // Total nodes: 1 (layer 1) + 2 (layer 2) = 3?
        // Wait, terminal nodes are not counted.
        // x1 (low: x2, high: !x2) -> 1 node
        // x2 (low: 0, high: 1), !x2 (low: 1, high: 0) -> 2 nodes
        // Total = 3
        let f = FValue::parity(2);
        assert_eq!(f.min_robdd_size(), 3);
    }

    #[test]
    fn test_robdd_size_constant() {
        let f = FValue::new(vec![false, false, false, false]);
        assert_eq!(f.min_robdd_size(), 0);
    }
}
