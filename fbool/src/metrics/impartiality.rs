use crate::fvalue::FValue;
use itertools::Itertools;

/// Trait for computing the impartiality of a boolean function.
pub trait Impartiality {
    /// Computes the impartiality metric based on Aggregate Survival Variance (ASV).
    ///
    /// This metric measures how "unbiased" the function is across all possible
    /// restrictions. A value of 1.0 indicates maximum impartiality (highly structured/balanced),
    /// while lower values indicate higher bias or variance in its sub-functions.
    fn impartiality(&self) -> f32;
}

impl Impartiality for FValue<bool> {
    fn impartiality(&self) -> f32 {
        let n = self.n_vars();
        if n == 0 {
            return 1.0;
        }

        let mut sigmas_sum = 0.0;

        for k in 1..=n {
            let mut c_values = Vec::new();
            // Iterate over all subsets of variables of size k
            for s in (0..n).combinations(k) {
                let table = self.table(&s);
                for row in table {
                    // Count true values in the restricted truth table
                    let count = row.iter().filter(|&&x| x).count();
                    c_values.push(count as f32);
                }
            }

            if c_values.is_empty() {
                continue;
            }

            // Compute variance of counts
            let mean = c_values.iter().sum::<f32>() / c_values.len() as f32;
            let variance =
                c_values.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / c_values.len() as f32;

            // Normalize by Omega_{n,k} = 2^{2(n-k-1)}
            let exponent = 2.0 * (n as f32 - k as f32 - 1.0);
            let omega_nk = 2.0f32.powf(exponent);

            sigmas_sum += variance / omega_nk;
        }

        1.0 - (sigmas_sum / n as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fvalue::FValue;

    #[test]
    fn test_impartiality_constant() {
        let f = FValue::new(vec![false, false, false, false]);
        // For constant function, variance is always 0.
        // sigma_k = 0 -> impartiality = 1.0?
        // Wait, the Python code says 1.0 - sum(sigmas)/n.
        // If sigmas are 0, impartiality is 1.0.
        assert_eq!(f.impartiality(), 1.0);
    }

    #[test]
    fn test_impartiality_parity() {
        let f = FValue::parity(3);
        // Parity is perfectly balanced.
        // For k=3, c_values are the bits themselves (0, 1). Var = 0.25.
        // omega_nk = 2^(2*(3-3-1)) = 2^-2 = 0.25. sigma/omega = 1.
        // For k=1, 2, parity restrictions are still parity or !parity, so always balanced.
        // c_values for k=1: n-k=2. Sub-functions have 2^1 = 2 ones.
        // All counts are 2. Variance = 0.
        // sigma_1=0, sigma_2=0, sigma_3=1.
        // Impartiality = 1 - (0+0+1)/3 = 0.666...
        let imp = f.impartiality();
        assert!((imp - 0.6666667).abs() < 1e-6);
    }
}
