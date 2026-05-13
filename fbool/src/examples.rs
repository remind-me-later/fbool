use std::sync::Arc;

#[cfg(feature = "clique")]
use crate::clique_solver::find_clique;
use futures::{stream, StreamExt};
use itertools::Itertools;
use kdam::{tqdm, BarExt};
use primality::IsPrime;
use tokio::sync::Mutex;

#[cfg(feature = "fmatrix")]
use crate::fmulti::FMulti;
use crate::fvalue::FValue;

impl FValue<bool> {
    pub fn majority(n_vars: usize) -> Self {
        let repr = (0usize..(1 << n_vars))
            .map(|n| {
                let number_of_ones = n.count_ones() as usize;
                number_of_ones > n_vars / 2
            })
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    pub fn random(n_vars: usize) -> Self {
        let repr = (0usize..(1 << n_vars))
            .map(|_| rand::random::<bool>())
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    pub fn parity(n_vars: usize) -> Self {
        let repr = (0usize..(1 << n_vars))
            .map(|n| {
                let number_of_ones = n.count_ones() as usize;
                number_of_ones.is_multiple_of(2)
            })
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    pub fn primality(n_vars: usize) -> Self {
        let repr = (0usize..(1 << n_vars))
            .map(|n| n == 1 || n.is_prime())
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    #[cfg(feature = "clique")]
    pub fn clique(n_vars: usize) -> Self {
        let n = n_vars * (n_vars + 1) / 2; // Number of edges in a complete graph with n nodes
        let repr = (0usize..(1 << n))
            .map(|v| {
                let v = (0..n).map(|i| (v >> i) & 1 == 1).collect::<Vec<_>>();

                find_clique(&v, n_vars, n_vars / 2).is_some()
            })
            .collect::<Vec<bool>>();

        FValue::new(repr)
    }

    pub fn equality(n_vars: usize) -> Self {
        let total_nvars = 2 * n_vars;

        let repr = (0..(1 << total_nvars))
            .map(|x| {
                let a = x >> n_vars;
                let b = x & ((1 << n_vars) - 1);
                a == b
            })
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    pub fn constant(n_vars: usize, value: bool) -> Self {
        let repr = vec![value; 1 << n_vars];

        FValue::new(repr)
    }

    pub fn find_zero(vector_size: usize, element_size: usize) -> Self {
        let n_vars = vector_size * element_size;

        let repr = (0..(1 << n_vars) as usize)
            .map(|n| {
                let mut found = false;
                for i in (0..n_vars).step_by(element_size) {
                    let is_zero = (i..(i + element_size))
                        .map(|x| (n >> x) & 1 == 1)
                        .all(|x| !x);

                    if is_zero {
                        found = true;
                        break;
                    }
                }
                found
            })
            .collect();

        FValue::new(repr)
    }

    pub fn sum_is_prime(n_vars: usize) -> Self {
        let total_nvars = 2 * n_vars;

        let repr = (0..(1 << total_nvars))
            .map(|x| {
                let a = x >> n_vars;
                let b = x & ((1 << n_vars) - 1);
                (a + b).is_prime()
            })
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    pub fn product_is_multiple_of(n_vars: usize, multiple: usize) -> Self {
        let total_nvars = 2 * n_vars;

        let repr = (0..(1 << total_nvars))
            .map(|x: usize| {
                let a = x >> n_vars;
                let b = x & ((1 << n_vars) - 1);
                (a + b).is_multiple_of(multiple)
            })
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    pub fn coprimes(n_vars: usize) -> Self {
        let total_nvars = 2 * n_vars;

        let repr = (0..(1 << total_nvars))
            .map(|x| {
                let a = x >> n_vars;
                let b = x & ((1 << n_vars) - 1);
                gcd(a, b) == 1
            })
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    pub fn ordered(n_vars: usize) -> Self {
        let total_nvars = 2 * n_vars;

        let repr = (0..(1 << total_nvars))
            .map(|x| {
                let a = x >> n_vars;
                let b = x & ((1 << n_vars) - 1);
                a <= b
            })
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    pub fn from_usize(fun: usize, n_vars: usize) -> Self {
        let repr = (0..(1 << n_vars))
            .map(|idx| (fun >> idx) & 1 == 1)
            .collect();

        FValue::new(repr)
    }

    pub fn to_usize(&self) -> usize {
        let mut res = 0;
        for (i, &bit) in self.repr().iter().enumerate() {
            if bit {
                res |= 1 << i;
            }
        }
        res
    }

    pub fn hwb(n_vars: usize) -> Self {
        let repr = (0..(1 << n_vars))
            .map(|x: usize| {
                let w = x.count_ones() as usize;
                if w == 0 {
                    false
                } else {
                    (x >> (w - 1)) & 1 == 1
                }
            })
            .collect();

        FValue::new(repr)
    }

    pub fn threshold(n_vars: usize, k: usize) -> Self {
        let repr = (0..(1 << n_vars))
            .map(|x: usize| x.count_ones() as usize >= k)
            .collect();
        FValue::new(repr)
    }

    pub fn mod_k(n_vars: usize, k: usize, r: usize) -> Self {
        let repr = (0..(1 << n_vars))
            .map(|x: usize| (x.count_ones() as usize % k) == r)
            .collect();
        FValue::new(repr)
    }

    pub fn mux(n_vars: usize) -> Self {
        let mut n_sel = 0;
        while n_sel + (1 << n_sel) <= n_vars {
            n_sel += 1;
        }
        n_sel -= 1;
        let n_data = 1 << n_sel;
        let total_used = n_sel + n_data;

        let repr = (0..(1 << n_vars))
            .map(|x: usize| {
                let x_used = x & ((1 << total_used) - 1);
                let sel = x_used & ((1 << n_sel) - 1);
                let data = x_used >> n_sel;
                (data >> sel) & 1 == 1
            })
            .collect();
        FValue::new(repr)
    }

    pub fn bent(n: usize) -> Self {
        let repr = (0..(1 << n))
            .map(|i| {
                let mut sum = 0;
                for j in (0..n).step_by(2) {
                    sum += ((i >> j) & 1) * ((i >> (j + 1)) & 1);
                }
                (sum % 2) == 1
            })
            .collect();
        FValue::new(repr)
    }

    pub fn sat3(n: usize, m: usize, seed: u64) -> Self {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(seed);
        let mut clauses = Vec::with_capacity(m);
        for _ in 0..m {
            let mut vars = Vec::new();
            while vars.len() < 3 {
                let v = rng.gen_range(0..n);
                if !vars.contains(&v) {
                    vars.push(v);
                }
            }
            let signs: Vec<bool> = (0..3).map(|_| rng.gen()).collect();
            clauses.push((vars, signs));
        }

        let repr = (0..(1 << n))
            .map(|i| {
                clauses.iter().all(|(vars, signs)| {
                    vars.iter()
                        .zip(signs.iter())
                        .any(|(&v, &s)| ((i >> v) & 1 == 1) == s)
                })
            })
            .collect();
        FValue::new(repr)
    }

    pub fn subset_sum(n: usize, seed: u64) -> Self {
        use rand::{rngs::StdRng, Rng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(seed);
        let weights: Vec<usize> = (0..n).map(|_| rng.gen_range(1..100)).collect();
        let target = weights.iter().sum::<usize>() / 2;

        let repr = (0..(1 << n))
            .map(|i| {
                let mut sum = 0;
                for (j, &w) in weights.iter().enumerate() {
                    if (i >> j) & 1 == 1 {
                        sum += w;
                    }
                }
                sum == target
            })
            .collect();
        FValue::new(repr)
    }

    pub fn indep_set_c10(k: usize) -> Self {
        let n = 10;
        let repr = (0..(1 << n))
            .map(|i| {
                let nodes: Vec<usize> = (0..n).filter(|&j| (i >> j) & 1 == 1).collect();
                if nodes.len() != k {
                    return false;
                }
                for &u in &nodes {
                    let next = (u + 1) % n;
                    let prev = if u == 0 { n - 1 } else { u - 1 };
                    if nodes.contains(&next) || nodes.contains(&prev) {
                        return false;
                    }
                }
                true
            })
            .collect();
        FValue::new(repr)
    }

    #[cfg(feature = "clique")]
    pub fn clique_nodes(n_nodes: usize, k: usize) -> Self {
        use rayon::prelude::*;
        let n_edges = n_nodes * (n_nodes - 1) / 2;
        let mut edge_list = Vec::new();
        for u in 0..n_nodes {
            for v in u + 1..n_nodes {
                edge_list.push((u, v));
            }
        }

        let clique_masks: Vec<usize> = (0..n_nodes)
            .combinations(k)
            .map(|combo| {
                let mut mask = 0;
                for pair in combo.iter().combinations(2) {
                    let u = *pair[0];
                    let v = *pair[1];
                    let edge_idx = edge_list
                        .iter()
                        .position(|&e| e == (u, v) || e == (v, u))
                        .unwrap();
                    mask |= 1 << edge_idx;
                }
                mask
            })
            .collect();

        let repr = (0..(1 << n_edges))
            .into_par_iter()
            .map(|i| {
                for &mask in &clique_masks {
                    if (i & mask) == mask {
                        return true;
                    }
                }
                false
            })
            .collect();
        FValue::new(repr)
    }
}

#[cfg(feature = "fmatrix")]
impl FMulti<bool> {
    pub fn product(n_vars: usize) -> Self {
        let total_nvars = 2 * n_vars;

        let repr = (0..(1 << total_nvars))
            .map(|x| {
                let a = x >> n_vars;
                let b = x & ((1 << n_vars) - 1);
                let c = a * b;
                (0..total_nvars).map(|i| (c >> i) & 1 == 1).collect()
            })
            .collect::<Vec<_>>();

        FMulti::new(repr)
    }
}

impl FValue<usize> {
    pub fn multiply(n_vars: usize, factor: usize) -> Self {
        let repr = (0..(1 << n_vars))
            .rev()
            .map(|x| x * factor)
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    pub fn constant(n_vars: usize, value: usize) -> Self {
        let repr = (0..(1 << n_vars)).map(|_| value).collect::<Vec<_>>();

        FValue::new(repr)
    }
}

pub fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

impl FValue<usize> {
    pub fn sum(n_vars: usize) -> Self {
        let total_nvars = 2 * n_vars;

        let repr = (0..(1 << total_nvars))
            .map(|x| {
                let a = x >> n_vars;
                let b = x & ((1 << n_vars) - 1);
                a + b
            })
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    pub fn product(n_vars: usize) -> Self {
        let total_nvars = 2 * n_vars;

        let repr = (0..(1 << total_nvars))
            .map(|x| {
                let a = x >> n_vars;
                let b = x & ((1 << n_vars) - 1);
                a * b
            })
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    pub fn max(n_vars: usize) -> Self {
        let total_nvars = 2 * n_vars;

        let repr = (0..(1 << total_nvars))
            .map(|x| {
                let a = x >> n_vars;
                let b = x & ((1 << n_vars) - 1);
                a.max(b)
            })
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    pub fn gcd(n_vars: usize) -> Self {
        let total_nvars = 2 * n_vars;

        let repr = (0..(1 << total_nvars))
            .map(|x| {
                let a = x >> n_vars;
                let b = x & ((1 << n_vars) - 1);
                gcd(a, b)
            })
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    pub fn sum_some(n_vars: usize, elements: usize) -> Self {
        let total_nvars = elements * n_vars;

        let repr = (0..(1 << total_nvars))
            .map(|x| {
                let mut sum = 0;
                for i in (0..total_nvars).step_by(n_vars) {
                    sum += (x >> i) & ((1 << n_vars) - 1);
                }
                sum
            })
            .collect::<Vec<_>>();

        FValue::new(repr)
    }

    pub async fn meta_entanglement(n_vars: usize) -> Self {
        let total_nvars = 1usize << n_vars;
        let pb = Arc::new(Mutex::new(tqdm!(total = 1 << total_nvars)));

        let repr = stream::iter((0..(1 << total_nvars)).map(|_| {
            let pb = Arc::clone(&pb);
            async move {
                // let f = FValue::from_usize(x, total_nvars);
                // let e = f.entanglement();
                let e = usize::MAX;
                let mut pb = pb.lock().await;
                pb.update(1).unwrap();
                e
            }
        }))
        .buffered(16)
        .collect::<Vec<_>>()
        .await;

        FValue::new(repr)
    }
}
