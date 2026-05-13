use fbool::certificate::CertificateComplexity;
use fbool::entanglement::{BinaryRank, Entanglement, Entropy, EquanimityImportance, LogRank};
use fbool::frontier::Frontier;
use fbool::fvalue::FValue;
use fbool::optimal5::WithMinimalGates;
use fbool::sensitivity::Sensitivity;
use fbool::Fragmentation;
use fbool::{DecisionTree, Impartiality, LempelZiv, Permutations};
use numpy::ndarray::{Array, Dim};
use numpy::{PyArray, ToPyArray};
use petgraph::graph::UnGraph;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyType;
use pyo3::{pymodule, types::PyModule, Bound, PyResult};

#[pyclass]
struct FBool {
    repr: FValue<bool>,

    buffered_frontier: Option<UnGraph<u32, ()>>,
}

#[pyclass]
struct EntanglementSet {
    #[pyo3(get)]
    entanglement: usize,
    #[pyo3(get)]
    set1: Vec<usize>,
    #[pyo3(get)]
    set2: Vec<usize>,
}

#[pyclass]
struct EntropySets {
    #[pyo3(get)]
    entropy: f32,
    #[pyo3(get)]
    set1: Vec<usize>,
    #[pyo3(get)]
    set2: Vec<usize>,
}

impl FBool {
    fn new_from_fbool(fbool: FValue<bool>) -> Self {
        FBool {
            repr: fbool,
            buffered_frontier: None,
        }
    }

    fn obtain_frontier_graph(&mut self) -> &UnGraph<u32, ()> {
        if self.buffered_frontier.is_none() {
            self.buffered_frontier = Some(self.repr.frontier_graph());
        }
        self.buffered_frontier.as_ref().unwrap()
    }
}

#[pymethods]
impl FBool {
    #[new]
    fn new(repr: Vec<bool>) -> Self {
        FBool {
            repr: FValue::new(repr),
            buffered_frontier: None,
        }
    }

    #[staticmethod]
    fn from_number(number: usize, num_vars: usize) -> Self {
        let mut repr = Vec::with_capacity(1 << num_vars);
        for i in 0..(1 << num_vars) {
            repr.push((number >> i) & 1 == 1);
        }
        FBool {
            repr: FValue::new(repr),
            buffered_frontier: None,
        }
    }

    #[staticmethod]
    fn from_number_hex(number_hex: &str, num_vars: usize) -> PyResult<Self> {
        let number = usize::from_str_radix(number_hex.trim_start_matches("0x"), 16)
            .map_err(|e| PyValueError::new_err(format!("Invalid hex number: {e}")))?;
        let mut repr = Vec::with_capacity(1 << num_vars);
        for i in 0..(1 << num_vars) {
            repr.push((number >> i) & 1 == 1);
        }
        Ok(FBool {
            repr: FValue::new(repr),
            buffered_frontier: None,
        })
    }

    #[classmethod]
    fn random(_: &Bound<'_, PyType>, n_vars: usize) -> PyResult<Self> {
        let repr = FValue::<bool>::random(n_vars);
        Ok(FBool::new_from_fbool(repr))
    }

    fn eval(&self, i: usize) -> PyResult<bool> {
        self.repr.get(i).copied().ok_or_else(|| {
            PyErr::new::<pyo3::exceptions::PyIndexError, _>(format!("Index out of range: {i}"))
        })
    }

    fn repr(&self) -> PyResult<Vec<bool>> {
        let repr = self.repr.repr();
        Ok(repr.clone())
    }

    fn size(&self) -> PyResult<usize> {
        Ok(self.repr.repr().len())
    }

    #[classmethod]
    fn majority(_: &Bound<'_, PyType>, n: usize) -> PyResult<Self> {
        let repr = FValue::<bool>::majority(n);
        Ok(FBool::new_from_fbool(repr))
    }

    #[classmethod]
    fn parity(_: &Bound<'_, PyType>, n: usize) -> PyResult<Self> {
        let repr = FValue::<bool>::parity(n);
        Ok(FBool::new_from_fbool(repr))
    }

    #[classmethod]
    fn coprimes(_: &Bound<'_, PyType>, n: usize) -> PyResult<Self> {
        let repr = FValue::<bool>::coprimes(n);
        Ok(FBool::new_from_fbool(repr))
    }

    #[classmethod]
    fn primality(_: &Bound<'_, PyType>, n: usize) -> PyResult<Self> {
        let repr = FValue::<bool>::primality(n);
        Ok(FBool::new_from_fbool(repr))
    }

    #[classmethod]
    fn sum_is_prime(_: &Bound<'_, PyType>, n: usize) -> PyResult<Self> {
        let repr = FValue::<bool>::sum_is_prime(n);
        Ok(FBool::new_from_fbool(repr))
    }

    #[classmethod]
    fn bent(_: &Bound<'_, PyType>, n: usize) -> PyResult<Self> {
        let repr = FValue::<bool>::bent(n);
        Ok(FBool::new_from_fbool(repr))
    }

    #[classmethod]
    fn sat3(_: &Bound<'_, PyType>, n: usize, m: usize, seed: u64) -> PyResult<Self> {
        let repr = FValue::<bool>::sat3(n, m, seed);
        Ok(FBool::new_from_fbool(repr))
    }

    #[classmethod]
    fn subset_sum(_: &Bound<'_, PyType>, n: usize, seed: u64) -> PyResult<Self> {
        let repr = FValue::<bool>::subset_sum(n, seed);
        Ok(FBool::new_from_fbool(repr))
    }

    #[classmethod]
    fn indep_set_c10(_: &Bound<'_, PyType>, k: usize) -> PyResult<Self> {
        let repr = FValue::<bool>::indep_set_c10(k);
        Ok(FBool::new_from_fbool(repr))
    }

    #[classmethod]
    fn clique_nodes(_: &Bound<'_, PyType>, n_nodes: usize, k: usize) -> PyResult<Self> {
        let repr = FValue::<bool>::clique_nodes(n_nodes, k);
        Ok(FBool::new_from_fbool(repr))
    }

    #[classmethod]
    fn equality(_: &Bound<'_, PyType>, n: usize) -> PyResult<Self> {
        let repr = FValue::<bool>::equality(n);
        Ok(FBool::new_from_fbool(repr))
    }

    #[classmethod]
    fn hwb(_: &Bound<'_, PyType>, n: usize) -> PyResult<Self> {
        let repr = FValue::<bool>::hwb(n);
        Ok(FBool::new_from_fbool(repr))
    }

    #[classmethod]
    fn threshold(_: &Bound<'_, PyType>, n: usize, k: usize) -> PyResult<Self> {
        let repr = FValue::<bool>::threshold(n, k);
        Ok(FBool::new_from_fbool(repr))
    }

    #[classmethod]
    fn mod_k(_: &Bound<'_, PyType>, n: usize, k: usize, r: usize) -> PyResult<Self> {
        let repr = FValue::<bool>::mod_k(n, k, r);
        Ok(FBool::new_from_fbool(repr))
    }

    #[classmethod]
    fn mux(_: &Bound<'_, PyType>, n: usize) -> PyResult<Self> {
        let repr = FValue::<bool>::mux(n);
        Ok(FBool::new_from_fbool(repr))
    }

    fn n_vars(&self) -> PyResult<usize> {
        let n = self.repr.n_vars();
        Ok(n)
    }

    fn entanglement(&self) -> PyResult<usize> {
        let ent = self.repr.entanglement();
        Ok(ent)
    }

    fn entropy(&self) -> PyResult<f32> {
        let ent = self.repr.entropy();
        Ok(ent)
    }

    fn fragmentation_coefficient(&self, vars: Vec<usize>) -> PyResult<f32> {
        Ok(self.repr.fragmentation_coefficient(&vars))
    }

    fn fragmentation_k(&self, k: usize) -> PyResult<f32> {
        Ok(self.repr.fragmentation_k(k))
    }

    fn fragmentation_spectrum(&self) -> PyResult<Vec<f32>> {
        Ok(self.repr.fragmentation_spectrum())
    }

    fn restriction_signature(&self) -> PyResult<Vec<f32>> {
        Ok(self.repr.restriction_signature())
    }

    fn fragmentation_profile(&self) -> PyResult<Vec<f32>> {
        Ok(self.repr.fragmentation_profile())
    }

    fn fragmentation_peak(&self) -> PyResult<(usize, f32)> {
        let peak = self.repr.fragmentation_peak();
        Ok((peak.k_star, peak.s_max))
    }

    fn fragmentation_delta(&self) -> PyResult<Vec<f32>> {
        Ok(self.repr.fragmentation_delta())
    }

    fn fragmentation_delta2(&self) -> PyResult<Vec<f32>> {
        Ok(self.repr.fragmentation_delta2())
    }

    fn equanimity_importance(&self) -> PyResult<f32> {
        let ent = self.repr.equanimity_importance();
        Ok(ent)
    }

    fn entanglement_sets(&self) -> PyResult<Vec<EntanglementSet>> {
        let ent_sets = self.repr.entanglement_sets();
        let py_sets = ent_sets
            .into_iter()
            .map(|set| EntanglementSet {
                entanglement: set.entanglement,
                set1: set.set1,
                set2: set.set2,
            })
            .collect::<Vec<EntanglementSet>>();

        Ok(py_sets)
    }

    fn entropy_sets(&self) -> PyResult<Vec<EntropySets>> {
        let ent_sets = self.repr.entropy_sets();
        let py_sets = ent_sets
            .into_iter()
            .map(|set| EntropySets {
                entropy: set.entropy,
                set1: set.set1,
                set2: set.set2,
            })
            .collect::<Vec<EntropySets>>();

        Ok(py_sets)
    }

    fn information(&self, vars: Vec<usize>) -> PyResult<usize> {
        let info = self.repr.information(&vars);
        Ok(info)
    }

    fn encode(&self) -> PyResult<Vec<u8>> {
        bincode::encode_to_vec(&self.repr, bincode::config::standard())
            .map_err(|_| PyValueError::new_err("Unable to encode"))
    }

    #[classmethod]
    fn decode(_: &Bound<'_, PyType>, raw: &[u8]) -> PyResult<Self> {
        bincode::decode_from_slice(raw, bincode::config::standard())
            .map(|(repr, _)| FBool::new_from_fbool(repr))
            .map_err(|_| PyValueError::new_err("Unable to decode"))
    }

    fn minimal_gates(&self) -> PyResult<Option<u32>> {
        let minimal_gates = self.repr.minimal_gates();
        Ok(minimal_gates)
    }

    fn frontier_size(&mut self) -> PyResult<u32> {
        let frontier = self.obtain_frontier_graph();

        Ok(frontier.edge_count() as u32)
    }

    fn max_frontier_size(&mut self) -> PyResult<u32> {
        let b_0 = self.repr.b_0();
        let b_1 = self.repr.b_1();

        Ok(b_0.min(b_1) as u32 * self.repr.n_vars() as u32)
    }

    fn table<'py>(
        &self,
        py: Python<'py>,
        vars: Vec<usize>,
    ) -> Bound<'py, PyArray<bool, Dim<[usize; 2]>>> {
        let m = vars.len();
        let n = self.repr.n_vars() - m;
        let table: Vec<_> = self.repr.table(&vars).into_iter().flatten().collect();
        let table = Array::from_shape_vec((1 << n, 1 << m), table).unwrap();
        let pyarray = table.to_pyarray(py);

        pyarray
    }

    fn npn_representant(&self) -> PyResult<Option<Self>> {
        let representant = self.repr.npn_representant();

        if let Some(repr) = representant {
            Ok(Some(FBool::new(
                (0..32).map(|i| (repr >> i) & 1 == 1).collect(),
            )))
        } else {
            Ok(None)
        }
    }

    fn max_sensitivity(&self) -> PyResult<u32> {
        Ok(self.repr.max_sensitivity())
    }

    fn mean_sensitivity(&self) -> PyResult<f32> {
        Ok(self.repr.mean_sensitivity())
    }

    fn spectral_entropy(&self) -> PyResult<f32> {
        Ok(self.repr.spectral_entropy())
    }

    fn degree(&self) -> PyResult<usize> {
        Ok(self.repr.degree())
    }

    fn no_linearity(&self) -> PyResult<u32> {
        Ok(self.repr.no_linearity())
    }

    fn influence(&self, var: usize) -> PyResult<f32> {
        Ok(self.repr.influence(var))
    }

    fn total_influence(&self) -> PyResult<f32> {
        Ok(self.repr.total_influence())
    }

    fn certificate_complexity(&self) -> PyResult<u32> {
        Ok(self.repr.certificate_complexity())
    }

    fn log_rank(&self) -> PyResult<f32> {
        Ok(self.repr.log_rank())
    }

    fn binary_rank(&self) -> PyResult<usize> {
        Ok(self.repr.binary_rank())
    }

    fn lempel_ziv_complexity(&self) -> PyResult<usize> {
        Ok(self.repr.lempel_ziv_complexity())
    }

    fn decision_tree_complexity(&self) -> PyResult<usize> {
        Ok(self.repr.min_robdd_size())
    }

    fn impartiality(&self) -> PyResult<f32> {
        Ok(self.repr.impartiality())
    }

    fn counting(&self) -> PyResult<u32> {
        use fbool::StructuralMetrics;
        Ok(self.repr.counting())
    }

    fn repetitiveness(&self) -> PyResult<u32> {
        use fbool::StructuralMetrics;
        Ok(self.repr.repetitiveness())
    }

    fn permutations_metric(&self) -> PyResult<usize> {
        Ok(self.repr.permutations_metric())
    }

    fn hee(&self) -> PyResult<f32> {
        Ok(self.repr.hee())
    }
}

#[pymodule(name = "fbool")]
fn fbool_module(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<FBool>()?;
    Ok(())
}
