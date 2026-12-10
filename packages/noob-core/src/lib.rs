//! # noob-core
//! optimized scheduling routines for noob

/// Aliases for common hashing types with a cheaper hash algo
pub type FxIndexSet<T> = indexmap::IndexSet<T, rustc_hash::FxBuildHasher>;
pub type FxIndexMap<K, V> = indexmap::IndexMap<K, V, rustc_hash::FxBuildHasher>;

pub mod epoch;
pub mod exceptions;
pub mod item;
#[cfg(feature = "python")]
pub mod python;
pub mod scheduler;
pub mod sorter;
#[cfg(feature = "wasm")]
pub mod wasm;

#[cfg(feature = "python")]
#[pyo3::pymodule]
fn _core(_py: pyo3::Python<'_>, m: &pyo3::Bound<'_, pyo3::types::PyModule>) -> pyo3::PyResult<()> {
    use pyo3::prelude::*;
    m.add_class::<python::PyScheduler>()?;
    m.add_class::<epoch::Epoch>()?;
    Ok(())
}
