//! JS bindings for the scheduler, for the `wasm` feature, published as `@noob-js/core/scheduler`.
//!
//! The JS counterpart of `python`: the same methods, named in camelCase. Arguments and results are
//! plain JS values: objects, and epochs in the array form python's messages use. They're declared
//! as the Rust types below: tsify derives their TypeScript declarations and converts them with
//! serde, inside each method via `Ts<T>`.
//! Errors are JS `Error`s named like the python exceptions (see [SchedulerErrorName]),
//! or a `TypeError` for an argument of the wrong shape.
//!
//! Where it differs from python's `noob_core.Scheduler`, besides camelCase names:
//! - nodes are the tube specification's `nodes`, and edges, events and ready nodes are objects,
//!   rather than tuples - this is because tsify makes this a bit more elegant than pyo3
//! - epochs are plain values rather than an `Epoch` class, so epoch arithmetic
//!   (parents, subepochs) isn't here;
//! - a malformed epoch is a `TypeError`, where python raises a `ValueError`;
//! - `subepochs` is keyed by each epoch's `EpochKey` (its JSON) rather than by the epoch,
//!   because JS compares object keys by identity; `epochLog` is a `Uint32Array` rather than a set;
//! - `getEpochState`'s `info` is a list of node records, each naming its `item`,
//!   rather than a dict keyed by item.
use crate::FxIndexMap;
use crate::epoch::Epoch;
use crate::exceptions::CoreError;
use crate::item::{Interner, Item, ItemID, interner};
use crate::scheduler::{Scheduler, UpdateEvent};
use crate::sorter::{self, EdgeRec, NodeFlags};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use tsify::{Ts, Tsify};
use wasm_bindgen::prelude::*;

/// A tube's nodes by id, as in its specification's `nodes`
#[derive(Tsify, Deserialize)]
#[serde(transparent)]
#[tsify(type = r#"import("@noob-js/core").TubeSpecification["nodes"]"#)]
pub struct TubeNodes(FxIndexMap<String, NodeFlags>);

/// An event a node emitted, for `Scheduler.update`
#[derive(Tsify, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct SchedulerEvent {
    pub epoch: Epoch,
    pub node_id: String,
    pub signal: String,
    pub no_event: bool,
    pub exhausted: bool,
}

/// A node that is ready to run in an epoch
#[derive(Tsify, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct ReadyNode {
    pub epoch: Epoch,
    pub node_id: String,
}

/// The nodes that can run at the same time, one step of a topological sort
#[derive(Tsify, Serialize)]
#[serde(transparent)]
pub struct Generation(Vec<String>);

/// The subepochs (at any depth) beneath each epoch, keyed by the epoch's `EpochKey`
#[derive(Tsify, Serialize)]
#[serde(transparent)]
#[tsify(
    hashmap_as_object,
    type = r#"Record<import("@noob-js/core").EpochKey, import("@noob-js/core").Epoch[]>"#
)]
pub struct Subepochs(BTreeMap<String, Vec<Epoch>>);

/// JS-compatible counterpart of [sorter::SorterState]
#[derive(Tsify, Serialize)]
pub struct SorterState {
    pub ready: Vec<Item>,
    pub out: Vec<Item>,
    pub done: Vec<Item>,
    pub disabled: Vec<Item>,
    pub ran: Vec<Item>,
    pub pending: Vec<Item>,
    pub npassedout: i64,
    pub nfinished: i64,
    pub info: Vec<NodeRec>,
}

/// JS-compatible counterpart of [sorter::NodeRec], for the node or signal `item`
#[derive(Tsify, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct NodeRec {
    pub item: Item,
    pub nqueue: i64,
    pub successors: Vec<Item>,
    pub predecessors: Vec<Item>,
    pub optional_predecessors: Vec<OptionalPredecessor>,
    pub optional_successors: Vec<Item>,
}

/// An upstream signal that a node's slot depends on optionally
#[derive(Tsify, Serialize)]
pub struct OptionalPredecessor {
    pub signal: Item,
    pub slot: Item,
}

/// The `name` of an error the scheduler throws: its python exception in `noob_core.exceptions`
#[derive(Tsify, Serialize, Debug)]
pub enum SchedulerErrorName {
    AlreadyDoneError,
    NotAddedError,
    EpochExistsError,
    EpochCompletedError,
    SchedulerExhaustedError,
    ValueError,
}

/// wasm-bindgen class that bridges between the pure-rust Scheduler and JS.
/// Only those methods that do something beyond forwarding calls with string interning
/// have docstrings. For the rest, see the Rust scheduler.
#[wasm_bindgen(js_name = Scheduler)]
pub struct JsScheduler(Scheduler);

#[wasm_bindgen(js_class = Scheduler)]
impl JsScheduler {
    #[wasm_bindgen(constructor)]
    pub fn new(
        nodes: Ts<TubeNodes>,
        edges: Vec<Ts<EdgeRec>>,
    ) -> Result<JsScheduler, JsSchedulerError> {
        let TubeNodes(nodes) = nodes.to_rust()?;
        let edges = edges
            .iter()
            .map(Ts::to_rust)
            .collect::<Result<Vec<EdgeRec>, _>>()?;
        Ok(JsScheduler(Scheduler::from_graph(nodes, edges)?))
    }

    /// Update the scheduler from events that nodes emitted,
    /// interning their strings to ints and dropping those whose node isn't in the graph
    /// (e.g. disabled nodes). Returns the epochs that ended.
    pub fn update(
        &mut self,
        events: Vec<Ts<SchedulerEvent>>,
    ) -> Result<Vec<Ts<Epoch>>, JsSchedulerError> {
        let interner = interner();
        let mut core_events = Vec::with_capacity(events.len());
        for event in events {
            let SchedulerEvent {
                epoch,
                node_id,
                signal,
                no_event,
                exhausted,
            } = event.to_rust()?;
            let Some(node) = interner
                .get(&Item::Node(node_id.clone()))
                .filter(|&node| self.0.graph_items.contains(&node))
            else {
                continue; // not in the graph
            };
            // some nodes are present in our graph without any dependencies,
            // so without the signals they emit: mark just the node done
            let signal = interner
                .get(&Item::Signal(node_id, signal))
                .filter(|&sig| self.0.graph_items.contains(&sig));
            core_events.push(UpdateEvent {
                epoch,
                node,
                signal,
                no_event,
                exhausted,
            });
        }
        epochs_to_js(self.0.update(core_events)?)
    }

    #[wasm_bindgen(js_name = addEpoch)]
    pub fn add_epoch(&mut self) -> Result<Ts<Epoch>, JsSchedulerError> {
        Ok(self.0.add_epoch().into_ts()?)
    }

    #[wasm_bindgen(js_name = addEpochAt)]
    pub fn add_epoch_at(&mut self, epoch: Ts<Epoch>) -> Result<Ts<Epoch>, JsSchedulerError> {
        let epoch = self.0.add_epoch_at(epoch.to_rust()?)?;
        Ok(epoch.into_ts()?)
    }

    #[wasm_bindgen(js_name = isActive)]
    pub fn is_active(&self) -> bool {
        self.0.is_active()
    }

    #[wasm_bindgen(js_name = isActiveAt)]
    pub fn is_active_at(&self, epoch: Ts<Epoch>) -> Result<bool, JsSchedulerError> {
        Ok(self.0.is_active_at(&epoch.to_rust()?))
    }

    #[wasm_bindgen(js_name = epochCompleted)]
    pub fn epoch_completed(&self, epoch: Ts<Epoch>) -> Result<bool, JsSchedulerError> {
        Ok(self.0.epoch_completed(&epoch.to_rust()?))
    }

    #[wasm_bindgen(js_name = firstActiveEpoch)]
    pub fn first_active_epoch(&self) -> Result<Option<Ts<Epoch>>, JsSchedulerError> {
        Ok(self
            .0
            .first_active_epoch()
            .map(|epoch| epoch.into_ts())
            .transpose()?)
    }

    #[wasm_bindgen(js_name = sourcesFinished)]
    pub fn sources_finished(&self, epoch: Ts<Epoch>) -> Result<bool, JsSchedulerError> {
        Ok(self.0.sources_finished(&epoch.to_rust()?))
    }

    #[wasm_bindgen(js_name = getReady)]
    pub fn get_ready(&mut self) -> Result<Vec<Ts<ReadyNode>>, JsSchedulerError> {
        let interner = interner();
        let ready = self.0.get_ready();
        ready_nodes(&interner, ready)
    }

    #[wasm_bindgen(js_name = getReadyAt)]
    pub fn get_ready_at(
        &mut self,
        epoch: Ts<Epoch>,
    ) -> Result<Vec<Ts<ReadyNode>>, JsSchedulerError> {
        let interner = interner();
        let ready = self.0.get_ready_at(&epoch.to_rust()?);
        ready_nodes(&interner, ready)
    }

    /// Check if a node is ready in a given epoch without marking it as `out`
    ///
    /// Throws a `NotAddedError` if the node was not added when the scheduler was created,
    /// rather than automatically interning:
    /// differentiates simply not being ready from not existing at all
    #[wasm_bindgen(js_name = nodeIsReady)]
    pub fn node_is_ready(
        &self,
        node: String,
        epoch: Ts<Epoch>,
        subepochs: bool,
    ) -> Result<bool, JsSchedulerError> {
        let node_id = item_id(&interner(), node, None)?;
        Ok(self.0.node_is_ready(&node_id, &epoch.to_rust()?, subepochs))
    }

    /// Check if a node has been either run or expired in the given epoch
    ///
    /// Like nodeIsReady, throws a `NotAddedError` if the node was not added.
    #[wasm_bindgen(js_name = nodeIsDone)]
    pub fn node_is_done(&self, node: String, epoch: Ts<Epoch>) -> Result<bool, JsSchedulerError> {
        let node_id = item_id(&interner(), node, None)?;
        Ok(self.0.node_is_done(&node_id, &epoch.to_rust()?))
    }

    pub fn done(
        &mut self,
        epoch: Ts<Epoch>,
        #[wasm_bindgen(js_name = nodeId)] node_id: String,
        signal: Option<String>,
        #[wasm_bindgen(js_name = withSignals)] with_signals: Option<bool>,
    ) -> Result<Vec<Ts<Epoch>>, JsSchedulerError> {
        let item = item_id(&interner(), node_id, signal)?;
        epochs_to_js(
            self.0
                .done(&epoch.to_rust()?, item, with_signals.unwrap_or(true))?,
        )
    }

    pub fn expire(
        &mut self,
        epoch: Ts<Epoch>,
        #[wasm_bindgen(js_name = nodeId)] node_id: String,
        signal: Option<String>,
        #[wasm_bindgen(js_name = withSignals)] with_signals: Option<bool>,
        #[wasm_bindgen(js_name = unlockOptionals)] unlock_optionals: Option<bool>,
    ) -> Result<Vec<Ts<Epoch>>, JsSchedulerError> {
        let item = item_id(&interner(), node_id, signal)?;
        epochs_to_js(self.0.expire(
            &epoch.to_rust()?,
            item,
            with_signals.unwrap_or(true),
            unlock_optionals.unwrap_or(true),
        )?)
    }

    #[wasm_bindgen(js_name = endEpoch)]
    pub fn end_epoch(&mut self, epoch: Ts<Epoch>) -> Result<Vec<Ts<Epoch>>, JsSchedulerError> {
        epochs_to_js(self.0.end_epoch(epoch.to_rust()?)?)
    }

    #[wasm_bindgen(js_name = hasCycle)]
    pub fn has_cycle(&self) -> bool {
        self.0.has_cycle()
    }

    pub fn generations(&self) -> Result<Vec<Ts<Generation>>, JsSchedulerError> {
        let interner = interner();
        Ok(self
            .0
            .generations()
            .iter()
            .map(|group| {
                Generation(
                    group
                        .iter()
                        .map(|id| interner.resolve(*id).node_id().to_owned())
                        .collect(),
                )
                .into_ts()
            })
            .collect::<Result<_, _>>()?)
    }

    #[wasm_bindgen(js_name = sourceNodes)]
    pub fn source_nodes(&self) -> Vec<String> {
        let interner = interner();
        self.0
            .source_nodes()
            .iter()
            .map(|id| interner.resolve(*id).node_id().to_owned())
            .collect()
    }

    #[wasm_bindgen(js_name = upstreamNodes)]
    pub fn upstream_nodes(&self, node: String) -> Result<Vec<String>, JsSchedulerError> {
        let interner = interner();
        let node_id = item_id(&interner, node, None)?;
        Ok(self
            .0
            .upstream_nodes(node_id)?
            .iter()
            .map(|id| interner.resolve(*id).node_id().to_owned())
            .collect())
    }

    #[wasm_bindgen(js_name = getEpochState)]
    pub fn get_epoch_state(&self, epoch: Ts<Epoch>) -> Result<Ts<SorterState>, JsSchedulerError> {
        let state = self.0.get_epoch_state(&epoch.to_rust()?)?;
        Ok(SorterState::from(state).into_ts()?)
    }

    #[wasm_bindgen(getter, js_name = epochLog)]
    pub fn epoch_log(&self) -> Vec<u32> {
        self.0.epoch_log().into_iter().collect()
    }

    #[wasm_bindgen(getter)]
    pub fn subepochs(&self) -> Result<Ts<Subepochs>, JsSchedulerError> {
        let mut subepochs = BTreeMap::new();
        for (epoch, subeps) in self.0.subepochs() {
            let key = js_sys::JSON::stringify(&epoch.into_ts()?.js_value())
                .expect("an epoch is plain JSON");
            subepochs.insert(String::from(key), subeps.iter().cloned().collect());
        }
        Ok(Subepochs(subepochs).into_ts()?)
    }

    #[wasm_bindgen(getter)]
    pub fn exhausted(&self) -> bool {
        self.0.exhausted
    }
}

impl From<sorter::SorterState> for SorterState {
    fn from(state: sorter::SorterState) -> Self {
        let interner = interner();
        let items = |ids: &rustc_hash::FxHashSet<ItemID>| -> Vec<Item> {
            ids.iter().map(|id| interner.resolve(*id).clone()).collect()
        };
        SorterState {
            ready: items(&state.ready),
            out: items(&state.out),
            done: items(&state.done),
            disabled: items(&state.disabled),
            ran: items(&state.ran),
            pending: items(&state.pending),
            npassedout: state.npassedout,
            nfinished: state.nfinished,
            info: state
                .info
                .into_iter()
                .map(|(id, rec)| NodeRec {
                    item: interner.resolve(id).clone(),
                    nqueue: rec.nqueue,
                    successors: rec
                        .successors
                        .iter()
                        .map(|id| interner.resolve(*id).clone())
                        .collect(),
                    predecessors: rec
                        .predecessors
                        .iter()
                        .map(|id| interner.resolve(*id).clone())
                        .collect(),
                    optional_predecessors: rec
                        .optional_predecessors
                        .iter()
                        .map(|(signal, slot)| OptionalPredecessor {
                            signal: interner.resolve(*signal).clone(),
                            slot: interner.resolve(*slot).clone(),
                        })
                        .collect(),
                    optional_successors: rec
                        .optional_successors
                        .iter()
                        .map(|id| interner.resolve(*id).clone())
                        .collect(),
                })
                .collect(),
        }
    }
}

fn epochs_to_js(epochs: Vec<Epoch>) -> Result<Vec<Ts<Epoch>>, JsSchedulerError> {
    Ok(epochs
        .iter()
        .map(|epoch| epoch.into_ts())
        .collect::<Result<_, _>>()?)
}

fn ready_nodes(
    interner: &Interner,
    ready: Vec<(Epoch, ItemID)>,
) -> Result<Vec<Ts<ReadyNode>>, JsSchedulerError> {
    Ok(ready
        .iter()
        .map(|(epoch, node)| {
            ReadyNode {
                epoch: epoch.clone(),
                node_id: interner.resolve(*node).node_id().to_owned(),
            }
            .into_ts()
        })
        .collect::<Result<_, _>>()?)
}

fn item_id(
    interner: &Interner,
    node_id: String,
    signal: Option<String>,
) -> Result<ItemID, CoreError> {
    let item = match signal {
        Some(signal) => Item::Signal(node_id, signal),
        None => Item::Node(node_id),
    };
    interner.get(&item).ok_or_else(|| {
        CoreError::NotAdded(format!("{item} was not added when creating the scheduler"))
    })
}

/// What the bindings throw
pub enum JsSchedulerError {
    /// From the scheduler: an `Error` named like the python exception
    Core(CoreError),
    /// An argument of the wrong shape, or a result that didn't serialize: a `TypeError`
    Shape(tsify::Error),
}

impl From<CoreError> for JsSchedulerError {
    fn from(err: CoreError) -> Self {
        JsSchedulerError::Core(err)
    }
}

impl From<tsify::Error> for JsSchedulerError {
    fn from(err: tsify::Error) -> Self {
        JsSchedulerError::Shape(err)
    }
}

impl From<&CoreError> for SchedulerErrorName {
    fn from(err: &CoreError) -> Self {
        match err {
            CoreError::AlreadyDone(_) => SchedulerErrorName::AlreadyDoneError,
            CoreError::NotAdded(_) => SchedulerErrorName::NotAddedError,
            CoreError::EpochExists(_) => SchedulerErrorName::EpochExistsError,
            CoreError::EpochCompleted(_) => SchedulerErrorName::EpochCompletedError,
            CoreError::SchedulerExhaustedError(_) => SchedulerErrorName::SchedulerExhaustedError,
            CoreError::Value(_) => SchedulerErrorName::ValueError,
        }
    }
}

impl From<JsSchedulerError> for JsValue {
    fn from(err: JsSchedulerError) -> JsValue {
        match err {
            JsSchedulerError::Core(err) => {
                let error = js_sys::Error::new(&err.to_string());
                // a unit variant's Debug form is its name, as it serializes to TS
                error.set_name(&format!("{:?}", SchedulerErrorName::from(&err)));
                error.into()
            }
            JsSchedulerError::Shape(err) => js_sys::TypeError::new(&err.to_string()).into(),
        }
    }
}
