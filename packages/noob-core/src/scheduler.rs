use crate::epoch::Epoch;
use crate::exceptions::{CoreError, CoreResult};
use crate::item::{Interner, Item, ItemID, META_NODE, PREVIOUS_EPOCH, interner, interner_mut};
use crate::sorter::{EdgeRec, NodeFlags, Sorter, SorterState, generations};
use crate::{FxIndexMap, FxIndexSet};
use rustc_hash::{FxHashMap, FxHashSet};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::iter::once;
use std::sync::Arc;

const DEFAULT_EPOCH_LOG_LEN: u32 = 1000;

/// The thing that says what nodes run, when.
/// Coordinates a set of [Sorter]s, keyed by [noob_core::epoch::Epoch]s.
///
/// Typical use is to receive one from an instantiated (python) `Tube`,
/// and then to use one of its two iteration modes in a loop with the `update` method.
///
/// In general, for actions that can either take place in a specific epoch or any epoch,
/// the naming convention is something like
///
/// - {do_something} - in any epoch
/// - {do_something}_at - in a specific, given epoch.
///
/// the `_at` form is usually fallible since it's possible that the epoch has already been completed
/// or is otherwise invalid for the operation,
/// and the "any epoch" form is infallible and adds new epochs if necessary.
///
/// # Examples
///
/// ```rust
/// # use noob_core::exceptions::CoreError;
/// # use noob_core::scheduler::Scheduler;
/// # use noob_core::FxIndexMap;
/// # use noob_core::sorter::EdgeRec;
/// let mut scheduler = Scheduler::from_graph(
///     FxIndexMap::default(),
///     vec![
///         EdgeRec::from(("a", "a1", "b", "bslot")),
///         EdgeRec::from(("b", "b1", "c", "cslot")),
///     ]
/// )?;
///
/// let ep = scheduler.add_epoch();
/// let mut batches = scheduler.iter_epoch_at(ep)?;
/// while let Some(ready) = batches.next() {
///     for (epoch, node) in ready {
///         // in reality, call the node somehow and have events
///         // events = node_calling_thing()
///         // scheduler.update(events)
///         // for docs, just trivially mark done
///         batches.done(&epoch, node, true)?;
///     }
/// }
/// # Ok::<(), CoreError>(())
/// ```
pub struct Scheduler {
    /// Nodes specified in the tube definition
    nodes: FxIndexMap<String, NodeFlags>,
    /// Edges that define dependencies between nodes and slots.
    /// Bipartite node<->signal graph.
    edges: Vec<EdgeRec>,

    /// A frozen initial-state topo sorter to copy from
    template: Sorter,
    subgraph_templates: FxHashMap<ItemID, Sorter>,
    source_nodes: FxIndexSet<ItemID>,
    /// All the nodes and signals that we care about for updates -
    /// i.e. all those that are present in our template sorter
    pub(crate) graph_items: FxHashSet<ItemID>,
    /// Whether a graph is exhausted: i.e. in a new epoch, there are no nodes capable of running.
    pub exhausted: bool,

    /// Sorters for active epochs (dropped on completion)
    epochs: BTreeMap<Epoch, Sorter>,
    /// Buffer knowledge of completed epochs to support epochs running out of order
    /// while still being able to know whether an epoch has already ran
    /// for some window into the past
    epoch_log: BTreeSet<u32>,
    epoch_log_len: u32,

    next_epoch: u32,
    /// Mapping to all subepochs (at any depth) beneath they key epoch.
    subepochs: FxHashMap<Epoch, FxIndexSet<Epoch>>,
    /// cache - sets of graph items that are downstream from the key node
    subgraphs: FxHashMap<ItemID, FxIndexSet<ItemID>>,
    /// cache - the set of graph items that in the subgraph of the first key,
    /// but *not* downstream of the second.
    /// used for expiring items in subepochs when they are closed in a parent epoch,
    /// see `done_subepochs`
    ///
    /// Stored as a vec because it is deduplicated on construction and passed directly
    /// into the sorter's `mark_expired`.
    exclusive_subgraphs: FxHashMap<(ItemID, ItemID), Vec<ItemID>>,
}

impl Scheduler {
    pub fn from_graph(
        nodes: FxIndexMap<String, NodeFlags>,
        edges: Vec<EdgeRec>,
    ) -> CoreResult<Scheduler> {
        let mut slot = interner_mut();
        let interner = Arc::make_mut(&mut slot);
        let template = Sorter::from_graph(interner, &nodes, &edges)?;
        let graph_items = FxHashSet::from_iter(template.info.keys().cloned());
        let source_nodes = template.source_nodes();
        Ok(Scheduler {
            nodes,
            edges,
            template,
            subgraph_templates: FxHashMap::default(),
            source_nodes,
            graph_items,
            exhausted: false,
            epochs: BTreeMap::new(),
            epoch_log: BTreeSet::new(),
            epoch_log_len: DEFAULT_EPOCH_LOG_LEN,
            next_epoch: 0,
            subepochs: FxHashMap::default(),
            subgraphs: FxHashMap::default(),
            exclusive_subgraphs: FxHashMap::default(),
        })
    }

    /// After a node(s) emit a set of events, update the state of the scheduler,
    /// returning any epochs that were completed by the updates.
    ///
    /// This is the primary way that the scheduler should consume the results of processing:
    /// in a loop:
    /// - get available nodes
    /// - get their inputs from previously stored events
    /// - run them
    /// - store their values -> creating events
    /// - update the scheduler with events.
    pub fn update(&mut self, mut events: Vec<UpdateEvent>) -> CoreResult<Vec<Epoch>> {
        events.sort_by_key(|e| Reverse(e.epoch.n_segments()));
        let mut done_nodes: FxHashSet<(Epoch, ItemID)> = FxHashSet::default();
        let mut done_epochs: Vec<Epoch> = Vec::new();
        for e in events {
            if done_nodes.insert((e.epoch.clone(), e.node)) {
                // Exhaust first so `done` doesn't add successor epochs
                if e.exhausted {
                    self.exhaust(e.node)?;
                }

                match self.done(&e.epoch, e.node, false) {
                    Ok(mut epochs) if !epochs.is_empty() => {
                        done_epochs.append(&mut epochs);
                        continue;
                    }
                    Ok(_) => {}
                    Err(CoreError::AlreadyDone(_) | CoreError::NotAdded(_)) => {}
                    Err(e) => return Err(e),
                }
            }
            if let Some(signal) = e.signal {
                if e.no_event || e.exhausted {
                    done_epochs.append(&mut self.expire(&e.epoch, signal, true, true)?);
                } else {
                    done_epochs.append(&mut self.done(&e.epoch, signal, true)?);
                }
            }
        }
        Ok(done_epochs)
    }

    /// Add the next epoch, after the last highest created root epoch
    pub fn add_epoch(&mut self) -> Epoch {
        let this_epoch = Epoch::from(self.next_epoch);
        self.next_epoch += 1;
        self.init_graph(this_epoch.clone())
            .expect("Fresh epoch clones should only be Ok() or NotAdded if no stateful nodes are in the graph");
        this_epoch
    }

    /// Add a specific epoch, can fail if the epoch has already been created or completed
    /// If `epoch` is not a root epoch, dispatches to [Scheduler.add_subepoch]
    pub fn add_epoch_at(&mut self, epoch: impl Into<Epoch>) -> CoreResult<Epoch> {
        let epoch = epoch.into();
        if self.epochs.contains_key(&epoch) {
            Err(CoreError::EpochExists(epoch))
        } else if self.epoch_completed(&epoch) {
            Err(CoreError::EpochCompleted(epoch))
        } else {
            self.next_epoch = self.next_epoch.max(epoch.root() + 1);
            if epoch.is_root() {
                self.init_graph(epoch.clone())?;
            } else {
                self.init_subgraph(epoch.clone())?;
            }
            Ok(epoch)
        }
    }

    /// Add a subepoch consisting of a subgraph of the nodes that are
    /// downstream from the node that induced the epoch
    /// (the node id in the [Epoch.leaf]).
    ///
    /// The state of the graph items in the parent epoch is transferred
    /// to any nodes that also exist in the subepoch,
    /// and the node that induced the subepoch is expired in the parent.
    pub fn add_subepoch(&mut self, epoch: impl Into<Epoch>) -> CoreResult<Epoch> {
        let epoch = epoch.into();
        if self.epochs.contains_key(&epoch) {
            Err(CoreError::EpochExists(epoch))
        } else if self.epoch_completed(&epoch) {
            Err(CoreError::EpochCompleted(epoch))
        } else {
            self.init_subgraph(epoch.clone())?;
            Ok(epoch)
        }
    }

    /// Clone the topo sorter, add it to the epochs map, and mark previous epoch if completed
    fn init_graph(&mut self, epoch: Epoch) -> CoreResult<()> {
        let mut graph = self.template.clone();
        if epoch.root() == 0 || self.epoch_completed(&Epoch::from(epoch.root() - 1)) {
            let interner = interner();
            match graph.done(&interner, &[PREVIOUS_EPOCH]) {
                Ok(()) | Err(CoreError::NotAdded(_)) => {}
                Err(e) => return Err(e),
            }
        }

        if graph.is_active() {
            self.epochs.insert(epoch, graph);
        } else if epoch.is_root() {
            // right in the trash.
            // could be optimized since we can know in advance if the template is trivial,
            // but avoiding overengineering until a real perf need arises
            self.epoch_log.insert(epoch.root);
        }

        Ok(())
    }

    fn init_subgraph(&mut self, epoch: Epoch) -> CoreResult<()> {
        let Some(immediate_parent) = epoch.parent() else {
            return Err(CoreError::Value(format!(
                "Cannot create a subepoch for root epoch {epoch}"
            )));
        };
        let node_id = epoch
            .leaf()
            .expect("parent() returned Some, so path is not empty")
            .node;

        let mut subgraph = self.get_subgraph_template(node_id)?;
        let parent = match self.epochs.get(&immediate_parent) {
            Some(parent) => parent,
            None => {
                if !immediate_parent.is_root() {
                    self.init_subgraph(immediate_parent.clone())?;
                } else {
                    self.init_graph(immediate_parent.clone())?;
                }
                self.epochs
                    .get(&immediate_parent)
                    .expect("Epoch was just created")
            }
        };

        // update the subgraph to match the parent state
        // mark any nodes that are completed in the parent as completed in the subepoch
        // EXCEPT don't expire the node that induced the subepoch or its signals -
        // we expect that the subepoch is typically created during an `update` call
        // where we'll be handling done or expiredness of the signals separately.

        let mut exclude_current = parent
            .signals
            .get(&node_id)
            .cloned()
            .unwrap_or(FxIndexSet::default());
        exclude_current.insert(node_id);
        let subgraph_keys: Vec<ItemID> = subgraph.info.keys().copied().collect();
        for parent_dep in subgraph_keys {
            if parent.ran.contains(&parent_dep) {
                let interner = interner();
                subgraph.done(&interner, &[parent_dep])?;
            } else if parent.done.contains(&parent_dep) && !exclude_current.contains(&parent_dep) {
                let interner = interner();
                subgraph.mark_expired(&interner, &[parent_dep], false);
            } else if parent.out.contains(&parent_dep) {
                subgraph.mark_out(&FxIndexSet::from_iter([parent_dep]));
            }
        }

        let done_in_parent = parent.done.contains(&node_id);

        for parent_ep in epoch.parents() {
            self.subepochs
                .entry(parent_ep)
                .or_default()
                .insert(epoch.clone());
        }

        self.epochs.insert(epoch, subgraph);

        // a node inducing subepochs expires the node in the (immediate) parent epoch
        if !done_in_parent {
            self.expire(&immediate_parent, node_id, false, false)?;
        }

        Ok(())
    }

    /// Get or make a cached subgraph template
    fn get_subgraph_template(&mut self, node_id: ItemID) -> CoreResult<Sorter> {
        if let Some(template) = self.subgraph_templates.get(&node_id) {
            Ok(template.clone())
        } else {
            let (nodes, edges) = {
                let interner = interner();
                let node_name = match interner.resolve(node_id) {
                    Item::Node(node_name) => node_name,
                    Item::Signal(_, _) | Item::Slot(_, _) => {
                        return Err(CoreError::Value(
                            "Subgraphs can only be created by nodes".to_string(),
                        ));
                    }
                };

                let downstream = downstream_nodes(&self.edges, node_name, &FxIndexSet::default());
                let nodes: FxIndexMap<String, NodeFlags> = downstream
                    .iter()
                    .copied()
                    .filter(|n| self.nodes.contains_key(*n))
                    .map(|n| (String::from(n), *self.nodes.get(n).unwrap()))
                    .collect();
                let edges: Vec<EdgeRec> = self
                    .edges
                    .iter()
                    .filter(|e| downstream.contains(e.target_node.as_str()))
                    .cloned()
                    .collect();
                (nodes, edges)
            };
            let mut slot = interner_mut();
            let interner = Arc::make_mut(&mut slot);
            let subgraph = Sorter::from_graph(interner, &nodes, &edges)?;
            self.subgraph_templates.insert(node_id, subgraph.clone());
            Ok(subgraph)
        }
    }

    /// Create an iterator for ready events in the active epoch and its subepochs
    pub fn iter_epoch(&mut self) -> EpochIter<'_> {
        let epoch = self
            .epochs
            .iter()
            .find(|(_, sorter)| sorter.is_active())
            .map(|(epoch, _)| epoch.clone())
            .unwrap_or_else(|| self.add_epoch());

        EpochIter {
            scheduler: self,
            epoch,
        }
    }

    /// Create an iterator for ready events in the given epoch and its subepochs,
    /// creating it if it doesn't exist.
    pub fn iter_epoch_at(&mut self, epoch: impl Into<Epoch>) -> CoreResult<EpochIter<'_>> {
        let epoch = epoch.into();
        if self.epoch_completed(&epoch) {
            return Err(CoreError::EpochCompleted(epoch));
        }
        if !self.epochs.contains_key(&epoch) {
            if self.exhausted {
                return Err(CoreError::SchedulerExhaustedError(
                    "Scheduler is exhausted!".to_string(),
                ));
            }
            self.add_epoch_at(epoch.clone())?;
        }
        Ok(EpochIter {
            scheduler: self,
            epoch,
        })
    }

    /// Create and iterator that iterates over all ready events until there are no more left,
    /// in any epoch.
    pub fn iter_ready(&mut self) -> ReadyIter<'_> {
        if !self.is_active() && !self.exhausted {
            self.add_epoch();
        }
        ReadyIter { scheduler: self }
    }

    /// Is the scheduler active in any epoch?
    pub fn is_active(&self) -> bool {
        self.epochs.values().any(|sorter| sorter.is_active())
    }

    /// The lowest root epoch that is active, directly or via subepochs -
    /// python's `iter_epoch` no-arg resolution (scheduler.py:111-120)
    pub fn first_active_epoch(&self) -> Option<Epoch> {
        self.epochs
            .keys()
            .map(|epoch| Epoch::from(epoch.root()))
            .find(|root| self.is_active_at(root))
    }

    /// Is the scheduler active in a specific epoch?
    pub fn is_active_at(&self, epoch: &Epoch) -> bool {
        self.epochs
            .get(epoch)
            .is_some_and(|sorter| sorter.is_active())
            || self
                .subepochs
                .get(epoch)
                .is_some_and(|subeps| subeps.iter().any(|subep| self.is_active_at(subep)))
    }

    /// Get nodes that are ready in any epoch
    /// This and get_ready_at are not preferred calling patterns,
    /// as they require a continual check of epoch completion
    /// rather than just iterating, which also naturally closes.
    /// They are public only within the crate to expose them to the bindings,
    /// but prefer the iterators.
    pub(crate) fn get_ready(&mut self) -> Vec<(Epoch, ItemID)> {
        let interner = interner();
        self.epochs
            .iter_mut()
            .flat_map(|(epoch, graph)| {
                graph
                    .get_ready(&interner)
                    .into_iter()
                    .map(|ready| (epoch.clone(), ready))
            })
            .collect()
    }

    /// Get nodes that are ready in a specific epoch.
    /// See the note in [Scheduler.get_ready]
    pub(crate) fn get_ready_at(&mut self, epoch: &Epoch) -> Vec<(Epoch, ItemID)> {
        let interner = interner();
        let epochs: Vec<&Epoch> = match self.subepochs.get(epoch) {
            Some(epochs) => {
                let mut epoch_vec: Vec<&Epoch> = epochs.iter().collect();
                epoch_vec.push(epoch);
                epoch_vec.sort();
                epoch_vec
            }
            None => vec![epoch],
        };

        epochs
            .into_iter()
            .filter_map(|e| {
                let sorter = self.epochs.get_mut(e)?;
                Some(
                    sorter
                        .get_ready(&interner)
                        .into_iter()
                        .map(|node| (e.clone(), node)),
                )
            })
            .flatten()
            .collect()
    }

    /// Mark a node or signal as having been run to completion in a given epoch.
    /// If `with_signals` is passed and `item` is a node,
    /// and signals belonging to the node will also be marked done.
    ///
    /// Special care has to be taken when handling subepochs -
    /// creating subepochs by marking a node as done in a subep
    /// does not necessarily handle expiring the signals of the node in the parent epoch.
    /// Handle the parent epoch state explicitly.
    /// (The preferred interface for downstream use is to update the scheduler from events,
    /// rather than directly marking nodes done)
    pub fn done(
        &mut self,
        epoch: &Epoch,
        item: ItemID,
        with_signals: bool,
    ) -> CoreResult<Vec<Epoch>> {
        if self.epoch_completed(epoch) {
            // TODO: debug logging
            return Ok(Vec::new());
        }

        if !self.epochs.contains_key(epoch) {
            if self.exhausted {
                return Ok(Vec::new());
            }
            self.add_epoch_at(epoch.clone())?;
        }
        let graph = self.epochs.get_mut(epoch).expect("Epoch was just added");
        {
            let interner = interner();
            match graph.done(&interner, &[item]) {
                Err(CoreError::AlreadyDone(_))
                    if self.subepochs.get(epoch).is_some_and(|s| !s.is_empty()) => {}
                other => other?,
            }
        }

        self.done_subepochs(epoch, item)?;

        let graph = self.epochs.get_mut(epoch).expect("Epoch was just added");
        {
            let interner = interner();
            if !interner.is_signal(item)
                && with_signals
                && let Some(signals) = graph.signals.get(&item)
            {
                let signals: Vec<ItemID> = signals.difference(&graph.done).copied().collect();
                graph.done(&interner, &signals)?;
            }
        }

        for parent in epoch.parents() {
            // parents are only ever garbage collected when they are the root,
            // and the root is always active while any of its subepochs are.
            // so we always have parent graphs created (because adding the subepoch graph creates them)
            // and they haven't been removed (because this subepoch graph would have been removed)
            let parent_graph = self
                .epochs
                .get_mut(&parent)
                .expect("Subepoch parents should always be active while subepochs are");
            parent_graph.mark_expired(&interner(), &[item], false);
        }

        // Eagerly add the next epoch whenever the source nodes in a root epoch are done -
        // for async/multi-epoch runners,
        // this allows nodes to run as soon as they are topologically available.
        if !self.exhausted
            && epoch.is_root()
            && self.source_nodes.contains(&item)
            && self.sources_finished(epoch)
        {
            let next = epoch + 1;
            if !self.epochs.contains_key(&next) && !self.epoch_completed(&next) {
                self.add_epoch_at(next)?;
            }
        }

        if !self.is_active_at(epoch) {
            return self.end_epoch(epoch.clone());
        }

        Ok(Vec::new())
    }

    /// Called when a node in a parent epoch is marked done -
    /// mark the node done in all subepochs,
    /// but ensure that nodes that are exclusively downstream of this node
    /// (i.e. no dependencies on nodes within the mapped subepoch)
    /// are removed from the graph.
    ///
    /// This is to support gather-like operations from non-gather nodes in 3rd party tubes:
    /// nodes downstream of both this node and other nodes in the subepoch run in subepochs,
    /// but nodes that are exclusively downstream of this node only run in the parent epoch
    fn done_subepochs(&mut self, epoch: &Epoch, item: ItemID) -> CoreResult<()> {
        let interner = interner();
        let Some(subepochs) = self.subepochs.get(epoch) else {
            return Ok(());
        };
        if subepochs.is_empty() {
            return Ok(());
        };
        let node_part = interner.node_part(item);

        let our_subgraph = self
            .subgraphs
            .entry(node_part)
            .or_insert_with(|| Self::make_subgraph(&interner, &self.edges, node_part));

        for subepoch in subepochs.iter() {
            let Some(sorter) = self.epochs.get_mut(subepoch) else {
                continue;
            };
            if sorter.ran.contains(&item) || !sorter.info.contains_key(&item) {
                continue;
            }
            if sorter.done.contains(&item) {
                sorter.resurrect(&interner, &[item])?;
            }

            sorter.done(&interner, &[item])?;

            let leaf = subepoch
                .leaf()
                .expect("Subepochs always have leaf nodes defined")
                .node;
            let exclusive_subgraph = self
                .exclusive_subgraphs
                .entry((node_part, leaf))
                .or_insert_with(|| {
                    Self::make_exclusive_subgraph(
                        &interner,
                        our_subgraph,
                        &self.edges,
                        node_part,
                        leaf,
                    )
                });

            sorter.mark_expired(&interner, exclusive_subgraph, true);
        }
        Ok(())
    }

    /// utility for done_subepochs
    /// create a ItemID'd version of the downstream nodes from a graph item
    fn make_subgraph(interner: &Interner, edges: &[EdgeRec], item: ItemID) -> FxIndexSet<ItemID> {
        let node_str = interner.resolve(item).node_id().to_owned();
        let subgraph = downstream_nodes(edges, &node_str, &FxIndexSet::default());
        subgraph
            .iter()
            .map(|n| interner.get(&Item::Node(n.to_string())).unwrap())
            .collect()
    }

    /// utility for done_subepochs
    /// set(item_subgraph) - set(excluded_subgraph)
    /// finds the nodes that are in the penumbra of the subgraph (induced by item)
    /// but *not* in the penumbra of the excluded item.
    fn make_exclusive_subgraph(
        interner: &Interner,
        subgraph: &FxIndexSet<ItemID>,
        edges: &[EdgeRec],
        item: ItemID,
        excluded: ItemID,
    ) -> Vec<ItemID> {
        let node_str = interner.resolve(item).node_id().to_owned();
        let subep_name = interner.resolve(excluded).node_id().to_owned();
        let downstream = downstream_nodes(
            edges,
            &subep_name,
            &FxIndexSet::from_iter([node_str.as_str()]),
        );
        let downstream_ids: FxIndexSet<ItemID> = downstream
            .iter()
            .map(|n| interner.get(&Item::Node(n.to_string())).unwrap())
            .collect();
        subgraph
            .difference(&downstream_ids)
            .filter(|n| **n != item)
            .copied()
            .collect()
    }

    /// The collection of nodes and signals that influence a node's readiness:
    /// both direct predecessors,
    /// and any predecessors that might reach us through a chain of optional dependencies.
    pub fn upstream_nodes(&self, node: ItemID) -> CoreResult<FxHashSet<ItemID>> {
        if let Some(info) = self.template.info.get(&node) {
            let interner = interner();
            Ok(self
                .template
                .info
                .iter()
                .filter(|(_, node_info)| {
                    node_info
                        .optional_successors
                        .iter()
                        .any(|successor| interner.node_part(*successor) == node)
                })
                .map(|(id, _)| id)
                .chain(info.predecessors.iter())
                .copied()
                .map(|id| interner.node_part(id))
                .filter(|id| *id != META_NODE)
                .collect())
        } else {
            Err(CoreError::NotAdded(format!("Node {node} was not added")))
        }
    }

    /// Mark a node as having been completed without any result,
    /// without making its successors ready,
    /// effectively canceling the tree of obligate nodes beneath it.
    pub fn expire(
        &mut self,
        epoch: &Epoch,
        item: ItemID,
        with_signals: bool,
        unlock_optionals: bool,
    ) -> CoreResult<Vec<Epoch>> {
        let interner = interner();
        let mut events: Vec<Epoch> = Vec::new();
        if self.epoch_completed(epoch) {
            // TODO: debug logging
            return Ok(Vec::new());
        }

        if !self.epochs.contains_key(epoch) {
            self.add_epoch_at(epoch.clone())?;
        }

        let graph = self.epochs.get_mut(epoch).expect("Epoch was just added");
        graph.mark_expired(&interner, &[item], unlock_optionals);

        if !interner.is_signal(item)
            && with_signals
            && let Some(signals) = graph.signals.get(&item)
        {
            let signals = signals.clone();
            for signal in signals {
                events.append(&mut self.expire(epoch, signal, with_signals, unlock_optionals)?);
            }
        }

        // if a node that *did not induce* the subepochs is expired,
        // it expires itself in subepochs.
        if let Some(subeps) = self.subepochs.get(epoch) {
            let node = interner.node_part(item);
            let subeps: Vec<Epoch> = subeps
                .iter()
                .filter(|ep| {
                    ep.leaf().expect("Subepochs always have nodes defined").node != node
                        && self.epochs.contains_key(ep)
                })
                .cloned()
                .collect();
            for subep in subeps {
                events.append(&mut self.expire(&subep, item, with_signals, unlock_optionals)?);
            }
        }

        // end the epoch if it's over, don't double-tap in case expiring subepochs ended this epoch
        if !self.is_active_at(epoch) && !self.epoch_completed(epoch) {
            events.append(&mut self.end_epoch(epoch.clone())?);
        }

        Ok(events)
    }

    /// Mark a node as having been exhausted:
    /// Unlike expired nodes, which did run but emitted no event,
    /// Exhausted nodes can't be run any more, ever - e.g. a generator that emitted StopIteration.
    /// This does *not necessarily* mean that *no* nodes can run in a tube:
    /// e.g. nodes that don't depend on the exhausted node can continue to run,
    /// and nodes that do depend on it but have previous events banked up run those to completion.
    ///
    /// Exhausted nodes are marked as disabled and the topo sorter template is rebuilt.
    ///
    /// Calls [Scheduler.done] after the node is marked as exhausted
    /// so the current epoch can be completed (the signals will be marked as expired)
    fn exhaust(&mut self, item: ItemID) -> CoreResult<()> {
        self.disable(item);

        self.template = {
            let mut slot = interner_mut();
            let interner = Arc::make_mut(&mut slot);
            Sorter::from_graph(interner, &self.nodes, &self.edges)?
        };

        self.exhausted = self.template.exhausted;
        Ok(())
    }

    fn disable(&mut self, item: ItemID) {
        let interner = interner();
        let node_str = interner.resolve(item).node_id();
        if let Some(node_flags) = self.nodes.get_mut(node_str) {
            node_flags.enabled = false;
        } else {
            self.nodes.insert(
                node_str.to_owned(),
                NodeFlags {
                    enabled: false,
                    stateful: None,
                },
            );
        }
    }

    /// Declare that an epoch has been completed,
    /// performing bookkeeping, cleanup, and emitting the epoch completion meta event in python.
    /// Only root epochs cause epoch sorters to be dropped -
    /// a parent epoch is not completed until all of its subepochs are,
    /// and the completion of a parent epoch means that all its subepochs are completed.
    pub fn end_epoch(&mut self, epoch: impl Into<Epoch>) -> CoreResult<Vec<Epoch>> {
        let epoch = epoch.into();
        // signal this epoch has been completed to any successive epochs
        // we create root epoch graphs here -
        // the most common place to do so for tubes with stateful nodes.
        // epochs are created elsewhere when explicitly iterating epochs with `iter_epoch`
        // or when we receive out of order events e.g. in `update`
        let mut events: Vec<Epoch> = Vec::new();
        let next = &epoch + 1;
        if !self.exhausted
            && next.is_root()
            && !self.epochs.contains_key(&next)
            && !self.epoch_completed(&next)
        {
            self.add_epoch_at(next.clone())?;
        }

        // Mark this epoch done to unlock stateful nodes in successor epoch
        if epoch.is_root() || self.epochs.contains_key(&next) {
            match self.done(&next, PREVIOUS_EPOCH, false) {
                Ok(mut ended) => events.append(&mut ended),
                Err(
                    CoreError::AlreadyDone(_)
                    | CoreError::NotAdded(_)
                    | CoreError::EpochCompleted(_),
                ) => {}
                Err(e) => return Err(e),
            }
        }

        // Log the epoch as completed
        if epoch.is_root() {
            self.epoch_log.insert(epoch.root());
            if self.epoch_log.len() > self.epoch_log_len as usize {
                self.epoch_log.pop_first();
            }

            if let Some(subeps) = self.subepochs.remove(&epoch) {
                for subep in subeps {
                    self.epochs.remove(&subep);
                }
            }
            self.epochs.remove(&epoch);
        } else {
            let parent = epoch
                .parent()
                .expect("Epochs with more than 1 segment always have a parent");
            if !self.is_active_at(&parent) {
                events.append(&mut self.end_epoch(parent)?);
            }
        }

        events.push(epoch);
        Ok(events)
    }

    /// Whether all nodes that have no dependencies, or "source" nodes,
    /// have been finished (either expired or done) in a given epoch.
    /// When all the sources are completed in a (root) epoch,
    /// then the successor epoch is created, as that would be the earliest
    /// that any nodes within it could run, if stateless.
    pub(crate) fn sources_finished(&self, epoch: &Epoch) -> bool {
        if self.epoch_completed(epoch) {
            return true;
        }
        self.epochs
            .get(epoch)
            .is_some_and(|sorter| self.source_nodes.is_subset(&sorter.done))
    }

    /// Whether the given epoch and all of its subepochs have been completed.
    pub fn epoch_completed(&self, epoch: &Epoch) -> bool {
        match self.epoch_log.first() {
            None => false,
            Some(first) => {
                (&epoch.root() < first || self.epoch_log.contains(&epoch.root()))
                    && !self.epochs.contains_key(epoch)
            }
        }
    }

    /// Check if a node is ready without marking it as out
    pub fn node_is_ready(&self, node: &ItemID, epoch: &Epoch, subepochs: bool) -> bool {
        if subepochs && let Some(subeps) = self.subepochs.get(epoch) {
            subeps.iter().chain(once(epoch)).any(|epoch| {
                self.epochs
                    .get(epoch)
                    .is_some_and(|sorter| sorter.ready.contains(node))
            })
        } else {
            self.epochs
                .get(epoch)
                .is_some_and(|sorter| sorter.ready.contains(node))
        }
    }

    /// Whether the node is done (expired or ran) in an epoch and all of its subepochs
    pub fn node_is_done(&self, node: &ItemID, epoch: &Epoch) -> bool {
        if self.epoch_completed(epoch) {
            return true;
        }

        if let Some(subepochs) = self.subepochs.get(epoch) {
            subepochs.iter().chain(once(epoch)).all(|epoch| {
                self.epochs
                    .get(epoch)
                    .is_some_and(|sorter| sorter.done.contains(node))
            })
        } else {
            self.epochs
                .get(epoch)
                .is_some_and(|sorter| sorter.done.contains(node))
        }
    }

    pub fn has_cycle(&self) -> bool {
        self.template.find_cycle().is_some()
    }

    /// Topological generations of the sorter:
    /// sets of graph items that would be yielded if all of the items in the preceding generation were marked done.
    pub fn generations(&self) -> Vec<Vec<ItemID>> {
        generations(self.template.clone(), &interner())
    }

    /// Any nodes that have no dependencies within the graph.
    pub fn source_nodes(&self) -> FxIndexSet<ItemID> {
        self.source_nodes.clone()
    }

    /// Clone of the internal log of epochs used to track completed epochs,
    /// since epochs can be completed out of order.
    pub fn epoch_log(&self) -> BTreeSet<u32> {
        self.epoch_log.clone()
    }

    /// Clone of the internal mapping between an epoch and any subepochs it has (at any depth)
    pub fn subepochs(&self) -> FxHashMap<Epoch, FxIndexSet<Epoch>> {
        self.subepochs.clone()
    }

    /// Get the state of a sorter for a given epoch
    /// Extremely expensive, clones everything
    /// only to be used when debugging
    pub fn get_epoch_state(&self, epoch: &Epoch) -> CoreResult<SorterState> {
        let Some(sorter) = self.epochs.get(epoch) else {
            return Err(CoreError::NotAdded(format!("Epoch {epoch} does not exist")));
        };
        Ok(sorter.clone_state())
    }
}

/// Iterator for ready events within an epoch and its subepochs.
/// Since the scheduler itself can't be mutably borrowed across iterations,
/// creates a proxy iterator object with methods for updating the scheduler.
///
/// Note that since iterating an epoch also iterates events from its subepochs,
/// the epoch returned during iteration must be used when fetching the relevant inputs to run a node,
/// and used when calling the `done` and `expire` methods -
/// don't just recycle the epoch passed when starting iteration.
///
/// # Examples
///
/// ```rust
/// # use noob_core::exceptions::CoreError;
/// # use noob_core::scheduler::Scheduler;
/// # use noob_core::FxIndexMap;
/// # use noob_core::sorter::EdgeRec;
/// let mut scheduler = Scheduler::from_graph(
///     FxIndexMap::default(),
///     vec![
///         EdgeRec::from(("a", "a1", "b", "bslot")),
///         EdgeRec::from(("b", "b1", "c", "cslot")),
///     ]
/// )?;
///
/// let ep = scheduler.add_epoch();
/// let mut batches = scheduler.iter_epoch_at(ep)?;
/// while let Some(ready) = batches.next() {
///     for (epoch, node) in ready {
///         // in reality, actually do something
///         // events = call_the_node()
///         batches.done(&epoch, node, true)?;
///     }
/// }
/// # Ok::<(), CoreError>(())
/// ```
pub struct EpochIter<'a> {
    scheduler: &'a mut Scheduler,
    epoch: Epoch,
}

impl EpochIter<'_> {
    /// Call [Scheduler.done]
    pub fn done(
        &mut self,
        epoch: &Epoch,
        item: ItemID,
        with_signals: bool,
    ) -> CoreResult<Vec<Epoch>> {
        self.scheduler.done(epoch, item, with_signals)
    }

    /// Call [Scheduler.expire]
    pub fn expire(
        &mut self,
        epoch: &Epoch,
        item: ItemID,
        with_signals: bool,
        unlock_optionals: bool,
    ) -> CoreResult<Vec<Epoch>> {
        self.scheduler
            .expire(epoch, item, with_signals, unlock_optionals)
    }
}

impl Iterator for EpochIter<'_> {
    type Item = Vec<(Epoch, ItemID)>;
    fn next(&mut self) -> Option<Self::Item> {
        if !self.scheduler.is_active_at(&self.epoch) {
            None
        } else {
            Some(self.scheduler.get_ready_at(&self.epoch))
        }
    }
}

/// Iterator over all nodes in any epoch that are ready.
/// Ends iteration when no remaining nodes are available in any epoch,
/// but since usually between calls to `next` the graph is advanced,
/// callers have to implement breaking iteration themselves.
pub struct ReadyIter<'a> {
    scheduler: &'a mut Scheduler,
}

impl ReadyIter<'_> {
    /// Call [Scheduler.done]
    pub fn done(
        &mut self,
        epoch: &Epoch,
        item: ItemID,
        with_signals: bool,
    ) -> CoreResult<Vec<Epoch>> {
        self.scheduler.done(epoch, item, with_signals)
    }

    /// Call [Scheduler.expire]
    pub fn expire(
        &mut self,
        epoch: &Epoch,
        item: ItemID,
        with_signals: bool,
        unlock_optionals: bool,
    ) -> CoreResult<Vec<Epoch>> {
        self.scheduler
            .expire(epoch, item, with_signals, unlock_optionals)
    }
}

impl Iterator for ReadyIter<'_> {
    type Item = Vec<(Epoch, ItemID)>;
    fn next(&mut self) -> Option<Self::Item> {
        let ready = self.scheduler.get_ready();
        if ready.is_empty() { None } else { Some(ready) }
    }
}

/// A single event emitted by a node, to update the scheduler state from,
/// with its node and signal interned.
pub struct UpdateEvent {
    pub epoch: Epoch,
    pub node: ItemID,
    pub signal: Option<ItemID>,
    pub no_event: bool,
    pub exhausted: bool,
}

/// Compute all the nodes downstream (that depend on) a given node.
pub fn downstream_nodes<'a>(
    edges: &'a [EdgeRec],
    node: &'a str,
    exclude: &FxIndexSet<&str>,
) -> FxIndexSet<&'a str> {
    let adjacency: FxIndexMap<&str, Vec<&str>> =
        edges.iter().fold(FxIndexMap::default(), |mut adj, edge| {
            adj.entry(edge.source_node.as_str())
                .or_default()
                .push(edge.target_node.as_str());
            adj
        });

    let mut downstream: FxIndexSet<&'a str> = FxIndexSet::from_iter(vec![node]);
    let mut queue = vec![node];
    while let Some(current) = queue.pop() {
        if let Some(successors) = adjacency.get(current) {
            for successor in successors {
                if !downstream.contains(successor) && !exclude.contains(*successor) {
                    downstream.insert(successor);
                    queue.push(successor);
                }
            }
        }
    }
    downstream
}

#[cfg(test)]
#[path = "tests/scheduler.rs"]
mod tests;
