use crate::FxIndexSet;
use std::fmt;
use std::sync::{Arc, LazyLock, RwLock, RwLockWriteGuard};

pub type ItemID = u32;

static INTERNER: LazyLock<RwLock<Arc<Interner>>> =
    LazyLock::new(|| RwLock::new(Arc::new(Interner::default())));

/// Get a read-only reference to the global python<->rust interner
/// Acquired the RwLock only within the function call, releasing it immediately.
/// See the top-level design docs for more details.
pub fn interner() -> Arc<Interner> {
    INTERNER
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Get a read/write reference to the global python<->rust interner,
/// holding the lock.
///
/// Update the interner by getting a new mutable Arc from it:
///
/// ```ignore
/// let mut interner_slot = interner_mut();
/// let interner = Arc::make_mut(&mut interner_slot);
/// ```
pub(crate) fn interner_mut() -> RwLockWriteGuard<'static, Arc<Interner>> {
    INTERNER
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// For use with Epoch - fast way to handle interned node_id -> int mappings
/// We assume that most of the time we are constructing Epochs in the context of a scheduler,
/// where all the node_ids will already be interned,
/// so all we need to do is get a read-only view into the interner.
/// To support random, python-like creation of Epochs, though,
/// we automatically intern node ids that haven't been:
/// if there are no other references to the interner,
/// as cheap as mutating the IndexMap. Otherwise, requires a copy.
pub(crate) fn resolve_or_intern_node(node_id: &str) -> ItemID {
    let item = Item::Node(node_id.to_string());
    if let Some(id) = interner().get(&item) {
        return id;
    }
    // take the lock and try to get again in case interned in the tiny race window
    let mut interner_slot = interner_mut();
    if let Some(id) = interner_slot.get(&item) {
        return id;
    }
    Arc::make_mut(&mut interner_slot).intern(item)
}

/// A graph item: either a node id, or a (node id, signal name) pair.
///
/// The native representation of `noob.types.NodeID | noob.types.NodeSignal`:
/// a `str` or a 2-tuple of `str` on the python side,
/// a string or a 2-element array of strings on the JS side.
#[derive(Clone, Debug, Hash, PartialEq, Eq)]
#[cfg_attr(feature = "python", derive(pyo3::IntoPyObject))]
#[cfg_attr(
    feature = "wasm",
    derive(serde::Serialize, tsify::Tsify),
    serde(untagged)
)]
pub enum Item {
    Node(String),
    /// A named event stream a node emits
    Signal(String, String),
    /// A named event stream a node may receive
    Slot(String, String),
}

impl Item {
    /// Whether an item is a signal.
    pub fn is_signal(&self) -> bool {
        matches!(self, Item::Signal { .. })
    }

    /// Whether an item is a slot.
    pub fn is_slot(&self) -> bool {
        matches!(self, Item::Slot { .. })
    }

    /// The node id: itself for nodes, the node part for signals
    pub fn node_id(&self) -> &str {
        match self {
            Item::Node(n) => n,
            Item::Signal(n, _) | Item::Slot(n, _) => n,
        }
    }
}

impl From<ItemID> for Item {
    fn from(id: ItemID) -> Self {
        let interner = interner();
        interner.resolve(id).to_owned()
    }
}

impl From<String> for Item {
    fn from(value: String) -> Self {
        Item::Node(value)
    }
}

impl From<&str> for Item {
    fn from(value: &str) -> Self {
        Item::Node(value.to_string())
    }
}

impl From<(String, String)> for Item {
    fn from(value: (String, String)) -> Self {
        Item::Signal(value.0, value.1)
    }
}

impl From<(&str, &str)> for Item {
    fn from(value: (&str, &str)) -> Self {
        Item::Signal(value.0.to_string(), value.1.to_string())
    }
}

impl fmt::Display for Item {
    /// Match the python repr: `'node'` for node ids (str repr),
    /// `('node', 'signal')` for signals (NodeSignal repr)
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Item::Node(n) => write!(f, "'{n}'"),
            Item::Signal(n, s) | Item::Slot(n, s) => write!(f, "('{n}', '{s}')"),
        }
    }
}

/// The interned id of the `("meta", "previous_epoch")` signal.
///
/// Stateful nodes depend on it so they can't run before their previous
/// epoch completes; the scheduler controls when it is marked done.
/// Every [`Interner`] interns it at construction, so it is always id 0.
pub const PREVIOUS_EPOCH: ItemID = 0;
pub const META_NODE: ItemID = 1;
/// "tube" - The marker that indicates the root of an epoch, Epoch(("tube", 0))
pub const TUBE_NODE: ItemID = 2;
/// "input"
pub const INPUT_NODE: ItemID = 3;
/// "assets"
pub const ASSETS_NODE: ItemID = 4;

/// The nodes that are part of the graph model but aren't real "nodes" per se,
/// but meta-constructs that constrain scheduling
pub const META_NODES: [ItemID; 5] = [
    PREVIOUS_EPOCH,
    META_NODE,
    TUBE_NODE,
    INPUT_NODE,
    ASSETS_NODE,
];

/// Interns [`Item`]s to dense `ItemID` ids shared by all sorters in a scheduler,
/// so that all graph algorithms operate on integers rather than strings.
#[derive(Clone, Debug)]
pub struct Interner {
    items: FxIndexSet<Item>,
}

impl Default for Interner {
    /// Start with the [`PREVIOUS_EPOCH`] signal interned, guaranteeing its id
    fn default() -> Self {
        let mut interner = Interner {
            items: FxIndexSet::default(),
        };
        interner.intern_signal("meta", "previous_epoch");
        interner.intern_node("tube");
        interner.intern_node("input");
        interner.intern_node("assets");
        interner
    }
}

impl Interner {
    pub fn intern(&mut self, item: Item) -> ItemID {
        self.items.insert_full(item).0 as ItemID
    }

    pub fn intern_node(&mut self, id: &str) -> ItemID {
        self.intern(Item::Node(id.to_owned()))
    }

    /// Intern both the (node, signal) tuple and the node within it.
    pub fn intern_signal(&mut self, node: &str, signal: &str) -> ItemID {
        let id = self.intern(Item::Signal(node.to_owned(), signal.to_owned()));
        self.intern_node(node);
        id
    }

    pub fn intern_slot(&mut self, node: &str, slot: &str) -> ItemID {
        let id = self.intern(Item::Slot(node.to_owned(), slot.to_owned()));
        self.intern_node(node);
        id
    }

    pub fn get(&self, item: &Item) -> Option<ItemID> {
        self.items.get_index_of(item).map(|i| i as ItemID)
    }

    /// Return an integer ItemId to the python string form
    /// Panics if no item is present in the interner
    pub fn resolve(&self, id: ItemID) -> &Item {
        self.items
            .get_index(id as usize)
            .expect("interner ids are never removed, and always added before they are resolved")
    }

    pub fn is_signal(&self, id: ItemID) -> bool {
        self.resolve(id).is_signal()
    }

    pub fn is_slot(&self, id: ItemID) -> bool {
        self.resolve(id).is_slot()
    }

    /// For a signal item, the interned id of its node part.
    /// For a node item, its own id.
    pub fn node_part(&self, id: ItemID) -> ItemID {
        let node = self.resolve(id).node_id().to_owned();
        self.get(&Item::Node(node)).unwrap()
    }
}

#[cfg(test)]
#[path = "tests/item.rs"]
mod tests;
