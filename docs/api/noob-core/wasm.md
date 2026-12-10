# `mod wasm`

:::::::{rust:module} noob_core::wasm
:index: 0
:vis: pub

  :::
  JS bindings for the scheduler, for the `wasm` feature, published as `@noob-js/core/scheduler`.
  
  The JS counterpart of `python`: the same methods, named in camelCase. Arguments and results are
  plain JS values: objects, and epochs in the array form python's messages use. They're declared
  as the Rust types below: tsify derives their TypeScript declarations and converts them with
  serde, inside each method via `Ts<T>`.
  Errors are JS `Error`s named like the python exceptions (see [SchedulerErrorName]),
  or a `TypeError` for an argument of the wrong shape.
  
  Where it differs from python's `noob_core.Scheduler`, besides camelCase names:
  - nodes are the tube specification's `nodes`, and edges, events and ready nodes are objects,
    rather than tuples - this is because tsify makes this a bit more elegant than pyo3
  - epochs are plain values rather than an `Epoch` class, so epoch arithmetic
    (parents, subepochs) isn't here;
  - a malformed epoch is a `TypeError`, where python raises a `ValueError`;
  - `subepochs` is keyed by each epoch's `EpochKey` (its JSON) rather than by the epoch,
    because JS compares object keys by identity; `epochLog` is a `Uint32Array` rather than a set;
  - `getEpochState`'s `info` is a list of node records, each naming its `item`,
    rather than a dict keyed by item.
  :::
:::{rust:use} noob_core::wasm
:used_name: self

:::
:::{rust:use} noob_core
:used_name: crate

:::
:::{rust:use} noob_core::FxIndexMap
:used_name: FxIndexMap

:::
:::{rust:use} noob_core::epoch::Epoch
:used_name: Epoch

:::
:::{rust:use} noob_core::exceptions::CoreError
:used_name: CoreError

:::
:::{rust:use} noob_core::item::Interner
:used_name: Interner

:::
:::{rust:use} noob_core::item::Item
:used_name: Item

:::
:::{rust:use} noob_core::item::ItemID
:used_name: ItemID

:::
:::{rust:use} noob_core::item::interner
:used_name: interner

:::
:::{rust:use} noob_core::scheduler::Scheduler
:used_name: Scheduler

:::
:::{rust:use} noob_core::scheduler::UpdateEvent
:used_name: UpdateEvent

:::
:::{rust:use} noob_core::sorter::EdgeRec
:used_name: EdgeRec

:::
:::{rust:use} noob_core::sorter::NodeFlags
:used_name: NodeFlags

:::
:::{rust:use} noob_core::sorter
:used_name: sorter

:::
:::{rust:use} serde::Deserialize
:used_name: Deserialize

:::
:::{rust:use} serde::Serialize
:used_name: Serialize

:::
:::{rust:use} std::collections::BTreeMap
:used_name: BTreeMap

:::
:::{rust:use} tsify::Ts
:used_name: Ts

:::
:::{rust:use} tsify::Tsify
:used_name: Tsify

:::

:::{rubric} Enums
:::

::::::{rust:enum} noob_core::wasm::JsSchedulerError
:index: 1
:vis: pub
:layout: [{"type":"keyword","value":"enum"},{"type":"space"},{"type":"name","value":"JsSchedulerError"}]

  :::
  What the bindings throw
  :::
:::::{rust:struct} noob_core::wasm::JsSchedulerError::Core
:index: 2
:vis: pub
:toc: Core
:layout: [{"type":"name","value":"Core"},{"type":"punctuation","value":"("},{"type":"link","value":"CoreError","target":"CoreError"},{"type":"punctuation","value":")"}]

  :::
  From the scheduler: an `Error` named like the python exception
  :::
:::::
:::::{rust:struct} noob_core::wasm::JsSchedulerError::Shape
:index: 2
:vis: pub
:toc: Shape
:layout: [{"type":"name","value":"Shape"},{"type":"punctuation","value":"("},{"type":"link","value":"tsify","target":"tsify"},{"type":"punctuation","value":"::"},{"type":"name","value":"Error"},{"type":"punctuation","value":")"}]

  :::
  An argument of the wrong shape, or a result that didn't serialize: a `TypeError`
  :::
:::::

:::{rubric} Traits implemented
:::

:::::{rust:impl} noob_core::wasm::JsSchedulerError::From
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"impl"},{"type":"space"},{"type":"link","value":"From","target":"From"},{"type":"punctuation","value":"<"},{"type":"link","value":"CoreError","target":"CoreError"},{"type":"punctuation","value":">"},{"type":"space"},{"type":"keyword","value":"for"},{"type":"space"},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"}]
:toc: impl From for JsSchedulerError

  :::
  :::
:::::
:::::{rust:impl} noob_core::wasm::JsSchedulerError::From
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"impl"},{"type":"space"},{"type":"link","value":"From","target":"From"},{"type":"punctuation","value":"<"},{"type":"link","value":"tsify","target":"tsify"},{"type":"punctuation","value":"::"},{"type":"name","value":"Error"},{"type":"punctuation","value":">"},{"type":"space"},{"type":"keyword","value":"for"},{"type":"space"},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"}]
:toc: impl From for JsSchedulerError

  :::
  :::
:::::
::::::
::::::{rust:enum} noob_core::wasm::SchedulerErrorName
:index: 1
:vis: pub
:layout: [{"type":"keyword","value":"enum"},{"type":"space"},{"type":"name","value":"SchedulerErrorName"}]

  :::
  The `name` of an error the scheduler throws: its python exception in `noob_core.exceptions`
  :::
:::::{rust:struct} noob_core::wasm::SchedulerErrorName::AlreadyDoneError
:index: 2
:vis: pub
:toc: AlreadyDoneError
:layout: [{"type":"name","value":"AlreadyDoneError"}]

  :::
  :::
:::::
:::::{rust:struct} noob_core::wasm::SchedulerErrorName::NotAddedError
:index: 2
:vis: pub
:toc: NotAddedError
:layout: [{"type":"name","value":"NotAddedError"}]

  :::
  :::
:::::
:::::{rust:struct} noob_core::wasm::SchedulerErrorName::EpochExistsError
:index: 2
:vis: pub
:toc: EpochExistsError
:layout: [{"type":"name","value":"EpochExistsError"}]

  :::
  :::
:::::
:::::{rust:struct} noob_core::wasm::SchedulerErrorName::EpochCompletedError
:index: 2
:vis: pub
:toc: EpochCompletedError
:layout: [{"type":"name","value":"EpochCompletedError"}]

  :::
  :::
:::::
:::::{rust:struct} noob_core::wasm::SchedulerErrorName::SchedulerExhaustedError
:index: 2
:vis: pub
:toc: SchedulerExhaustedError
:layout: [{"type":"name","value":"SchedulerExhaustedError"}]

  :::
  :::
:::::
:::::{rust:struct} noob_core::wasm::SchedulerErrorName::ValueError
:index: 2
:vis: pub
:toc: ValueError
:layout: [{"type":"name","value":"ValueError"}]

  :::
  :::
:::::

:::{rubric} Traits implemented
:::

:::::{rust:impl} noob_core::wasm::SchedulerErrorName::From
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"impl"},{"type":"space"},{"type":"link","value":"From","target":"From"},{"type":"punctuation","value":"<"},{"type":"punctuation","value":"&"},{"type":"link","value":"CoreError","target":"CoreError"},{"type":"punctuation","value":">"},{"type":"space"},{"type":"keyword","value":"for"},{"type":"space"},{"type":"link","value":"SchedulerErrorName","target":"SchedulerErrorName"}]
:toc: impl From for SchedulerErrorName

  :::
  :::
:::::
::::::

:::{rubric} Structs and Unions
:::

::::::{rust:struct} noob_core::wasm::Generation
:index: 1
:vis: pub
:toc: struct Generation
:layout: [{"type":"keyword","value":"struct"},{"type":"space"},{"type":"name","value":"Generation"},{"type":"punctuation","value":"("},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"String","target":"String"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"}]

  :::
  The nodes that can run at the same time, one step of a topological sort
  :::
::::::
::::::{rust:struct} noob_core::wasm::JsScheduler
:index: 1
:vis: pub
:toc: struct JsScheduler
:layout: [{"type":"keyword","value":"struct"},{"type":"space"},{"type":"name","value":"JsScheduler"},{"type":"punctuation","value":"("},{"type":"link","value":"Scheduler","target":"Scheduler"},{"type":"punctuation","value":")"}]

  :::
  wasm-bindgen class that bridges between the pure-rust Scheduler and JS.
  Only those methods that do something beyond forwarding calls with string interning
  have docstrings. For the rest, see the Rust scheduler.
  :::

:::{rubric} Implementations
:::

:::::{rust:impl} noob_core::wasm::JsScheduler
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"impl"},{"type":"space"},{"type":"link","value":"JsScheduler","target":"JsScheduler"}]
:toc: impl JsScheduler

  :::
  :::

:::{rubric} Functions
:::

::::{rust:function} noob_core::wasm::JsScheduler::add_epoch
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"add_epoch"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"mut"},{"type":"space"},{"type":"keyword","value":"self"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::add_epoch_at
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"add_epoch_at"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"mut"},{"type":"space"},{"type":"keyword","value":"self"},{"type":"punctuation","value":", "},{"type":"name","value":"epoch"},{"type":"punctuation","value":": "},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::done
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"done"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"mut"},{"type":"space"},{"type":"keyword","value":"self"},{"type":"punctuation","value":", "},{"type":"name","value":"epoch"},{"type":"punctuation","value":": "},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"name","value":"node_id"},{"type":"punctuation","value":": "},{"type":"link","value":"String","target":"String"},{"type":"punctuation","value":", "},{"type":"name","value":"signal"},{"type":"punctuation","value":": "},{"type":"link","value":"Option","target":"Option"},{"type":"punctuation","value":"<"},{"type":"link","value":"String","target":"String"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"name","value":"with_signals"},{"type":"punctuation","value":": "},{"type":"link","value":"Option","target":"Option"},{"type":"punctuation","value":"<"},{"type":"link","value":"bool","target":"bool"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::end_epoch
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"end_epoch"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"mut"},{"type":"space"},{"type":"keyword","value":"self"},{"type":"punctuation","value":", "},{"type":"name","value":"epoch"},{"type":"punctuation","value":": "},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::epoch_completed
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"epoch_completed"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":", "},{"type":"name","value":"epoch"},{"type":"punctuation","value":": "},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"bool","target":"bool"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::epoch_log
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"epoch_log"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"u32","target":"u32"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::exhausted
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"exhausted"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"bool","target":"bool"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::expire
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"expire"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"mut"},{"type":"space"},{"type":"keyword","value":"self"},{"type":"punctuation","value":", "},{"type":"name","value":"epoch"},{"type":"punctuation","value":": "},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"name","value":"node_id"},{"type":"punctuation","value":": "},{"type":"link","value":"String","target":"String"},{"type":"punctuation","value":", "},{"type":"name","value":"signal"},{"type":"punctuation","value":": "},{"type":"link","value":"Option","target":"Option"},{"type":"punctuation","value":"<"},{"type":"link","value":"String","target":"String"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"name","value":"with_signals"},{"type":"punctuation","value":": "},{"type":"link","value":"Option","target":"Option"},{"type":"punctuation","value":"<"},{"type":"link","value":"bool","target":"bool"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"name","value":"unlock_optionals"},{"type":"punctuation","value":": "},{"type":"link","value":"Option","target":"Option"},{"type":"punctuation","value":"<"},{"type":"link","value":"bool","target":"bool"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::first_active_epoch
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"first_active_epoch"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"Option","target":"Option"},{"type":"punctuation","value":"<"},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::generations
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"generations"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Generation","target":"Generation"},{"type":"punctuation","value":">"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::get_epoch_state
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"get_epoch_state"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":", "},{"type":"name","value":"epoch"},{"type":"punctuation","value":": "},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"SorterState","target":"SorterState"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::get_ready
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"get_ready"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"mut"},{"type":"space"},{"type":"keyword","value":"self"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"ReadyNode","target":"ReadyNode"},{"type":"punctuation","value":">"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::get_ready_at
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"get_ready_at"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"mut"},{"type":"space"},{"type":"keyword","value":"self"},{"type":"punctuation","value":", "},{"type":"name","value":"epoch"},{"type":"punctuation","value":": "},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"ReadyNode","target":"ReadyNode"},{"type":"punctuation","value":">"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::has_cycle
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"has_cycle"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"bool","target":"bool"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::is_active
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"is_active"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"bool","target":"bool"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::is_active_at
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"is_active_at"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":", "},{"type":"name","value":"epoch"},{"type":"punctuation","value":": "},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"bool","target":"bool"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::new
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"new"},{"type":"punctuation","value":"("},{"type":"name","value":"nodes"},{"type":"punctuation","value":": "},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"TubeNodes","target":"TubeNodes"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"name","value":"edges"},{"type":"punctuation","value":": "},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"EdgeRec","target":"EdgeRec"},{"type":"punctuation","value":">"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"JsScheduler","target":"JsScheduler"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::node_is_done
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"node_is_done"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":", "},{"type":"name","value":"node"},{"type":"punctuation","value":": "},{"type":"link","value":"String","target":"String"},{"type":"punctuation","value":", "},{"type":"name","value":"epoch"},{"type":"punctuation","value":": "},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"bool","target":"bool"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  Check if a node has been either run or expired in the given epoch
  
  Like nodeIsReady, throws a `NotAddedError` if the node was not added.
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::node_is_ready
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"node_is_ready"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":", "},{"type":"name","value":"node"},{"type":"punctuation","value":": "},{"type":"link","value":"String","target":"String"},{"type":"punctuation","value":", "},{"type":"name","value":"epoch"},{"type":"punctuation","value":": "},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"name","value":"subepochs"},{"type":"punctuation","value":": "},{"type":"link","value":"bool","target":"bool"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"bool","target":"bool"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  Check if a node is ready in a given epoch without marking it as `out`
  
  Throws a `NotAddedError` if the node was not added when the scheduler was created,
  rather than automatically interning:
  differentiates simply not being ready from not existing at all
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::source_nodes
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"source_nodes"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"String","target":"String"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::sources_finished
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"sources_finished"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":", "},{"type":"name","value":"epoch"},{"type":"punctuation","value":": "},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"bool","target":"bool"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::subepochs
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"subepochs"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Subepochs","target":"Subepochs"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::update
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"update"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"mut"},{"type":"space"},{"type":"keyword","value":"self"},{"type":"punctuation","value":", "},{"type":"name","value":"events"},{"type":"punctuation","value":": "},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"SchedulerEvent","target":"SchedulerEvent"},{"type":"punctuation","value":">"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Ts","target":"Ts"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  Update the scheduler from events that nodes emitted,
  interning their strings to ints and dropping those whose node isn't in the graph
  (e.g. disabled nodes). Returns the epochs that ended.
  :::
::::
::::{rust:function} noob_core::wasm::JsScheduler::upstream_nodes
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"fn"},{"type":"space"},{"type":"name","value":"upstream_nodes"},{"type":"punctuation","value":"("},{"type":"punctuation","value":"&"},{"type":"keyword","value":"self"},{"type":"punctuation","value":", "},{"type":"name","value":"node"},{"type":"punctuation","value":": "},{"type":"link","value":"String","target":"String"},{"type":"punctuation","value":")"},{"type":"space"},{"type":"returns"},{"type":"space"},{"type":"link","value":"Result","target":"Result"},{"type":"punctuation","value":"<"},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"String","target":"String"},{"type":"punctuation","value":">"},{"type":"punctuation","value":", "},{"type":"link","value":"JsSchedulerError","target":"JsSchedulerError"},{"type":"punctuation","value":">"}]

  :::
  :::
::::
:::::
::::::
::::::{rust:struct} noob_core::wasm::NodeRec
:index: 1
:vis: pub
:toc: struct NodeRec
:layout: [{"type":"keyword","value":"struct"},{"type":"space"},{"type":"name","value":"NodeRec"}]

  :::
  JS-compatible counterpart of [sorter::NodeRec], for the node or signal `item`
  :::
:::::{rust:variable} noob_core::wasm::NodeRec::item
:index: 2
:vis: pub
:toc: item
:layout: [{"type":"name","value":"item"},{"type":"punctuation","value":": "},{"type":"link","value":"Item","target":"Item"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::NodeRec::nqueue
:index: 2
:vis: pub
:toc: nqueue
:layout: [{"type":"name","value":"nqueue"},{"type":"punctuation","value":": "},{"type":"link","value":"i64","target":"i64"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::NodeRec::successors
:index: 2
:vis: pub
:toc: successors
:layout: [{"type":"name","value":"successors"},{"type":"punctuation","value":": "},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Item","target":"Item"},{"type":"punctuation","value":">"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::NodeRec::predecessors
:index: 2
:vis: pub
:toc: predecessors
:layout: [{"type":"name","value":"predecessors"},{"type":"punctuation","value":": "},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Item","target":"Item"},{"type":"punctuation","value":">"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::NodeRec::optional_predecessors
:index: 2
:vis: pub
:toc: optional_predecessors
:layout: [{"type":"name","value":"optional_predecessors"},{"type":"punctuation","value":": "},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"OptionalPredecessor","target":"OptionalPredecessor"},{"type":"punctuation","value":">"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::NodeRec::optional_successors
:index: 2
:vis: pub
:toc: optional_successors
:layout: [{"type":"name","value":"optional_successors"},{"type":"punctuation","value":": "},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Item","target":"Item"},{"type":"punctuation","value":">"}]

  :::
  :::
:::::
::::::
::::::{rust:struct} noob_core::wasm::OptionalPredecessor
:index: 1
:vis: pub
:toc: struct OptionalPredecessor
:layout: [{"type":"keyword","value":"struct"},{"type":"space"},{"type":"name","value":"OptionalPredecessor"}]

  :::
  An upstream signal that a node's slot depends on optionally
  :::
:::::{rust:variable} noob_core::wasm::OptionalPredecessor::signal
:index: 2
:vis: pub
:toc: signal
:layout: [{"type":"name","value":"signal"},{"type":"punctuation","value":": "},{"type":"link","value":"Item","target":"Item"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::OptionalPredecessor::slot
:index: 2
:vis: pub
:toc: slot
:layout: [{"type":"name","value":"slot"},{"type":"punctuation","value":": "},{"type":"link","value":"Item","target":"Item"}]

  :::
  :::
:::::
::::::
::::::{rust:struct} noob_core::wasm::ReadyNode
:index: 1
:vis: pub
:toc: struct ReadyNode
:layout: [{"type":"keyword","value":"struct"},{"type":"space"},{"type":"name","value":"ReadyNode"}]

  :::
  A node that is ready to run in an epoch
  :::
:::::{rust:variable} noob_core::wasm::ReadyNode::epoch
:index: 2
:vis: pub
:toc: epoch
:layout: [{"type":"name","value":"epoch"},{"type":"punctuation","value":": "},{"type":"link","value":"Epoch","target":"Epoch"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::ReadyNode::node_id
:index: 2
:vis: pub
:toc: node_id
:layout: [{"type":"name","value":"node_id"},{"type":"punctuation","value":": "},{"type":"link","value":"String","target":"String"}]

  :::
  :::
:::::
::::::
::::::{rust:struct} noob_core::wasm::SchedulerEvent
:index: 1
:vis: pub
:toc: struct SchedulerEvent
:layout: [{"type":"keyword","value":"struct"},{"type":"space"},{"type":"name","value":"SchedulerEvent"}]

  :::
  An event a node emitted, for `Scheduler.update`
  :::
:::::{rust:variable} noob_core::wasm::SchedulerEvent::epoch
:index: 2
:vis: pub
:toc: epoch
:layout: [{"type":"name","value":"epoch"},{"type":"punctuation","value":": "},{"type":"link","value":"Epoch","target":"Epoch"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::SchedulerEvent::node_id
:index: 2
:vis: pub
:toc: node_id
:layout: [{"type":"name","value":"node_id"},{"type":"punctuation","value":": "},{"type":"link","value":"String","target":"String"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::SchedulerEvent::signal
:index: 2
:vis: pub
:toc: signal
:layout: [{"type":"name","value":"signal"},{"type":"punctuation","value":": "},{"type":"link","value":"String","target":"String"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::SchedulerEvent::no_event
:index: 2
:vis: pub
:toc: no_event
:layout: [{"type":"name","value":"no_event"},{"type":"punctuation","value":": "},{"type":"link","value":"bool","target":"bool"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::SchedulerEvent::exhausted
:index: 2
:vis: pub
:toc: exhausted
:layout: [{"type":"name","value":"exhausted"},{"type":"punctuation","value":": "},{"type":"link","value":"bool","target":"bool"}]

  :::
  :::
:::::
::::::
::::::{rust:struct} noob_core::wasm::SorterState
:index: 1
:vis: pub
:toc: struct SorterState
:layout: [{"type":"keyword","value":"struct"},{"type":"space"},{"type":"name","value":"SorterState"}]

  :::
  JS-compatible counterpart of [sorter::SorterState]
  :::
:::::{rust:variable} noob_core::wasm::SorterState::ready
:index: 2
:vis: pub
:toc: ready
:layout: [{"type":"name","value":"ready"},{"type":"punctuation","value":": "},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Item","target":"Item"},{"type":"punctuation","value":">"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::SorterState::out
:index: 2
:vis: pub
:toc: out
:layout: [{"type":"name","value":"out"},{"type":"punctuation","value":": "},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Item","target":"Item"},{"type":"punctuation","value":">"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::SorterState::done
:index: 2
:vis: pub
:toc: done
:layout: [{"type":"name","value":"done"},{"type":"punctuation","value":": "},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Item","target":"Item"},{"type":"punctuation","value":">"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::SorterState::disabled
:index: 2
:vis: pub
:toc: disabled
:layout: [{"type":"name","value":"disabled"},{"type":"punctuation","value":": "},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Item","target":"Item"},{"type":"punctuation","value":">"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::SorterState::ran
:index: 2
:vis: pub
:toc: ran
:layout: [{"type":"name","value":"ran"},{"type":"punctuation","value":": "},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Item","target":"Item"},{"type":"punctuation","value":">"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::SorterState::pending
:index: 2
:vis: pub
:toc: pending
:layout: [{"type":"name","value":"pending"},{"type":"punctuation","value":": "},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Item","target":"Item"},{"type":"punctuation","value":">"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::SorterState::npassedout
:index: 2
:vis: pub
:toc: npassedout
:layout: [{"type":"name","value":"npassedout"},{"type":"punctuation","value":": "},{"type":"link","value":"i64","target":"i64"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::SorterState::nfinished
:index: 2
:vis: pub
:toc: nfinished
:layout: [{"type":"name","value":"nfinished"},{"type":"punctuation","value":": "},{"type":"link","value":"i64","target":"i64"}]

  :::
  :::
:::::
:::::{rust:variable} noob_core::wasm::SorterState::info
:index: 2
:vis: pub
:toc: info
:layout: [{"type":"name","value":"info"},{"type":"punctuation","value":": "},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"NodeRec","target":"NodeRec"},{"type":"punctuation","value":">"}]

  :::
  :::
:::::

:::{rubric} Traits implemented
:::

:::::{rust:impl} noob_core::wasm::SorterState::From
:index: -1
:vis: pub
:layout: [{"type":"keyword","value":"impl"},{"type":"space"},{"type":"link","value":"From","target":"From"},{"type":"punctuation","value":"<"},{"type":"link","value":"sorter","target":"sorter"},{"type":"punctuation","value":"::"},{"type":"name","value":"SorterState"},{"type":"punctuation","value":">"},{"type":"space"},{"type":"keyword","value":"for"},{"type":"space"},{"type":"link","value":"SorterState","target":"SorterState"}]
:toc: impl From for SorterState

  :::
  :::
:::::
::::::
::::::{rust:struct} noob_core::wasm::Subepochs
:index: 1
:vis: pub
:toc: struct Subepochs
:layout: [{"type":"keyword","value":"struct"},{"type":"space"},{"type":"name","value":"Subepochs"},{"type":"punctuation","value":"("},{"type":"link","value":"BTreeMap","target":"BTreeMap"},{"type":"punctuation","value":"<"},{"type":"link","value":"String","target":"String"},{"type":"punctuation","value":", "},{"type":"link","value":"Vec","target":"Vec"},{"type":"punctuation","value":"<"},{"type":"link","value":"Epoch","target":"Epoch"},{"type":"punctuation","value":">"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"}]

  :::
  The subepochs (at any depth) beneath each epoch, keyed by the epoch's `EpochKey`
  :::
::::::
::::::{rust:struct} noob_core::wasm::TubeNodes
:index: 1
:vis: pub
:toc: struct TubeNodes
:layout: [{"type":"keyword","value":"struct"},{"type":"space"},{"type":"name","value":"TubeNodes"},{"type":"punctuation","value":"("},{"type":"link","value":"FxIndexMap","target":"FxIndexMap"},{"type":"punctuation","value":"<"},{"type":"link","value":"String","target":"String"},{"type":"punctuation","value":", "},{"type":"link","value":"NodeFlags","target":"NodeFlags"},{"type":"punctuation","value":">"},{"type":"punctuation","value":")"}]

  :::
  A tube's nodes by id, as in its specification's `nodes`
  :::
::::::
:::::::
