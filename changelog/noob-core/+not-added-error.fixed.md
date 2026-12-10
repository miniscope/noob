`Scheduler.done` and `Scheduler.expire` raise `NotAddedError` for a node or signal that wasn't added when the scheduler was created,
like the other methods that take node names, rather than panicking.
