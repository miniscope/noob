import { readFile } from "node:fs/promises";
import { beforeAll, describe, expect, it } from "vitest";

import type { NodeSpecification } from "@noob-js/core";
import init, {
  Scheduler,
  type SchedulerErrorName,
} from "@noob-js/core/scheduler";

beforeAll(async () => {
  // in a browser or bundler, init() finds the wasm itself; node needs its bytes
  const wasm = await readFile(
    new URL("../wasm/scheduler_bg.wasm", import.meta.url),
  );
  await init({ module_or_path: wasm });
});

function node(
  id: string,
  spec: Partial<NodeSpecification> = {},
): [string, NodeSpecification] {
  const type = "noob.testing.passthrough";
  return [
    id,
    {
      id,
      type,
      enabled: true,
      nodeinfo: { node_id: id, type, signals: {}, slots: {} },
      ...spec,
    },
  ];
}

function diamond(): Scheduler {
  return new Scheduler(
    Object.fromEntries(
      ["a", "b", "c", "d"].map((id) => node(id, { stateful: true })),
    ),
    [
      { sourceNode: "a", sourceSignal: "a1", targetNode: "b", targetSlot: "x" },
      { sourceNode: "a", sourceSignal: "a2", targetNode: "c", targetSlot: "x" },
      { sourceNode: "b", sourceSignal: "b1", targetNode: "d", targetSlot: "x" },
      { sourceNode: "c", sourceSignal: "c1", targetNode: "d", targetSlot: "y" },
    ].map((edge) => ({ ...edge, required: true })),
  );
}

describe(Scheduler, () => {
  it("runs an epoch in dependency order and reports when it ends", () => {
    const scheduler = diamond();
    const epoch = scheduler.addEpoch();
    const emitted = (nodeId: string, signal: string) => ({
      epoch,
      nodeId,
      signal,
      noEvent: false,
      exhausted: false,
    });

    expect(scheduler.getReady()).toStrictEqual([{ epoch: 0, nodeId: "a" }]);

    scheduler.update([emitted("a", "a1"), emitted("a", "a2")]);

    expect(scheduler.getReady().map(({ nodeId }) => nodeId)).toStrictEqual([
      "b",
      "c",
    ]);

    scheduler.update([emitted("b", "b1"), emitted("c", "c1")]);

    expect(scheduler.getReady()).toStrictEqual([{ epoch: 0, nodeId: "d" }]);
    expect(scheduler.update([emitted("d", "value")])).toStrictEqual([0]);
    expect(scheduler.epochCompleted(epoch)).toBe(true);
  });

  it("drops events from nodes outside the graph", () => {
    const scheduler = diamond();
    const epoch = scheduler.addEpoch();
    scheduler.getReady();

    scheduler.update(
      ["not-a-node", "a"].map((nodeId) => ({
        epoch,
        nodeId,
        signal: "a1",
        noEvent: false,
        exhausted: false,
      })),
    );

    expect(scheduler.nodeIsDone("a", epoch)).toBe(true);
  });

  it("takes and returns subepochs in the array form python's messages use", () => {
    const scheduler = diamond();
    scheduler.addEpoch();

    expect(scheduler.addEpochAt([0, ["a", 1]])).toStrictEqual([0, ["a", 1]]);
    expect(scheduler.subepochs[JSON.stringify(0)]).toStrictEqual([
      [0, ["a", 1]],
    ]);
  });

  it("returns node ids as strings, rather than interned ints", () => {
    const scheduler = diamond();

    expect(scheduler.sourceNodes()).toStrictEqual(["a"]);
    expect(scheduler.upstreamNodes("d").sort()).toStrictEqual(["b", "c"]);
    expect(scheduler.generations()).toStrictEqual([["a"], ["b", "c"], ["d"]]);
  });

  it("throws errors named like noob_core's python exceptions", () => {
    const scheduler = diamond();
    const epoch = scheduler.addEpoch();

    expect(() => scheduler.nodeIsReady("nope", epoch, false)).toThrow(
      expect.objectContaining({
        name: "NotAddedError" satisfies SchedulerErrorName,
      }),
    );
    expect(() => scheduler.done(epoch, "a", "nope")).toThrow(
      expect.objectContaining({
        name: "NotAddedError" satisfies SchedulerErrorName,
      }),
    );
    expect(() => scheduler.addEpochAt(epoch)).toThrow(
      expect.objectContaining({
        name: "EpochExistsError" satisfies SchedulerErrorName,
      }),
    );
  });

  it("takes node specifications as objects", () => {
    const scheduler = new Scheduler(
      Object.fromEntries([
        node("a"),
        node("on", { enabled: true }),
        node("off", { enabled: false }),
      ]),
      ["on", "off"].map((target) => ({
        sourceNode: "a",
        sourceSignal: "value",
        targetNode: target,
        targetSlot: "value",
        required: true,
      })),
    );
    const epoch = scheduler.addEpoch();

    expect(scheduler.getEpochState(epoch).disabled).toStrictEqual(["off"]);
  });

  it("throws a TypeError for arguments of the wrong shape", () => {
    const [, spec] = node("a");

    // @ts-expect-error -- checking what happens when the types are ignored
    expect(() => new Scheduler({ a: { ...spec, enabled: 3 } }, [])).toThrow(
      expect.objectContaining({ name: "TypeError" }),
    );
    // @ts-expect-error -- a malformed epoch: a second int where segments go
    expect(() => diamond().isActiveAt([0, 1])).toThrow(
      expect.objectContaining({ name: "TypeError" }),
    );
  });
});
