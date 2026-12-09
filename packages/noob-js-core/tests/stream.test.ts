import { describe, expect, it } from "vitest";

import { Stream } from "../src/runner/stream.ts";

describe(Stream, () => {
  it("delivers pushed values to subscribers until unsubscribed", () => {
    const stream = new Stream<number>();
    const seen: number[] = [];
    const unsubscribe = stream.subscribe((v) => seen.push(v));

    stream.push(1);
    unsubscribe();
    stream.push(2);

    expect(seen).toStrictEqual([1]);
  });
});
