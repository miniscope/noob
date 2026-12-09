import type { PyProxy } from "pyodide/ffi";

export interface TubeRunner {
  init(): void;
  deinit(): void;
  process(): unknown;
  readonly running: boolean;
}

export interface TubeRunnerProxy extends TubeRunner, PyProxy {}
