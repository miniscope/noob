export interface TubeSpecification {
  noob_id: string;
  noob_model: string;
  noob_version: string;
  description?: string;
  nodes: Record<string, NodeSpecification>;
  input: Record<string, InputSpecification>;
  assets: Record<string, AssetSpecification>;
}

export interface NodeInfo {
  node_id: string;
  type: string;
  signals: Record<string, Signal>;
  slots: Record<string, Slot>;
}

export interface InputSpecification {
  id: string;
  type: string;
  scope: InputScope;
  default?: string;
  description?: string;
}

const InputScope = {
  tube: "tube",
  process: "process",
} as const;
export type InputScope = (typeof InputScope)[keyof typeof InputScope];

export interface AssetSpecification {
  id: string;
  type: string;
  scope: AssetScope;
  depends?: string;
}

const AssetScope = {
  runner: "runner",
  process: "process",
  node: "node",
} as const;
export type AssetScope = (typeof AssetScope)[keyof typeof AssetScope];

export interface NodeSpecification {
  id: string;
  type: string;
  depends?: (Record<string, string> | string)[] | string;
  params?: Record<string, string | object>;
  enabled: boolean | string;
  stateful?: boolean | null;
  description?: string | null;
  nodeinfo: NodeInfo;
}

export interface Signal {
  name: string;
  annotation: string;
}

export interface Slot {
  name: string;
  annotation: string;
  required: boolean;
}

export interface TubeNode extends NodeSpecification {
  type: "tube";
  params: { tube: TubeSpecification };
}
