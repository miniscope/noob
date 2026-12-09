import { type Node } from "@xyflow/react";

export interface Handle {
  id: string;
  label: string;
  key: string;
  required: boolean;
}

// Same as below - node class expects type with string keys
// eslint-disable-next-line @typescript-eslint/consistent-type-definitions
export type Handles = {
  sourceHandles: Handle[];
  targetHandles: Handle[];
};

// Node class expects a type with string keys, not interface
export type ElkNodeData = {
  label: string;
  nodeType: string;
  description?: string;
} & Handles;

export type TitleNodeData = {
  description?: string;
} & Omit<ElkNodeData, "nodeType">;

export type ElkNode = Node<ElkNodeData, "elk">;
export type GroupNode = Node<ElkNodeData, "group">;
export type TitleNode = Node<TitleNodeData, "title">;
export type NodeUnion = ElkNode | GroupNode | TitleNode;
