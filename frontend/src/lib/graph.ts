import type { GraphEdge } from '../types'

export interface ShortEdge {
  source: string
  target: string
}

/** Kahn topological sort; mirrors the backend DAG guard. */
export function hasCycle(nodes: string[], edges: ShortEdge[]): boolean {
  const known = new Set(nodes)
  const outgoing = new Map<string, string[]>()
  const indegree = new Map<string, number>()
  for (const node of nodes) {
    outgoing.set(node, [])
    indegree.set(node, 0)
  }
  for (const edge of edges) {
    if (!known.has(edge.source) || !known.has(edge.target)) continue
    outgoing.get(edge.source)?.push(edge.target)
    indegree.set(edge.target, (indegree.get(edge.target) ?? 0) + 1)
  }
  const queue = nodes.filter((node) => (indegree.get(node) ?? 0) === 0)
  let visited = 0
  while (queue.length > 0) {
    const node = queue.shift()
    if (node === undefined) break
    visited += 1
    for (const child of outgoing.get(node) ?? []) {
      const next = (indegree.get(child) ?? 0) - 1
      indegree.set(child, next)
      if (next === 0) queue.push(child)
    }
  }
  return visited !== nodes.length
}

export function graphNodes(edges: GraphEdge[], undirected: [string, string][]): string[] {
  const names = new Set<string>()
  for (const edge of edges) {
    names.add(edge.source)
    names.add(edge.target)
  }
  for (const pair of undirected) {
    names.add(pair[0])
    names.add(pair[1])
  }
  return [...names].sort()
}

export function layoutFor(names: string[]): Record<string, { x: number; y: number }> {
  const positions: Record<string, { x: number; y: number }> = {}
  names.forEach((name, index) => {
    positions[name] = { x: 80 + (index % 3) * 230, y: 70 + Math.floor(index / 3) * 140 }
  })
  return positions
}
