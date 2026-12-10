import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Background,
  Controls,
  MarkerType,
  ReactFlow,
  addEdge,
  useEdgesState,
  useNodesState,
  type Connection,
  type Edge,
  type Node,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'

import { graphNodes, hasCycle, layoutFor } from '../lib/graph'
import type { Snapshot } from '../types'

interface CausalCanvasProps {
  readonly snapshot: Snapshot
  readonly onWarning: (message: string) => void
  readonly onGraphChange?: (edges: { source: string; target: string }[]) => void
}

interface CanvasEdgeData extends Record<string, unknown> {
  provenance: string
  undirected: boolean
  rationale?: string
}

function styleFor(provenance: string | undefined, undirected: boolean): Partial<Edge> {
  if (undirected) {
    return {
      style: { stroke: '#8b5cf6', strokeWidth: 1.6, strokeDasharray: '2 5' },
      type: 'smoothstep',
      markerEnd: undefined,
      className: 'edge-undirected',
      data: { provenance: 'undirected', undirected: true },
    }
  }
  if (provenance === 'user_locked') {
    return {
      style: { stroke: '#b42318', strokeWidth: 3 },
      type: 'smoothstep',
      markerEnd: { type: MarkerType.ArrowClosed, color: '#b42318' },
      label: 'LOCK',
      className: 'edge-locked',
      data: { provenance: 'user_locked', undirected: false },
    }
  }
  if (provenance === 'llm_prior') {
    return {
      style: { stroke: '#9a6700', strokeWidth: 2, strokeDasharray: '7 4' },
      type: 'smoothstep',
      markerEnd: { type: MarkerType.ArrowClosed, color: '#9a6700' },
      className: 'edge-prior',
      data: { provenance: 'llm_prior', undirected: false },
    }
  }
  return {
    style: { stroke: '#1f6feb', strokeWidth: 1.8 },
    type: 'smoothstep',
    markerEnd: { type: MarkerType.ArrowClosed, color: '#1f6feb' },
    className: 'edge-statistical',
    data: { provenance: 'statistical', undirected: false },
  }
}

export default function CausalCanvas({ snapshot, onWarning, onGraphChange }: CausalCanvasProps) {
  const names = useMemo(
    () => graphNodes(snapshot.graph.edges, snapshot.graph.undirected_edges),
    [snapshot],
  )
  const positions = useMemo(() => layoutFor(names), [names])
  const signature = JSON.stringify(snapshot.graph)

  const [nodes, setNodes, onNodesChange] = useNodesState<Node>([])
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>([])
  const [selected, setSelected] = useState<string | null>(null)

  useEffect(() => {
    const builtNodes: Node[] = names.map((name) => ({
      id: name,
      position: positions[name] ?? { x: 80, y: 80 },
      data: { label: name },
      style: { border: '1px solid #c8d0da', borderRadius: 8, background: '#fff' },
    }))
    const builtEdges = [
      ...snapshot.graph.edges.map((edge, index) => ({
        id: `e-${index}`,
        source: edge.source,
        target: edge.target,
        ...styleFor(edge.provenance, false),
        data: { ...styleFor(edge.provenance, false).data, rationale: edge.rationale } as CanvasEdgeData,
      })),
      ...snapshot.graph.undirected_edges.map((pair, index) => ({
        id: `u-${index}`,
        source: pair[0],
        target: pair[1],
        ...styleFor('undirected', true),
      })),
    ] as Edge[]
    setNodes(builtNodes)
    setEdges(builtEdges)
    setSelected(null)
  }, [signature, names, positions, snapshot.graph, setEdges, setNodes])

  const currentEdges = useCallback(
    () => edges.map((edge) => ({ source: edge.source, target: edge.target })),
    [edges],
  )

  const commit = useCallback(
    (next: Edge[]) => {
      setEdges(next)
      onGraphChange?.(
        next
          .filter((edge) => (edge.data as CanvasEdgeData | undefined)?.undirected !== true)
          .map((edge) => ({ source: edge.source, target: edge.target })),
      )
    },
    [onGraphChange, setEdges],
  )

  const onConnect = useCallback(
    (connection: Connection) => {
      if (connection.source === null || connection.target === null) return
      const candidate = { source: connection.source, target: connection.target }
      if (hasCycle(names, [...currentEdges(), candidate])) {
        onWarning('检测到环路：该连线已被拦截，图必须保持无环。')
        return
      }
      commit(addEdge({ ...connection, id: `new-${Date.now()}`, ...styleFor('statistical', false) }, edges))
    },
    [commit, currentEdges, edges, names, onWarning],
  )

  const active = edges.find((edge) => edge.id === selected)

  const orient = (forward: boolean) => {
    const current = active
    if (current === undefined) return
    const source = forward ? current.source : current.target
    const target = forward ? current.target : current.source
    const rest = currentEdges().filter(
      (edge) => edge.source !== current.source || edge.target !== current.target,
    )
    if (hasCycle(names, [...rest, { source, target }])) {
      onWarning('检测到环路：该定向已被拦截，图必须保持无环。')
      return
    }
    commit(
      edges.map((edge) =>
        edge.id === current.id
          ? { ...edge, source, target, ...styleFor('llm_prior', false), label: 'MANUAL' }
          : edge,
      ),
    )
    setSelected(null)
  }

  const reverse = () => {
    const current = active
    if (current === undefined) return
    const candidate = { source: current.target, target: current.source }
    const rest = currentEdges().filter(
      (edge) => edge.source !== current.source || edge.target !== current.target,
    )
    if (hasCycle(names, [...rest, candidate])) {
      onWarning('检测到环路：边反转已被拦截，图必须保持无环。')
      return
    }
    commit(edges.map((edge) => (edge.id === current.id ? { ...edge, ...candidate } : edge)))
    setSelected(null)
  }

  const toggleLock = () => {
    const current = active
    if (current === undefined) return
    const data = current.data as CanvasEdgeData | undefined
    const locked = data?.provenance === 'user_locked'
    commit(
      edges.map((edge) =>
        edge.id === current.id
          ? { ...edge, ...styleFor(locked ? 'statistical' : 'user_locked', false) }
          : edge,
      ),
    )
    setSelected(null)
  }

  const remove = () => {
    const current = active
    if (current === undefined) return
    commit(edges.filter((edge) => edge.id !== current.id))
    setSelected(null)
  }

  const addConfounder = () => {
    const id = `unobserved-${nodes.length + 1}`
    setNodes((value) => [
      ...value,
      {
        id,
        position: { x: 340, y: 70 + value.length * 40 },
        data: { label: 'Unobserved Confounder' },
        style: { border: '1px dashed #8b5cf6', borderRadius: 8, background: '#faf5ff' },
      },
    ])
  }

  const activeData = active?.data as CanvasEdgeData | undefined

  return (
    <section className="panel canvas-panel" aria-label="因果画布">
      <header className="panel-head">
        <div>
          <h2>人机协同因果画布</h2>
          <p className="subtle">拖动节点、点击边锁定 / 反转 / 删除；无环约束实时生效</p>
        </div>
        <button type="button" className="button secondary" onClick={addConfounder}>
          + 未观测混淆节点
        </button>
      </header>

      <div className="canvas-wrap" data-testid="causal-canvas">
        <ReactFlow
          nodes={nodes}
          edges={edges}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onConnect={onConnect}
          onEdgeClick={(_event, edge) => setSelected(edge.id)}
          fitView
          proOptions={{ hideAttribution: true }}
        >
          <Background color="#e3e7ec" gap={20} />
          <Controls />
        </ReactFlow>
      </div>

      <div className="legend" aria-label="边状态图例">
        <span><i className="line statistical" />statistical（实线）</span>
        <span><i className="line prior" />llm_prior（虚线，悬浮显示理由）</span>
        <span><i className="line locked" />user_locked（加粗 + LOCK）</span>
        <span><i className="line undirected" />undirected（无箭头点线）</span>
      </div>

      {active !== undefined && activeData !== undefined && (
        <div className="edge-actions" data-testid="edge-actions">
          <span className="mono">
            {active.source} {activeData.undirected ? '—' : '→'} {active.target}
          </span>
          {activeData.rationale !== undefined && (
            <span className="subtle" title={activeData.rationale}>理由：{activeData.rationale}</span>
          )}
          {activeData.undirected ? (
            <>
              <button type="button" className="button tiny" onClick={() => orient(true)}>A → B</button>
              <button type="button" className="button tiny" onClick={() => orient(false)}>B → A</button>
            </>
          ) : (
            <>
              <button type="button" className="button tiny" onClick={toggleLock}>锁定/解锁</button>
              <button type="button" className="button tiny" onClick={reverse}>反转方向</button>
              <button type="button" className="button tiny danger" onClick={remove}>删除边</button>
            </>
          )}
        </div>
      )}
    </section>
  )
}
