export type ScenarioKey = 'pricing' | 'marketing' | 'coupon' | 'retention' | 'policy'
export type Rating = 'GREEN' | 'YELLOW' | 'RED'
export type Provenance = 'statistical' | 'llm_prior' | 'user_locked'

export interface GraphEdge {
  source: string
  target: string
  provenance?: Provenance
  rationale?: string
}

export interface Snapshot {
  scenario: ScenarioKey
  title: string
  decision: string
  seed: number
  engine_version: string
  rows: number
  data_fingerprint: string
  graph: {
    edges: GraphEdge[]
    undirected_edges: [string, string][]
  }
  identification: { identifiable: boolean; adjustment_set: string[] }
  estimate: { method: string; ate: number; ci_low: number; ci_high: number }
  whatif?: { dose: number; effect: number; ci_low: number; ci_high: number }[]
  refutations: {
    name: string
    passed: boolean
    statistic: number
    threshold: number
    detail: string
  }[]
  sensitivity: {
    rv_q: number
    rv_q_alpha: number
    partial_r2_treatment: number
    contour: { r2_dz: number; r2_yz: number }[]
    surface?: {
      r2_dz: number[]
      r2_yz: number[]
      adjusted_t: number[][]
    }
  }
  scorecard: { rating: Rating; reasons: string[] }
  extras: Record<string, unknown>
  primary_estimate?: {
    label: string
    method: string
    value: number
    ci_low: number
    ci_high: number
    time_window: string
    unit: string
    secondary_method: string
    secondary_value: number
    note: string
  }
}

export interface ManifestEntry {
  data_fingerprint: string
  snapshot_sha256: string
  engine_version: string
  runtime_seconds: number
  reproduce: string
}
