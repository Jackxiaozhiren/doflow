import { useEffect, useMemo, useState, type ChangeEvent } from 'react'

import CausalCanvas from './components/CausalCanvas'
import RefutationPanel from './components/RefutationPanel'
import WhatIfPanel from './components/WhatIfPanel'
import { MANIFEST, SCENARIOS, SNAPSHOTS } from './data'
import { buildHtml, buildMarkdown, downloadText } from './lib/report'
import type { ScenarioKey, Snapshot } from './types'

type Mode = 'static' | 'backend'

interface UploadInfo {
  datasetId: string
  columns: string[]
  filename: string
  rows: number
}

const API = '/api'

function fromAnalysis(body: Record<string, unknown>, title: string): Snapshot {
  return {
    scenario: 'pricing',
    title,
    decision: '基于上传 CSV 的真实估计结果',
    seed: 0,
    engine_version: 'live',
    rows: Number(body.rows ?? 0),
    data_fingerprint: 'live-backend-analysis',
    graph: body.graph as Snapshot['graph'],
    identification: body.identification as Snapshot['identification'],
    estimate: body.estimate as Snapshot['estimate'],
    whatif: (body.whatif ?? []) as Snapshot['whatif'],
    refutations: body.refutations as Snapshot['refutations'],
    sensitivity: body.sensitivity as Snapshot['sensitivity'],
    scorecard: body.scorecard as Snapshot['scorecard'],
    extras: {},
  }
}

export default function App() {
  const initialMode: Mode = import.meta.env.VITE_DEMO_MODE === 'static' ? 'static' : 'backend'
  const [mode, setMode] = useState<Mode>(initialMode)
  const [scenario, setScenario] = useState<ScenarioKey>('pricing')
  const [snapshot, setSnapshot] = useState<Snapshot>(SNAPSHOTS.pricing)
  const [warning, setWarning] = useState<string | null>(null)
  const [showProvenance, setShowProvenance] = useState(false)
  const [upload, setUpload] = useState<UploadInfo | null>(null)
  const [treatment, setTreatment] = useState('')
  const [outcome, setOutcome] = useState('')
  const [analysisId, setAnalysisId] = useState<string | null>(null)
  const [busy, setBusy] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    if (mode === 'static') setSnapshot(SNAPSHOTS[scenario])
  }, [mode, scenario])

  useEffect(() => {
    if (warning === null) return
    const timer = window.setTimeout(() => setWarning(null), 5000)
    return () => window.clearTimeout(timer)
  }, [warning])

  const provenance = useMemo(
    () => (mode === 'static' ? MANIFEST.scenarios[scenario] : undefined),
    [mode, scenario],
  )

  const switchMode = (next: Mode) => {
    setMode(next)
    setError(null)
    setAnalysisId(null)
    setSnapshot(SNAPSHOTS[scenario])
  }

  const onUpload = async (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0]
    if (file === undefined) return
    setBusy('上传 CSV 并读取字段…')
    setError(null)
    try {
      const form = new FormData()
      form.append('file', file)
      const response = await fetch(`${API}/datasets/upload`, { method: 'POST', body: form })
      if (!response.ok) throw new Error(`上传失败（HTTP ${response.status}）`)
      const body = (await response.json()) as {
        dataset_id: string
        columns: string[]
        rows: number
      }
      setUpload({ datasetId: body.dataset_id, columns: body.columns, filename: file.name, rows: body.rows })
      setTreatment(body.columns[0] ?? '')
      setOutcome(body.columns[1] ?? '')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '上传失败')
    } finally {
      setBusy(null)
    }
  }

  const runAnalysis = async () => {
    if (upload === null) {
      setError('请先上传 CSV 文件')
      return
    }
    setBusy('真实估计中：发现 → 识别 → EconML → 反驳门禁（约 8–20 秒）…')
    setError(null)
    try {
      const response = await fetch(`${API}/analyze`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          dataset_id: upload.datasetId,
          treatment,
          outcome,
          covariates: upload.columns.filter((name) => name !== treatment && name !== outcome),
          effect_modifiers: upload.columns.filter((name) => name !== treatment && name !== outcome),
          doses: [0.5, 1.0, 1.5],
          subsets: 2,
        }),
      })
      if (!response.ok) throw new Error(`估计失败（HTTP ${response.status}）`)
      const body = (await response.json()) as Record<string, unknown>
      setAnalysisId(String(body.analysis_id))
      setSnapshot(fromAnalysis(body, `本地 CSV · ${upload.filename}`))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '估计失败')
    } finally {
      setBusy(null)
    }
  }

  const onGraphChange = async (edges: { source: string; target: string }[]) => {
    if (mode !== 'backend' || analysisId === null || upload === null) return
    setBusy('边已更新，后端正在防环校验并重算识别…')
    try {
      const response = await fetch(`${API}/graph/edit`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ dataset_id: upload.datasetId, analysis_id: analysisId, edges }),
      })
      if (!response.ok) {
        setWarning('后端拒绝了这次边编辑：该操作会形成环路。')
        return
      }
      const body = (await response.json()) as Record<string, unknown>
      setSnapshot((current) => ({
        ...current,
        graph: body.graph as Snapshot['graph'],
        identification: body.identification as Snapshot['identification'],
        scorecard: body.scorecard as Snapshot['scorecard'],
      }))
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '边编辑失败')
    } finally {
      setBusy(null)
    }
  }

  const onExport = async (format: 'md' | 'html') => {
    const suffix = format === 'md' ? 'md' : 'html'
    const filename = `doflow-${snapshot.scenario}-brief.${suffix}`
    if (mode === 'static') {
      const content = format === 'md' ? buildMarkdown(snapshot) : buildHtml(snapshot)
      downloadText(filename, content, format === 'md' ? 'text/markdown' : 'text/html')
      return
    }
    if (analysisId === null) {
      setError('请先运行一次真实分析再导出简报')
      return
    }
    try {
      const response = await fetch(`${API}/report`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ analysis_id: analysisId, format }),
      })
      if (!response.ok) throw new Error(`导出失败（HTTP ${response.status}）`)
      const body = (await response.json()) as { content: string }
      downloadText(filename, body.content, format === 'md' ? 'text/markdown' : 'text/html')
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '导出失败')
    }
  }

  return (
    <div className="app-shell">
      <header className="topbar">
        <div className="brand">
          <span className="brand-mark">DOFLOW</span>
          <span className="brand-sub">因果推演工作台 · Phase 4</span>
        </div>
        <div className="mode-switch" role="group" aria-label="数据源模式">
          <button
            type="button"
            data-testid="mode-static"
            className={mode === 'static' ? 'active' : ''}
            onClick={() => switchMode('static')}
          >
            静态沙盒
          </button>
          <button
            type="button"
            data-testid="mode-backend"
            className={mode === 'backend' ? 'active' : ''}
            onClick={() => switchMode('backend')}
          >
            本地后端
          </button>
        </div>
        {mode === 'static' && (
          <button
            type="button"
            className="provenance-chip"
            data-testid="provenance-chip"
            onClick={() => setShowProvenance(true)}
          >
            Real Engine Snapshot · SHA-256 · Reproduce via CLI
          </button>
        )}
      </header>

      <div className="scenario-tabs" role="tablist" aria-label="商业场景">
        {SCENARIOS.map((key) => (
          <button
            key={key}
            role="tab"
            type="button"
            data-testid={`scenario-${key}`}
            aria-selected={scenario === key}
            className={scenario === key ? 'active' : ''}
            onClick={() => setScenario(key)}
          >
            {SNAPSHOTS[key].title}
          </button>
        ))}
      </div>

      {mode === 'backend' && (
        <section className="upload-bar" aria-label="自定义数据">
          <input
            type="file"
            accept=".csv,text/csv"
            data-testid="csv-upload"
            onChange={(event) => { void onUpload(event) }}
          />
          {upload !== null && (
            <>
              <label>
                干预列
                <select value={treatment} onChange={(event) => setTreatment(event.target.value)}>
                  {upload.columns.map((column) => (
                    <option key={column} value={column}>{column}</option>
                  ))}
                </select>
              </label>
              <label>
                结果列
                <select value={outcome} onChange={(event) => setOutcome(event.target.value)}>
                  {upload.columns.map((column) => (
                    <option key={column} value={column}>{column}</option>
                  ))}
                </select>
              </label>
              <button type="button" className="button" data-testid="run-analysis" onClick={() => { void runAnalysis() }}>
                运行真实分析
              </button>
            </>
          )}
        </section>
      )}

      {busy !== null && (
        <div className="progress" role="status" data-testid="progress">
          <span className="spinner" aria-hidden="true" />
          {busy}
        </div>
      )}
      {error !== null && (
        <div className="error-boundary" role="alert" data-testid="error-boundary">
          {error}
          <button type="button" onClick={() => setError(null)}>关闭</button>
        </div>
      )}
      {warning !== null && (
        <div className="cycle-toast" role="alert" data-testid="cycle-toast">
          {warning}
        </div>
      )}

      <main className="workspace">
        <section className="canvas-column">
          <div className="scenario-head">
            <h1>{snapshot.title}</h1>
            <p>{snapshot.decision}</p>
          </div>
          <CausalCanvas snapshot={snapshot} onWarning={(message) => setWarning(message)} onGraphChange={(edges) => { void onGraphChange(edges) }} />
        </section>
        <div className="insight-column">
          <WhatIfPanel snapshot={snapshot} />
          <RefutationPanel snapshot={snapshot} onExport={(format) => { void onExport(format) }} />
        </div>
      </main>

      <footer className="statusbar">
        <span>{mode === 'static' ? '静态沙盒 · 零后端' : '本地后端 · FastAPI :8001'}</span>
        <span>引擎 v{snapshot.engine_version} · 指纹 {snapshot.data_fingerprint.slice(0, 16)}…</span>
        <span>{snapshot.rows.toLocaleString()} 行真实数据</span>
      </footer>

      {showProvenance && provenance !== undefined && (
        <div className="modal-backdrop" role="presentation" onClick={() => setShowProvenance(false)}>
          <div
            className="modal"
            role="dialog"
            aria-modal="true"
            data-testid="provenance-dialog"
            onClick={(event) => event.stopPropagation()}
          >
            <h2>数据可信度溯源</h2>
            <dl>
              <dt>快照 SHA-256</dt><dd className="mono">{provenance.snapshot_sha256}</dd>
              <dt>数据指纹</dt><dd className="mono">{provenance.data_fingerprint}</dd>
              <dt>引擎版本</dt><dd>{provenance.engine_version}</dd>
              <dt>运行耗时</dt><dd>{provenance.runtime_seconds} 秒</dd>
              <dt>一键复现</dt><dd className="mono">{MANIFEST.reproduce}</dd>
            </dl>
            <button type="button" className="button" onClick={() => setShowProvenance(false)}>关闭</button>
          </div>
        </div>
      )}
    </div>
  )
}
