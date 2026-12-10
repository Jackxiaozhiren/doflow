import { useMemo } from 'react'
import type { EChartsOption } from 'echarts'

import EChart from './EChart'
import type { Rating, Snapshot } from '../types'

interface RefutationPanelProps {
  readonly snapshot: Snapshot
  readonly onExport: (format: 'md' | 'html') => void
}

const ratingLabel: Record<Rating, string> = {
  GREEN: '结论稳健 · 可进入决策',
  YELLOW: '存在稳健性告警 · 建议人工复核',
  RED: '关键门禁失败 · 暂停决策',
}

export default function RefutationPanel({ snapshot, onExport }: RefutationPanelProps) {
  const option = useMemo<EChartsOption>(() => {
    const surface = snapshot.sensitivity.surface
    if (surface === undefined) return {}
    const yz = surface.r2_yz
    const dz = surface.r2_dz
    const data: [number, number, number][] = []
    surface.adjusted_t.forEach((row, rowIndex) => {
      row.forEach((value, columnIndex) => {
        data.push([columnIndex, rowIndex, Math.abs(value)])
      })
    })
    return {
      grid: { left: 62, right: 28, top: 24, bottom: 58 },
      tooltip: {
        formatter: (params: unknown) => {
          const item = params as { data: [number, number, number] }
          const [x, y, value] = item.data
          return `R²(D~Z|X)=${dz[y]?.toFixed(3)}<br>R²(Y~Z|D,X)=${yz[x]?.toFixed(3)}<br>|t_adj|=${value.toFixed(2)}`
        },
      },
      xAxis: {
        type: 'category',
        name: 'R²(Y~Z|D,X)',
        nameLocation: 'middle',
        nameGap: 34,
        data: yz.map((value) => value.toFixed(2)),
      },
      yAxis: {
        type: 'category',
        name: 'R²(D~Z|X)',
        data: dz.map((value) => value.toFixed(2)),
      },
      visualMap: {
        min: 0,
        max: 12,
        calculable: false,
        orient: 'horizontal',
        left: 'center',
        bottom: 0,
        inRange: { color: ['#b42318', '#f0c674', '#1a7f37'] },
        text: ['|t| 大（稳健）', '|t| 小（易翻转）'],
      },
      series: [
        { type: 'heatmap', data, progressive: 0, itemStyle: { borderColor: '#fff', borderWidth: 1 } },
        {
          name: 'RV 等高线',
          type: 'line',
          data: snapshot.sensitivity.contour.map((point) => [
            yz.findIndex((value) => Math.abs(value - point.r2_yz) < 0.06),
            dz.findIndex((value) => Math.abs(value - point.r2_dz) < 0.06),
          ]),
          showSymbol: false,
          lineStyle: { color: '#0d1117', width: 2 },
          markLine: {
            symbol: 'none',
            data: [
              {
                yAxis: dz.findIndex((value) => Math.abs(value - snapshot.sensitivity.rv_q) < 0.06),
                label: { formatter: `RV_q=${snapshot.sensitivity.rv_q.toFixed(3)}` },
                lineStyle: { color: '#0d1117', type: 'dashed' },
              },
              {
                yAxis: dz.findIndex(
                  (value) => Math.abs(value - snapshot.sensitivity.rv_q_alpha) < 0.06,
                ),
                label: { formatter: `RV_q,α=${snapshot.sensitivity.rv_q_alpha.toFixed(3)}` },
                lineStyle: { color: '#8b5cf6', type: 'dashed' },
              },
            ],
          },
        },
      ],
    }
  }, [snapshot])

  return (
    <section className="panel" aria-label="反驳与敏感性仪表盘">
      <header className="panel-head">
        <div>
          <h2>反驳门禁与 Cinelli-Hazlett 敏感性</h2>
          <p className="subtle">等高线由真实 OVB 二维网格计算，非静态示意</p>
        </div>
      </header>

      <div className={`rating-banner ${snapshot.scorecard.rating}`} data-testid="rating-badge">
        <strong>{snapshot.scorecard.rating}</strong>
        <span>{ratingLabel[snapshot.scorecard.rating]}</span>
      </div>
      <ul className="reason-list">
        {snapshot.scorecard.reasons.map((reason) => (
          <li key={reason}>{reason}</li>
        ))}
      </ul>

      <div className="gate-grid">
        {snapshot.refutations.map((gate) => (
          <article key={gate.name} className={`gate ${gate.passed ? 'pass' : 'fail'}`}>
            <span className="mono">{gate.name}</span>
            <strong>{gate.passed ? 'PASS' : 'FAIL'}</strong>
            <span className="subtle">
              统计量 {gate.statistic.toFixed(4)} / 阈值 {gate.threshold.toFixed(4)}
            </span>
          </article>
        ))}
        <article className="gate">
          <span className="mono">sensitivity</span>
          <strong>RV_q {snapshot.sensitivity.rv_q.toFixed(3)}</strong>
          <span className="subtle">RV_q,α {snapshot.sensitivity.rv_q_alpha.toFixed(3)}</span>
        </article>
      </div>

      <EChart option={option} height={300} testId="sensitivity-chart" />

      <div className="export-row">
        <button type="button" className="button" data-testid="export-md" onClick={() => { onExport('md') }}>
          导出 Markdown 简报
        </button>
        <button type="button" className="button secondary" data-testid="export-html" onClick={() => { onExport('html') }}>
          导出离线 HTML 简报
        </button>
      </div>
    </section>
  )
}
