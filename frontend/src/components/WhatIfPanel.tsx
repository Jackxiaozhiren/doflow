import { useEffect, useMemo, useState } from 'react'
import type { EChartsOption } from 'echarts'

import EChart from './EChart'
import type { Snapshot } from '../types'

interface CurvePoint {
  price?: number
  budget_kcny?: number
  effect?: number
  effect_log_units?: number
  profit?: number
  ci_low: number
  ci_high: number
}

interface GroupPoint {
  segment?: string
  risk_band?: string
  n: number
  mean_cate: number
  negative_share?: number
}

interface EventPoint {
  relative_period: number
  effect: number
  ci_low: number
  ci_high: number
}

const asCurve = (value: unknown): CurvePoint[] =>
  Array.isArray(value) ? (value as CurvePoint[]) : []
const asGroups = (value: unknown): GroupPoint[] =>
  Array.isArray(value) ? (value as GroupPoint[]) : []
const asEvents = (value: unknown): EventPoint[] =>
  Array.isArray(value) ? (value as EventPoint[]) : []

const number = (value: number | undefined, fallback = 0): number =>
  typeof value === 'number' && Number.isFinite(value) ? value : fallback

const extraNumber = (value: unknown, fallback = 0): number => number(value as number | undefined, fallback)

function bandOption(xs: number[], lows: number[], highs: number[], line: number[], name: string, optimum?: number): EChartsOption {
  const series: Record<string, unknown>[] = [
    {
      name: 'lower',
      type: 'line',
      data: lows,
      lineStyle: { opacity: 0 },
      symbol: 'none',
      stack: 'band',
    },
    {
      name: '95% CI',
      type: 'line',
      data: highs.map((high, index) => high - (lows[index] ?? 0)),
      lineStyle: { opacity: 0 },
      symbol: 'none',
      stack: 'band',
      areaStyle: { color: 'rgba(31,111,235,0.12)' },
    },
    {
      name,
      type: 'line',
      data: line,
      smooth: false,
      symbol: 'circle',
      symbolSize: 5,
      lineStyle: { width: 2, color: '#1f6feb' },
      itemStyle: { color: '#1f6feb' },
      markLine:
        optimum === undefined
          ? undefined
          : {
              silent: true,
              symbol: 'none',
              data: [{ xAxis: optimum, label: { formatter: `最优价 ${optimum.toFixed(3)}` } }],
              lineStyle: { color: '#1a7f37', type: 'dashed' },
            },
    },
  ]
  return {
    grid: { left: 48, right: 20, top: 32, bottom: 36 },
    tooltip: { trigger: 'axis' },
    legend: { data: [name, '95% CI'], top: 0 },
    xAxis: { type: 'category', data: xs.map((value) => value.toFixed(3)), name: 'dose' },
    yAxis: { type: 'value', scale: true },
    series,
  }
}

export default function WhatIfPanel({ snapshot }: { readonly snapshot: Snapshot }) {
  const [index, setIndex] = useState(0)
  const [threshold, setThreshold] = useState(0)
  const curve = useMemo(() => asCurve(snapshot.extras.curve), [snapshot])
  const groups = useMemo(() => asGroups(snapshot.extras.groups), [snapshot])
  const events = useMemo(() => asEvents(snapshot.extras.event_study), [snapshot])
  const isPricing = snapshot.scenario === 'pricing'
  const isMarketing = snapshot.scenario === 'marketing'
  const isContinuous = isPricing || isMarketing
  const isCoupon = snapshot.scenario === 'coupon'
  const isPolicy = snapshot.scenario === 'policy'

  useEffect(() => {
    setIndex(0)
    setThreshold(0)
  }, [snapshot.scenario])

  if (isContinuous) {
    const point = curve[index] ?? curve[0]
    if (point === undefined) return null
    const xs = curve.map((item) => number(isPricing ? item.price : item.budget_kcny))
    const lows = curve.map((item) => item.ci_low)
    const highs = curve.map((item) => item.ci_high)
    const values = curve.map((item) =>
      isPricing ? number(item.effect_log_units) : number(item.effect),
    )
    const axisLabel = isPricing ? '价格指数' : '预算（千元）'
    const kpi = isPricing ? number(point.profit) : number(point.effect)
    const optimum = isPricing ? extraNumber(snapshot.extras.optimal_price, NaN) : undefined
    return (
      <section className="panel" aria-label="What-If 面板">
        <header className="panel-head">
          <div>
            <h2>实时 What-If · {isPricing ? '定价弹性与利润拐点' : '营销预算边际递减'}</h2>
            <p className="subtle">曲线与置信带来自真实估计量的 effect_inference 预测</p>
          </div>
        </header>
        <div className="kpi-row">
          <div className="kpi">
            <span className="kpi-label">{isPricing ? '当前价格' : '当前预算'}</span>
            <strong className="kpi-value" data-testid="whatif-kpi">
              {(isPricing ? number(point.price) : number(point.budget_kcny)).toFixed(3)}
            </strong>
            <span className="subtle">{axisLabel}</span>
          </div>
          <div className="kpi">
            <span className="kpi-label">{isPricing ? '预测利润' : '预测增量转化'}</span>
            <strong className="kpi-value" data-testid="whatif-value">
              {kpi.toFixed(2)}
            </strong>
            <span className="subtle">
              95% CI [{point.ci_low.toFixed(3)}, {point.ci_high.toFixed(3)}]
            </span>
          </div>
          {isPricing && (
            <div className="kpi accent">
              <span className="kpi-label">内部最优价</span>
              <strong className="kpi-value">{extraNumber(snapshot.extras.optimal_price).toFixed(3)}</strong>
              <span className="subtle">利润 {extraNumber(snapshot.extras.optimal_profit).toFixed(1)}</span>
            </div>
          )}
        </div>
        <input
          aria-label="What-If 剂量滑块"
          data-testid="whatif-slider"
          type="range"
          min={0}
          max={Math.max(curve.length - 1, 1)}
          step={1}
          value={index}
          onChange={(event) => setIndex(Number(event.target.value))}
        />
        <EChart
          option={bandOption(xs, lows, highs, values, isPricing ? 'log 单位效应' : '增量转化', optimum)}
          testId="whatif-chart"
        />
        {isMarketing && (
          <p className="subtle">
            边际报酬递减：{String(snapshot.extras.diminishing_returns)} · 曲线斜率随预算上升而下降
          </p>
        )}
      </section>
    )
  }

  if (isPolicy) {
    const trajectories = snapshot.extras.sc_trajectories as
      | { periods: number[]; treated: number[]; synthetic: number[] }
      | undefined
    const primary = snapshot.primary_estimate
    const eventOption = {
      grid: { left: 48, right: 20, top: 28, bottom: 36 },
      tooltip: { trigger: 'axis' },
      xAxis: { type: 'category', data: events.map((point) => String(point.relative_period)) },
      yAxis: { type: 'value', scale: true, name: '动态效应' },
      series: [
        {
          name: '95% CI 下界',
          type: 'line',
          data: events.map((point) => point.ci_low),
          lineStyle: { opacity: 0 },
          symbol: 'none',
          stack: 'band',
        },
        {
          name: '95% CI',
          type: 'line',
          data: events.map((point) => point.ci_high - point.ci_low),
          lineStyle: { opacity: 0 },
          symbol: 'none',
          stack: 'band',
          areaStyle: { color: 'rgba(31,111,235,0.12)' },
        },
        {
          name: '事件研究效应',
          type: 'line',
          data: events.map((point) => point.effect),
          lineStyle: { color: '#1f6feb', width: 2 },
        },
      ],
    } as EChartsOption
    const scOption = {
      grid: { left: 48, right: 20, top: 28, bottom: 36 },
      tooltip: { trigger: 'axis' },
      legend: { data: ['处理区域', '合成对照'] },
      xAxis: { type: 'category', data: (trajectories?.periods ?? []).map(String) },
      yAxis: { type: 'value', scale: true, name: 'GMV 指数' },
      series: [
        {
          name: '处理区域',
          type: 'line',
          data: trajectories?.treated ?? [],
          lineStyle: { color: '#1f6feb', width: 2 },
        },
        {
          name: '合成对照',
          type: 'line',
          data: trajectories?.synthetic ?? [],
          lineStyle: { color: '#8b5cf6', width: 2, type: 'dashed' },
        },
      ],
    } as EChartsOption
    return (
      <section className="panel" aria-label="What-If 面板">
        <header className="panel-head">
          <div>
            <h2>区域政策 · DiD 事件研究与合成控制</h2>
            <p className="subtle">主展示口径为面板估计量，横截面 ATE 仅作链路参考</p>
          </div>
          <span className="pill green" data-testid="policy-placebo">
            置换检验 p={extraNumber(snapshot.extras.placebo_p).toFixed(4)}
          </span>
        </header>
        <div className="kpi-row">
          <div className="kpi">
            <span className="kpi-label">DiD ATT（主口径）</span>
            <strong className="kpi-value" data-testid="whatif-value">
              {number(primary?.value).toFixed(4)}
            </strong>
            <span className="subtle">{primary?.time_window}</span>
          </div>
          <div className="kpi">
            <span className="kpi-label">合成控制效应</span>
            <strong className="kpi-value">{extraNumber(snapshot.extras.synthetic_effect).toFixed(4)}</strong>
            <span className="subtle">
              {extraNumber(snapshot.extras.n_donors)} 个对照区域 · 平行趋势 p={extraNumber(snapshot.extras.did_pre_trend_p).toFixed(3)}
            </span>
          </div>
        </div>
        <EChart option={eventOption} height={220} testId="policy-event-chart" />
        <EChart option={scOption} height={220} testId="policy-sc-chart" />
      </section>
    )
  }

  const positive = groups.filter((group) => group.mean_cate >= threshold)
  const total = groups.reduce((sum, group) => sum + group.n, 0)
  const net = total > 0
    ? positive.reduce((sum, group) => sum + group.mean_cate * group.n, 0) / total
    : 0
  const barOption = {
    grid: { left: 48, right: 20, top: 28, bottom: 36 },
    tooltip: { trigger: 'axis' },
    xAxis: { type: 'category', data: groups.map((group) => group.segment ?? group.risk_band ?? '') },
    yAxis: { type: 'value', name: 'CATE' },
    series: [
      {
        name: '分群 CATE',
        type: 'bar',
        data: groups.map((group) => ({
          value: group.mean_cate,
          itemStyle: { color: group.mean_cate < 0 ? '#b42318' : '#1f6feb' },
        })),
      },
    ],
  } as EChartsOption

  return (
    <section className="panel" aria-label="What-If 面板">
      <header className="panel-head">
        <div>
          <h2>离散干预 · 异质性 Uplift</h2>
          <p className="subtle">ATE 来自真实估计量，分群柱状图来自逐行 CATE 预测</p>
        </div>
      </header>
      <div className="kpi-row">
        <div className="kpi">
          <span className="kpi-label">总体 ATE</span>
          <strong className="kpi-value" data-testid="whatif-value">
            {snapshot.estimate.ate.toFixed(4)}
          </strong>
          <span className="subtle">
            95% CI [{snapshot.estimate.ci_low.toFixed(4)}, {snapshot.estimate.ci_high.toFixed(4)}]
          </span>
        </div>
        {isCoupon && (
          <div className="kpi accent">
            <span className="kpi-label">阈值策略净收益</span>
            <strong className="kpi-value" data-testid="targeting-net">
              {net.toFixed(4)}
            </strong>
            <span className="subtle">阈值 ≥ {threshold.toFixed(2)} 的分群定向投放</span>
          </div>
        )}
      </div>
      {isCoupon && (
        <input
          aria-label="定向投放阈值"
          data-testid="targeting-slider"
          type="range"
          min={-5}
          max={20}
          step={0.5}
          value={threshold}
          onChange={(event) => setThreshold(Number(event.target.value))}
        />
      )}
      <EChart option={barOption} testId="whatif-chart" />
      {isCoupon && (
        <p className="subtle" data-testid="uplift-highlight">
          高响应 {Math.max(...groups.map((group) => group.mean_cate)).toFixed(2)} · 负效应勿扰{' '}
          {Math.min(...groups.map((group) => group.mean_cate)).toFixed(2)}
        </p>
      )}
    </section>
  )
}
