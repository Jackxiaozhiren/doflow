import { useEffect, useRef } from 'react'
import type { EChartsOption } from 'echarts'
import * as echarts from 'echarts/core'
import { BarChart, HeatmapChart, LineChart } from 'echarts/charts'
import {
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
  VisualMapComponent,
} from 'echarts/components'
import { CanvasRenderer } from 'echarts/renderers'

echarts.use([
  BarChart,
  HeatmapChart,
  LineChart,
  GridComponent,
  LegendComponent,
  MarkLineComponent,
  TooltipComponent,
  VisualMapComponent,
  CanvasRenderer,
])

interface EChartProps {
  readonly option: EChartsOption
  readonly height?: number
  readonly testId?: string
}

export default function EChart({ option, height = 260, testId }: EChartProps) {
  const container = useRef<HTMLDivElement | null>(null)

  useEffect(() => {
    const element = container.current
    if (element === null) return
    const chart = echarts.init(element)
    chart.setOption(option)
    const observer = new ResizeObserver(() => chart.resize())
    observer.observe(element)
    return () => {
      observer.disconnect()
      chart.dispose()
    }
  }, [option])

  return <div ref={container} style={{ height, width: '100%' }} data-testid={testId} />
}
