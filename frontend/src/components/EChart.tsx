import { useEffect, useRef } from 'react'
import * as echarts from 'echarts'

interface EChartProps {
  readonly option: echarts.EChartsOption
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
