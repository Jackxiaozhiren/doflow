type Milestone = {
  readonly label: string
  readonly detail: string
  readonly phase: string
  readonly ready: boolean
}

const MILESTONES: readonly Milestone[] = [
  {
    label: '合成真值引擎基座',
    detail: '线性混淆 / 非线性异质 CATE / 隐性混淆 / 面板 DiD / 合成控制，全部携带解析真值',
    phase: 'Phase 0',
    ready: true,
  },
  {
    label: '混合因果发现',
    detail: 'PC / GES / DirectLiNGAM / NOTEARS 与可审计 LLM 先验融合',
    phase: 'Phase 1',
    ready: false,
  },
  {
    label: '识别 · 估计 · 反驳门禁',
    detail: 'DoWhy 识别、EconML 异质效应、四项反驳与 Cinelli-Hazlett 敏感性',
    phase: 'Phase 2',
    ready: false,
  },
  {
    label: 'API 与 CLI',
    detail: 'doflow serve / analyze / bench 与离线沙箱快照生成',
    phase: 'Phase 3',
    ready: false,
  },
  {
    label: '交互因果画布',
    detail: 'XYFlow 图编辑、What-If 滑块联动、红绿灯决策简报',
    phase: 'Phase 4',
    ready: false,
  },
]

const PORTS: readonly { readonly name: string; readonly value: string }[] = [
  { name: '后端 API', value: '127.0.0.1:8001' },
  { name: '前端 Vite', value: '127.0.0.1:5174' },
  { name: '静态沙盒', value: 'doflow-sandbox.pages.dev' },
]

export default function App() {
  const demoMode = import.meta.env.VITE_DEMO_MODE
  const mode = demoMode === 'static' ? '静态沙盒（无后端）' : '本地全栈（后端 8001）'
  const readyCount = MILESTONES.filter((milestone) => milestone.ready).length

  return (
    <main className="min-h-full px-6 py-10 md:px-12">
      <div className="mx-auto w-full max-w-5xl">
        <header className="flex flex-col gap-3 border-b border-line pb-8">
          <div className="flex items-center gap-3">
            <span className="rounded-md bg-ink px-2 py-1 text-xs font-semibold tracking-widest text-white">
              DOFLOW
            </span>
            <span className="text-xs text-muted">v0.1.0 · Phase 0 工程壳</span>
          </div>
          <h1 className="text-3xl font-semibold tracking-tight">
            开源本地 AI 因果推演与 What-If 决策沙盒
          </h1>
          <p className="max-w-3xl text-sm leading-6 text-muted">
            当前仓库处于 <span className="font-medium text-ink">Phase 0</span>：后端真值基座已通过数学门禁，
            交互界面将在 Phase 4 交付。本页仅暴露真实工程状态，
            <span className="font-medium text-ink">不包含任何演示数据、模拟曲线或占位指标</span>。
          </p>
        </header>

        <section className="mt-8 grid gap-3 sm:grid-cols-3">
          {PORTS.map((port) => (
            <div key={port.name} className="rounded-lg border border-line bg-surface px-4 py-3">
              <p className="text-xs text-muted">{port.name}</p>
              <p className="mt-1 font-mono text-sm text-ink">{port.value}</p>
            </div>
          ))}
        </section>

        <section className="mt-8">
          <div className="flex items-baseline justify-between">
            <h2 className="text-sm font-semibold tracking-wide text-ink">交付路线</h2>
            <span className="text-xs text-muted">
              {readyCount}/{MILESTONES.length} 已交付
            </span>
          </div>
          <ul className="mt-3 divide-y divide-line overflow-hidden rounded-lg border border-line bg-surface">
            {MILESTONES.map((milestone) => (
              <li key={milestone.phase} className="flex gap-4 px-4 py-3">
                <span
                  className={`mt-0.5 h-2 w-2 shrink-0 rounded-full ${
                    milestone.ready ? 'bg-pass' : 'bg-pending/60'
                  }`}
                  aria-hidden="true"
                />
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-medium text-ink">{milestone.label}</span>
                    <span className="font-mono text-[11px] text-muted">{milestone.phase}</span>
                    <span
                      className={`text-[11px] ${milestone.ready ? 'text-pass' : 'text-pending'}`}
                    >
                      {milestone.ready ? '已交付' : '待交付'}
                    </span>
                  </div>
                  <p className="mt-1 text-xs leading-5 text-muted">{milestone.detail}</p>
                </div>
              </li>
            ))}
          </ul>
        </section>

        <section className="mt-6 rounded-lg border border-line bg-surface px-4 py-3">
          <p className="text-xs text-muted">
            数据源模式：<span className="font-medium text-ink">{mode}</span>
            {'  '}· 设置序列化通道后，前端只转发后端真实计算结果
          </p>
        </section>
      </div>
    </main>
  )
}
