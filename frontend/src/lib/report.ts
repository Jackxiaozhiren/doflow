import type { Snapshot } from '../types'

const escapeHtml = (value: string): string =>
  value.replaceAll('&', '&amp;').replaceAll('<', '&lt;').replaceAll('>', '&gt;')

const fix = (value: number): string => value.toFixed(4)

export function buildMarkdown(snapshot: Snapshot): string {
  const lines: string[] = [
    `# DoFlow 决策简报 · ${snapshot.title}`,
    '',
    `**结论：${snapshot.scorecard.rating}** — ${snapshot.decision}`,
    '',
    '## 因果图',
    '',
    ...snapshot.graph.edges.map(
      (edge) => `- \`${edge.source} → ${edge.target}\`（${edge.provenance ?? 'statistical'}）`,
    ),
    ...snapshot.graph.undirected_edges.map((pair) => `- \`${pair[0]} - ${pair[1]}\`（未定向）`),
    '',
    '## 效应估计',
    '',
    `- 估计量：${snapshot.estimate.method}`,
    `- ATE = **${fix(snapshot.estimate.ate)}**，95% CI = [${fix(snapshot.estimate.ci_low)}, ${fix(snapshot.estimate.ci_high)}]`,
    '',
    '## 反驳门禁',
    '',
    '| 门禁 | 通过 | 统计量 | 阈值 |',
    '| --- | --- | --- | --- |',
    ...snapshot.refutations.map(
      (gate) =>
        `| ${gate.name} | ${gate.passed ? '是' : '否'} | ${fix(gate.statistic)} | ${fix(gate.threshold)} |`,
    ),
    '',
    '## Cinelli-Hazlett 敏感性',
    '',
    `- RV_q = ${fix(snapshot.sensitivity.rv_q)}`,
    `- RV_q,alpha = ${fix(snapshot.sensitivity.rv_q_alpha)}`,
    '',
    '## 评级依据',
    '',
    ...snapshot.scorecard.reasons.map((reason) => `- ${reason}`),
    '',
    `- 数据 SHA-256：${snapshot.data_fingerprint}`,
    '',
  ]
  if (snapshot.primary_estimate) {
    lines.splice(
      9,
      0,
      `**主展示口径：${snapshot.primary_estimate.label} = ${fix(snapshot.primary_estimate.value)}**`,
      '',
    )
  }
  return lines.join('\n')
}

export function buildHtml(snapshot: Snapshot): string {
  const style =
    'body{font-family:system-ui,sans-serif;margin:0;padding:32px;background:#f6f7f9;color:#0d1117}' +
    'main{max-width:820px;margin:auto;background:white;padding:32px;border:1px solid #e3e7ec;border-radius:12px}' +
    'h1{font-size:22px}h2{font-size:15px;margin-top:28px;border-bottom:1px solid #e3e7ec;padding-bottom:6px}' +
    'table{border-collapse:collapse;width:100%}td,th{border:1px solid #e3e7ec;padding:6px;text-align:left}' +
    '.badge{display:inline-block;padding:4px 10px;border-radius:6px;color:white;font-weight:600}' +
    '.GREEN{background:#1a7f37}.YELLOW{background:#9a6700}.RED{background:#b42318}' +
    'code{background:#f2f4f7;padding:2px 5px;border-radius:4px}'
  const parts: string[] = [
    '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">',
    `<title>DoFlow · ${escapeHtml(snapshot.title)}</title><style>${style}</style></head><body><main>`,
    `<h1>DoFlow 决策简报 · ${escapeHtml(snapshot.title)}</h1>`,
    `<p><span class="badge ${snapshot.scorecard.rating}">${snapshot.scorecard.rating}</span> ${escapeHtml(snapshot.decision)}</p>`,
    '<h2>效应估计</h2>',
    `<p>${escapeHtml(snapshot.estimate.method)}<br>ATE <strong>${fix(snapshot.estimate.ate)}</strong>，95% CI [${fix(snapshot.estimate.ci_low)}, ${fix(snapshot.estimate.ci_high)}]</p>`,
    snapshot.primary_estimate
      ? `<p><strong>主展示口径：${escapeHtml(snapshot.primary_estimate.label)} = ${fix(snapshot.primary_estimate.value)}</strong></p><p>${escapeHtml(snapshot.primary_estimate.note)}</p>`
      : '',
    '<h2>反驳门禁</h2><table><tr><th>门禁</th><th>通过</th><th>统计量</th><th>阈值</th></tr>',
    ...snapshot.refutations.map(
      (gate) =>
        `<tr><td>${escapeHtml(gate.name)}</td><td>${gate.passed ? '是' : '否'}</td><td>${fix(gate.statistic)}</td><td>${fix(gate.threshold)}</td></tr>`,
    ),
    '</table><h2>Cinelli-Hazlett 敏感性</h2>',
    `<p>RV_q = ${fix(snapshot.sensitivity.rv_q)}；RV_q,alpha = ${fix(snapshot.sensitivity.rv_q_alpha)}</p>`,
    '<h2>评级依据</h2><ul>',
    ...snapshot.scorecard.reasons.map((reason) => `<li>${escapeHtml(reason)}</li>`),
    '</ul>',
    `<p>数据 SHA-256：<code>${snapshot.data_fingerprint}</code></p>`,
    '</main></body></html>',
  ]
  return parts.join('')
}

export function downloadText(filename: string, content: string, mime: string): void {
  const blob = new Blob([content], { type: mime })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  anchor.click()
  URL.revokeObjectURL(url)
}
