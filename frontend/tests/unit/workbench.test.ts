import { describe, expect, it } from 'vitest'

import { graphNodes, hasCycle } from '../../src/lib/graph'
import { buildHtml, buildMarkdown } from '../../src/lib/report'
import { SNAPSHOTS } from '../../src/data'

describe('local DAG guard', () => {
  it('detects a two-node cycle and accepts a chain', () => {
    expect(hasCycle(['a', 'b'], [{ source: 'a', target: 'b' }])).toBe(false)
    expect(
      hasCycle(
        ['a', 'b'],
        [
          { source: 'a', target: 'b' },
          { source: 'b', target: 'a' },
        ],
      ),
    ).toBe(true)
  })

  it('collects nodes from directed and undirected edges', () => {
    expect(graphNodes([{ source: 'a', target: 'b' }], [['b', 'c']])).toEqual(['a', 'b', 'c'])
  })
})

describe('offline decision briefs', () => {
  it('embeds real snapshot numbers and no external resources', () => {
    const snapshot = SNAPSHOTS.policy
    const html = buildHtml(snapshot)
    const markdown = buildMarkdown(snapshot)
    expect(markdown).toContain(snapshot.scorecard.rating)
    expect(markdown).toContain(snapshot.primary_estimate?.label ?? '')
    expect(html).toContain(snapshot.data_fingerprint)
    expect(html).not.toContain('http://')
    expect(html).not.toContain('https://')
    expect(html).not.toContain('<script')
  })
})
