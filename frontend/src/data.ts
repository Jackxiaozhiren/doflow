import coupon from './sandbox_data/coupon.json'
import marketing from './sandbox_data/marketing.json'
import manifestData from './sandbox_data/manifest.json'
import policy from './sandbox_data/policy.json'
import pricing from './sandbox_data/pricing.json'
import retention from './sandbox_data/retention.json'
import type { ManifestEntry, ScenarioKey, Snapshot } from './types'

export const SCENARIOS: readonly ScenarioKey[] = [
  'pricing',
  'marketing',
  'coupon',
  'retention',
  'policy',
]

export const SNAPSHOTS: Record<ScenarioKey, Snapshot> = {
  pricing: pricing as unknown as Snapshot,
  marketing: marketing as unknown as Snapshot,
  coupon: coupon as unknown as Snapshot,
  retention: retention as unknown as Snapshot,
  policy: policy as unknown as Snapshot,
}

export const MANIFEST = manifestData as unknown as {
  engine_version: string
  generated_at_utc: string
  reproduce: string
  scenarios: Record<string, ManifestEntry>
}
