import type { IngestJobOut } from '../api/types'

/** Percent complete: symbols drive the bar; the last phase holds at 99% until the job finishes. */
export function jobPercent(job: IngestJobOut): number {
  if (job.status === 'succeeded') return 100
  if (job.total_symbols <= 0) return 0
  const pct = Math.round((100 * job.done_symbols) / job.total_symbols)
  return job.phase === 'corporate_actions' ? Math.min(pct, 99) : pct
}
