import { describe, expect, it } from 'vitest'
import type { IngestJobOut } from '../api/types'
import { jobPercent } from './downloadProgress'

const job = (over: Partial<IngestJobOut>): IngestJobOut => ({
  id: 'j',
  status: 'running',
  tickers: ['AAPL', 'MSFT'],
  start: '2024-01-02',
  end: '2024-01-31',
  feed: 'sip',
  dataset: 'daily',
  phase: 'bars',
  total_symbols: 4,
  done_symbols: 1,
  bars_written: 10,
  created_at: '2024-02-01T00:00:00Z',
  ...over,
})

describe('jobPercent', () => {
  it('follows symbols done during bars', () => {
    expect(jobPercent(job({}))).toBe(25)
  })
  it('holds below 100 while corporate actions run, 100 once succeeded', () => {
    expect(jobPercent(job({ phase: 'corporate_actions', done_symbols: 4 }))).toBe(99)
    expect(jobPercent(job({ status: 'succeeded', phase: 'done', done_symbols: 4 }))).toBe(100)
  })
  it('is 0 before totals are known', () => {
    expect(jobPercent(job({ total_symbols: 0, done_symbols: 0 }))).toBe(0)
  })
})
