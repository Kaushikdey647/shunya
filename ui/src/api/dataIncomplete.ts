import { ApiError } from './client'
import type { DataIncompleteFields } from './types'

/** ``fields`` of a ``DATA_INCOMPLETE`` API error, else ``null``. */
export function dataIncompleteFields(error: unknown): DataIncompleteFields | null {
  if (!(error instanceof ApiError) || error.code !== 'DATA_INCOMPLETE') return null
  const detail = (error.body as { detail?: { fields?: unknown } } | undefined)?.detail
  const f = detail?.fields as DataIncompleteFields | undefined
  return f && Array.isArray(f.tickers) && f.tickers.length > 0 ? f : null
}

/** Query ``retry``: never retry missing stored bars, otherwise retry once (app default). */
export function retryUnlessDataIncomplete(failureCount: number, error: unknown): boolean {
  return dataIncompleteFields(error) == null && failureCount < 1
}
