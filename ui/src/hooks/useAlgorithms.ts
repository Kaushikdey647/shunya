import { useQuery } from '@tanstack/react-query'
import { listAlphas } from '../api/endpoints'

const RESCAN_MS = 5000

/** Algorithm files in the server's folder, re-read every few seconds so new files appear by themselves. */
export function useAlgorithms() {
  return useQuery({ queryKey: ['alphas'], queryFn: listAlphas, refetchInterval: RESCAN_MS })
}

/** Select options for the algorithms that can run now. */
export function useRunnableAlgorithms() {
  const q = useAlgorithms()
  const options = (q.data?.algorithms ?? []).flatMap((a) =>
    a.id && !a.error ? [{ value: a.id, label: a.name }] : [],
  )
  return { ...q, options }
}
