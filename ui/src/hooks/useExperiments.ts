import { useQuery } from '@tanstack/react-query'
import { getExperiment, getModelCatalog, listExperiments } from '../api/endpoints'
import type { ExperimentOut } from '../api/types'

const unfinished = (e: ExperimentOut) => e.trials.some((t) => t.status === 'queued' || t.status === 'running')

/** Building blocks of a model; they only change with a new version of the API. */
export function useModelCatalog() {
  return useQuery({ queryKey: ['model-catalog'], queryFn: getModelCatalog, staleTime: Infinity })
}

/** Every experiment, polled while one is training. */
export function useExperiments() {
  return useQuery({
    queryKey: ['experiments'],
    queryFn: listExperiments,
    refetchInterval: (q) => (q.state.data?.some(unfinished) ? 5000 : false),
  })
}

/** One experiment, polled while it is training. */
export function useExperiment(id: string | null) {
  return useQuery({
    queryKey: ['experiment', id],
    queryFn: () => getExperiment(id!),
    enabled: Boolean(id),
    refetchInterval: (q) => (q.state.data && unfinished(q.state.data) ? 3000 : false),
  })
}
