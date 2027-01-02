import {
  Alert,
  Button,
  Code,
  Group,
  List,
  Paper,
  ScrollArea,
  SimpleGrid,
  Stack,
  Table,
  Text,
  Title,
} from '@mantine/core'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useCallback, useEffect } from 'react'
import { Link, useParams, useSearchParams } from 'react-router-dom'
import {
  getAlpha,
  getBacktest,
  getBacktestLogs,
  getBacktestResult,
  listBacktests,
  postAlphaAssistBacktestReview,
  runAlphaBacktest,
} from '../api/endpoints'
import type { AlphaOut } from '../api/types'
import ApiErrorAlert from '../components/ApiErrorAlert'
import BacktestResultCharts from '../components/BacktestResultCharts'
import DataIncompletePrompt from '../components/DataIncompletePrompt'
import PageScaffold from '../components/PageScaffold'
import WorkspaceGrid from '../components/WorkspaceGrid'

/** Objects and lists as compact JSON; plain values as text. */
function show(value: unknown): string {
  return typeof value === 'object' ? JSON.stringify(value) : String(value)
}

/** Settings that are set: unset options and empty lists are left out. */
function Settings({ title, values }: { title: string; values: Record<string, unknown> }) {
  const set = Object.entries(values).filter(([, v]) => v !== null && !(Array.isArray(v) && v.length === 0))
  return (
    <div>
      <Text size="sm" fw={600} mb={4}>
        {title}
      </Text>
      <Table fz="xs">
        <Table.Tbody>
          {set.map(([k, v]) => (
            <Table.Tr key={k}>
              <Table.Td>{k}</Table.Td>
              <Table.Td ff="monospace" style={{ wordBreak: 'break-word' }}>
                {show(v)}
              </Table.Td>
            </Table.Tr>
          ))}
        </Table.Tbody>
      </Table>
    </div>
  )
}

function Review({ alpha, jobId }: { alpha: AlphaOut; jobId: string }) {
  const resultQ = useQuery({ queryKey: ['backtest-result', jobId], queryFn: () => getBacktestResult(jobId) })
  const review = useMutation({
    mutationFn: () =>
      postAlphaAssistBacktestReview({
        source_code: alpha.source_code,
        alpha_name: alpha.name,
        alpha_description: alpha.description,
        metrics: (resultQ.data?.metrics as Record<string, unknown>) ?? {},
      }),
  })
  return (
    <Stack gap="xs">
      <Group>
        <Button
          size="xs"
          variant="light"
          disabled={!resultQ.data}
          loading={review.isPending}
          onClick={() => review.mutate()}
        >
          Run AI review
        </Button>
      </Group>
      <ApiErrorAlert error={review.error} />
      {review.data && (
        <SimpleGrid cols={{ base: 1, sm: 2 }} spacing="lg">
          {(
            [
              ['Summary', review.data.summary_points],
              ['Risks', review.data.risk_points],
            ] as const
          ).map(([title, points]) => (
            <div key={title}>
              <Text fw={600} size="sm">
                {title}
              </Text>
              <List size="sm" spacing="xs">
                {points.map((p, i) => (
                  <List.Item key={i}>{p}</List.Item>
                ))}
              </List>
            </div>
          ))}
        </SimpleGrid>
      )}
    </Stack>
  )
}

function Results({ alpha, jobId }: { alpha: AlphaOut; jobId: string }) {
  const resultQ = useQuery({ queryKey: ['backtest-result', jobId], queryFn: () => getBacktestResult(jobId) })
  if (!resultQ.data) {
    return resultQ.error ? (
      <ApiErrorAlert error={resultQ.error} />
    ) : (
      <Text c="dimmed" size="sm">
        Loading results…
      </Text>
    )
  }
  return (
    <Stack gap="xl">
      <BacktestResultCharts data={resultQ.data} show="metrics" metricsStrip />
      <Review alpha={alpha} jobId={jobId} />
      <BacktestResultCharts data={resultQ.data} show="charts" balancedChartColumns />
    </Stack>
  )
}

function JobStatus({ jobId }: { jobId: string }) {
  const jobQ = useQuery({
    queryKey: ['backtest', jobId],
    queryFn: () => getBacktest(jobId),
    refetchInterval: (q) => (q.state.data?.finished_at ? false : 2000),
  })
  const running = !jobQ.data?.finished_at
  const logsQ = useQuery({
    queryKey: ['backtest-logs', jobId],
    queryFn: () => getBacktestLogs(jobId),
    refetchInterval: running ? 2500 : false,
  })
  const lines = (logsQ.data ?? []).map((l) => `[${l.ts}] ${l.message}`)
  if (jobQ.data?.error_message) lines.push(jobQ.data.error_message)
  return (
    <Stack gap="xs">
      <Group justify="space-between">
        <Text size="sm">
          Backtest: <strong>{jobQ.data?.status ?? 'loading'}</strong>
        </Text>
        <Button component={Link} size="xs" variant="default" to={`/backtests/${encodeURIComponent(jobId)}`}>
          Open job page
        </Button>
      </Group>
      {lines.length > 0 && (
        <ScrollArea.Autosize mah={240}>
          <Code block fz="xs">
            {lines.join('\n')}
          </Code>
        </ScrollArea.Autosize>
      )}
    </Stack>
  )
}

function Workspace({ alpha, alphaId }: { alpha: AlphaOut; alphaId: string }) {
  const qc = useQueryClient()
  const [params, setParams] = useSearchParams()
  const jobId = params.get('job')

  const { mutate: run, ...runState } = useMutation({
    mutationFn: () => runAlphaBacktest(alphaId),
    onSuccess: (job) => {
      setParams({ job: job.id }, { replace: true })
      void qc.invalidateQueries({ queryKey: ['backtests'] })
    },
  })
  const canRun = !alpha.error && alpha.backtest !== null && !runState.isPending
  const start = useCallback(() => {
    if (canRun) run()
  }, [canRun, run])

  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if ((e.metaKey || e.ctrlKey) && e.key === 'Enter' && !e.repeat) start()
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [start])

  // Shares its cache entry with JobStatus, which does the polling.
  const jobQ = useQuery({ queryKey: ['backtest', jobId], queryFn: () => getBacktest(jobId!), enabled: Boolean(jobId) })
  const lastQ = useQuery({
    queryKey: ['backtests', 'last-success', alphaId],
    queryFn: () => listBacktests({ alpha_id: alphaId, status: 'succeeded', limit: 1 }),
  })
  const current = jobId !== null && jobQ.data?.status === 'succeeded'
  const resultId = current ? jobId : (lastQ.data?.[0]?.id ?? null)

  return (
    <Stack gap="lg">
      <Group justify="space-between" align="flex-start">
        <div>
          <Title order={1}>{alpha.name}</Title>
          <Text c="dimmed" size="sm" style={{ whiteSpace: 'pre-line' }}>
            {alpha.description ?? alpha.file}
          </Text>
        </div>
        <Button color="yellow" disabled={!canRun} loading={runState.isPending} onClick={start}>
          Run backtest
        </Button>
      </Group>

      {alpha.error && (
        <Alert color="red" variant="light" title={`${alpha.file} cannot run`}>
          {alpha.error}
        </Alert>
      )}
      {!alpha.error && !alpha.backtest && (
        <Alert color="yellow" variant="light" title="No backtest settings">
          Add for example <Code>{'BACKTEST = {"index": "SP100"}'}</Code> to {alpha.file}.
        </Alert>
      )}
      {alpha.warnings.map((w) => (
        <Alert key={w} color="yellow" variant="light">
          {w}
        </Alert>
      ))}
      <ApiErrorAlert error={runState.error} />
      <DataIncompletePrompt error={runState.error} />

      <WorkspaceGrid
        primarySpan={7}
        align="flex-start"
        primary={
          <Stack gap="xs">
            <Text size="sm" c="dimmed">
              {alpha.file} (edit it on disk; this page follows)
            </Text>
            <ScrollArea.Autosize mah="min(720px, calc(100vh - 14rem))">
              <Code block fz="xs">
                {alpha.source_code}
              </Code>
            </ScrollArea.Autosize>
          </Stack>
        }
        secondary={
          <Paper withBorder p="md">
            <Stack gap="md">
              {jobId && <JobStatus jobId={jobId} />}
              <Settings title="Strategy (CONFIG)" values={alpha.finstrat_config} />
              {alpha.backtest && <Settings title="Backtest (BACKTEST)" values={{ ...alpha.backtest, ...alpha.backtest.finbt, finbt: null }} />}
            </Stack>
          </Paper>
        }
      />

      <Title order={2} size="h4">
        Results
      </Title>
      {jobId && !current && resultId && (
        <Alert variant="light" color="blue">
          These are from the last successful run, not the one in progress.
        </Alert>
      )}
      {resultId ? (
        <Results key={resultId} alpha={alpha} jobId={resultId} />
      ) : (
        <Text c="dimmed" size="sm">
          {lastQ.isLoading ? 'Looking for past runs…' : 'No finished backtest yet.'}
        </Text>
      )}
    </Stack>
  )
}

/** One algorithm: its file, settings, a Run button and the latest results. */
export default function AlgorithmPage() {
  const { alphaId = '' } = useParams<{ alphaId: string }>()
  const q = useQuery({ queryKey: ['alpha', alphaId], queryFn: () => getAlpha(alphaId), refetchInterval: 5000 })
  return (
    <PageScaffold size="fluid" px={{ base: 'sm', md: 'md' }}>
      <Button component={Link} to="/studio" variant="default" w="fit-content">
        ← Studio
      </Button>
      <ApiErrorAlert error={q.error} />
      {q.isLoading && (
        <Text c="dimmed" size="sm">
          Loading…
        </Text>
      )}
      {q.data && <Workspace key={alphaId} alpha={q.data} alphaId={alphaId} />}
    </PageScaffold>
  )
}
