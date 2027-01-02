import { Badge, Button, Paper, SimpleGrid, Table, Text, Title } from '@mantine/core'
import { useQuery } from '@tanstack/react-query'
import type { ReactNode } from 'react'
import { Link, useParams } from 'react-router-dom'
import { getScenarioSuite } from '../api/endpoints'
import type { ScenarioResult } from '../api/types'
import ApiErrorAlert from '../components/ApiErrorAlert'
import PageScaffold from '../components/PageScaffold'
import { formatMetricNumber } from '../lib/backtestCharts'
import { SignedPctText } from '../lib/signedPct'

const STATUS_COLOR: Record<string, string> = { succeeded: 'green', failed: 'red', running: 'blue', queued: 'gray' }

function Tile({ label, children }: { label: string; children: ReactNode }) {
  return (
    <Paper withBorder p="sm" radius="md">
      <Text size="xs" c="dimmed">
        {label}
      </Text>
      <Text fw={700} component="div">
        {children}
      </Text>
    </Paper>
  )
}

function Row({ r }: { r: ScenarioResult }) {
  const m = r.metrics
  return (
    <Table.Tr>
      <Table.Td>
        {r.job_id ? <Link to={`/backtests/${r.job_id}`}>{r.label}</Link> : r.label}
        <Text size="xs" c="dimmed">
          {r.regime}
        </Text>
      </Table.Td>
      <Table.Td>
        {r.start} to {r.end}
      </Table.Td>
      <Table.Td>
        <Badge color={STATUS_COLOR[r.status ?? ''] ?? 'gray'}>{r.status ?? 'cannot run'}</Badge>
      </Table.Td>
      {m ? (
        <>
          <Table.Td ta="right">
            <SignedPctText v={m.total_return_pct} />
          </Table.Td>
          <Table.Td ta="right">
            <SignedPctText v={m.excess_return_pct} />
          </Table.Td>
          <Table.Td ta="right">{formatMetricNumber(m.sharpe_ratio, 2)}</Table.Td>
          <Table.Td ta="right">{formatMetricNumber(m.max_drawdown_pct, 1)}%</Table.Td>
        </>
      ) : (
        <Table.Td colSpan={4}>
          <Text size="sm" c="dimmed" lineClamp={2}>
            {r.error_message?.split('\n')[0] ?? r.reason ?? ''}
          </Text>
        </Table.Td>
      )}
    </Table.Tr>
  )
}

/** Results of one scenario suite; polls while backtests are still running. */
export default function ScenarioSuitePage() {
  const { suiteId } = useParams<{ suiteId: string }>()
  const q = useQuery({
    queryKey: ['scenario-suite', suiteId],
    queryFn: () => getScenarioSuite(suiteId!),
    enabled: Boolean(suiteId),
    refetchInterval: (query) =>
      query.state.data?.scenarios.some((r) => r.status === 'queued' || r.status === 'running') ? 3000 : false,
  })
  const s = q.data
  return (
    <PageScaffold>
      <Button component={Link} to="/scenarios" variant="default">
        ← Scenarios
      </Button>
      <ApiErrorAlert error={q.error} />
      {q.isLoading && <Text c="dimmed">Loading…</Text>}
      {s && (
        <>
          <Title order={1}>{s.alpha_name ?? 'Scenario run'}</Title>
          <Text c="dimmed" size="sm">
            Universe {s.tier}, benchmark {String(s.config.benchmark_ticker ?? 'SPY')}, created{' '}
            {new Date(s.created_at).toLocaleString()}
          </Text>
          <SimpleGrid cols={{ base: 2, sm: 3, md: 6 }}>
            <Tile label="Finished">
              {s.summary.finished}/{s.summary.total}
            </Tile>
            <Tile label="Positive">{s.summary.positive}</Tile>
            <Tile label="Beat benchmark">{s.summary.beat_benchmark}</Tile>
            <Tile label="Median return">
              <SignedPctText v={s.summary.median_return_pct} />
            </Tile>
            <Tile label="Worst return">
              <SignedPctText v={s.summary.worst_return_pct} />
            </Tile>
            <Tile label="Worst drawdown">
              {s.summary.worst_drawdown_pct == null ? '—' : `${s.summary.worst_drawdown_pct.toFixed(1)}%`}
            </Tile>
          </SimpleGrid>
          <Table.ScrollContainer minWidth={720}>
            <Table striped>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Scenario</Table.Th>
                  <Table.Th>Window</Table.Th>
                  <Table.Th>Status</Table.Th>
                  <Table.Th ta="right">Return</Table.Th>
                  <Table.Th ta="right">vs benchmark</Table.Th>
                  <Table.Th ta="right">Sharpe</Table.Th>
                  <Table.Th ta="right">Max drawdown</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {s.scenarios.map((r) => (
                  <Row key={r.key} r={r} />
                ))}
              </Table.Tbody>
            </Table>
          </Table.ScrollContainer>
        </>
      )}
    </PageScaffold>
  )
}
