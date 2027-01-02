import { Badge, Button, Checkbox, Group, NumberInput, Paper, Select, Stack, Table, Text, Title } from '@mantine/core'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { checkScenarios, createScenarioSuite, listScenarioSuites, startDownload } from '../api/endpoints'
import type { LiquidityTier, ScenarioFeasibility, ScenarioSuiteCreate } from '../api/types'
import ApiErrorAlert from '../components/ApiErrorAlert'
import PageScaffold from '../components/PageScaffold'
import { useRunnableAlgorithms } from '../hooks/useAlgorithms'
import { SignedPctText } from '../lib/signedPct'

const TIERS: { value: LiquidityTier; label: string }[] = [
  { value: 'top100', label: 'Top 100 most traded' },
  { value: 'top200', label: 'Top 200' },
  { value: 'top500', label: 'Top 500' },
  { value: 'top1000', label: 'Top 1000' },
]

/** One download that fills the gaps of every blocked scenario of a dataset. */
function missingDownload(rows: ScenarioFeasibility[]) {
  const blocked = rows.filter((r) => r.missing_tickers.length > 0)
  if (blocked.length === 0) return null
  const dataset = blocked[0]!.missing_dataset ?? 'daily'
  const same = blocked.filter((r) => (r.missing_dataset ?? 'daily') === dataset)
  return {
    dataset,
    tickers: [...new Set(same.flatMap((r) => r.missing_tickers))].sort(),
    start: same.map((r) => r.data_start).sort()[0]!,
    end: same.map((r) => r.end).sort().at(-1)!,
  }
}

/** Create scenario suites (one backtest per historical event) and list earlier ones. */
export default function ScenariosPage() {
  const navigate = useNavigate()
  const qc = useQueryClient()
  const [alphaId, setAlphaId] = useState<string | null>(null)
  const [tier, setTier] = useState<LiquidityTier>('top500')
  const [warmup, setWarmup] = useState<number>(400)
  const [includeTest, setIncludeTest] = useState(false)

  const algorithms = useRunnableAlgorithms()
  const suitesQ = useQuery({
    queryKey: ['scenario-suites'],
    queryFn: listScenarioSuites,
    refetchInterval: (q) => (q.state.data?.some((s) => s.summary.finished < s.summary.total) ? 5000 : false),
  })
  const body = (): ScenarioSuiteCreate => ({
    alpha_id: alphaId!,
    tier,
    warmup_days: warmup,
    include_test_period: includeTest,
  })
  const check = useMutation({ mutationFn: () => checkScenarios(body()) })
  const create = useMutation({
    mutationFn: () => createScenarioSuite(body()),
    onSuccess: (s) => {
      void qc.invalidateQueries({ queryKey: ['scenario-suites'] })
      void navigate(`/scenarios/${s.id}`)
    },
  })
  const gaps = check.data ? missingDownload(check.data) : null
  const download = useMutation({
    mutationFn: () => startDownload(gaps!),
    onSuccess: () => void navigate('/downloads'),
  })

  return (
    <PageScaffold>
      <Title order={1}>Scenarios</Title>
      <Text c="dimmed" size="sm">
        Run one alpha through historical market events, five months either side of each. Members are the most traded
        companies as known at the start of each window, including ones that were delisted later.
      </Text>

      <Paper withBorder p="md" radius="md">
        <Stack gap="md">
          <Group align="flex-end" wrap="wrap">
            <Select
              label="Alpha"
              placeholder={algorithms.isLoading ? 'Loading…' : 'Select…'}
              data={algorithms.options}
              value={alphaId}
              onChange={(v) => {
                setAlphaId(v)
                check.reset()
              }}
              searchable
              miw={260}
            />
            <Select
              label="Universe"
              data={TIERS}
              value={tier}
              allowDeselect={false}
              onChange={(v) => {
                setTier(v as LiquidityTier)
                check.reset()
              }}
            />
            <NumberInput
              label="Warm-up (calendar days)"
              value={warmup}
              onChange={(v) => setWarmup(Number(v))}
              min={0}
              max={1500}
              w={190}
            />
          </Group>
          <Checkbox
            label="Include scenarios in the test period (2025 onward)"
            checked={includeTest}
            onChange={(e) => {
              setIncludeTest(e.currentTarget.checked)
              check.reset()
            }}
          />
          <Group>
            <Button variant="default" disabled={!alphaId} loading={check.isPending} onClick={() => check.mutate()}>
              Check data
            </Button>
            <Button color="yellow" disabled={!alphaId} loading={create.isPending} onClick={() => create.mutate()}>
              Run scenarios
            </Button>
          </Group>
          <ApiErrorAlert error={algorithms.error ?? check.error ?? create.error ?? download.error} />
          {check.data && (
            <Table striped>
              <Table.Tbody>
                {check.data.map((r) => (
                  <Table.Tr key={r.key}>
                    <Table.Td>{r.label}</Table.Td>
                    <Table.Td>
                      {r.start} to {r.end}
                    </Table.Td>
                    <Table.Td>
                      <Badge color={r.feasible ? 'green' : 'gray'}>{r.feasible ? 'ready' : 'cannot run'}</Badge>
                    </Table.Td>
                    <Table.Td>
                      <Text size="sm" c="dimmed">
                        {r.reason ?? `${r.members} members`}
                      </Text>
                    </Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          )}
          {gaps && (
            <Group>
              <Button size="compact-sm" loading={download.isPending} onClick={() => download.mutate()}>
                Download missing {gaps.dataset === 'preclose' ? 'pre-close ' : ''}bars ({gaps.tickers.length} symbols)
              </Button>
            </Group>
          )}
        </Stack>
      </Paper>

      <Title order={2} size="h4">
        Earlier runs
      </Title>
      <ApiErrorAlert error={suitesQ.error} />
      {suitesQ.data?.length === 0 && (
        <Text c="dimmed" size="sm">
          No scenario runs yet.
        </Text>
      )}
      {(suitesQ.data?.length ?? 0) > 0 && (
        <Table.ScrollContainer minWidth={640}>
          <Table striped highlightOnHover>
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Alpha</Table.Th>
                <Table.Th>Universe</Table.Th>
                <Table.Th>Finished</Table.Th>
                <Table.Th>Positive</Table.Th>
                <Table.Th>Median return</Table.Th>
                <Table.Th>Worst return</Table.Th>
                <Table.Th>Created</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {suitesQ.data!.map((s) => (
                <Table.Tr key={s.id}>
                  <Table.Td>
                    <Link to={`/scenarios/${s.id}`}>{s.alpha_name ?? s.alpha_id}</Link>
                  </Table.Td>
                  <Table.Td>{TIERS.find((t) => t.value === s.tier)?.label ?? s.tier}</Table.Td>
                  <Table.Td>
                    {s.summary.finished}/{s.summary.total}
                  </Table.Td>
                  <Table.Td>{s.summary.positive}</Table.Td>
                  <Table.Td>
                    <SignedPctText v={s.summary.median_return_pct} />
                  </Table.Td>
                  <Table.Td>
                    <SignedPctText v={s.summary.worst_return_pct} />
                  </Table.Td>
                  <Table.Td>{new Date(s.created_at).toLocaleString()}</Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        </Table.ScrollContainer>
      )}
    </PageScaffold>
  )
}
