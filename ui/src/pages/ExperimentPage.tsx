import { Alert, Anchor, Badge, Button, Group, Paper, Progress, Select, Stack, Table, Text, Title, Tooltip } from '@mantine/core'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState } from 'react'
import { Link, useNavigate, useParams } from 'react-router-dom'
import { deleteExperiment, getBacktestLogs } from '../api/endpoints'
import type { ExperimentOut, TrainedModel } from '../api/types'
import ApiErrorAlert from '../components/ApiErrorAlert'
import PageScaffold from '../components/PageScaffold'
import { useExperiment, useModelCatalog } from '../hooks/useExperiments'
import { METRICS, metricText, relative, universeLabel, type MetricKey } from '../lib/modelLab'

const STATUS_COLOR: Record<string, string> = { succeeded: 'green', failed: 'red', running: 'blue', queued: 'gray' }

/** What the running model is doing now. */
function Running({ job }: { job: TrainedModel }) {
  const logs = useQuery({ queryKey: ['backtest-logs', job.id], queryFn: () => getBacktestLogs(job.id), refetchInterval: 2500 })
  return (
    <Text size="sm" c="dimmed">
      Training {job.network}: {logs.data?.at(-1)?.message ?? 'starting…'}
    </Text>
  )
}

function Comparison({ data, lossLabel }: { data: ExperimentOut; lossLabel: (name: string) => string }) {
  const [metric, setMetric] = useState<MetricKey>('sharpe_ratio')
  const networks = [...new Set(data.trials.map((t) => t.network))]
  const all = data.trials.map((t) => t.summary?.[metric])
  return (
    <Paper withBorder p="md" radius="md">
      <Group justify="space-between" mb="sm">
        <Title order={2} size="h4">
          Networks against losses
        </Title>
        <Select
          aria-label="Metric"
          w={220}
          allowDeselect={false}
          value={metric}
          onChange={(v) => setMetric(v as MetricKey)}
          data={METRICS.map(({ value, label }) => ({ value, label }))}
        />
      </Group>
      <Table.ScrollContainer minWidth={420}>
        <Table withColumnBorders>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>Network</Table.Th>
              {data.experiment.losses.map((l) => (
                <Table.Th key={l} ta="center">
                  {lossLabel(l)}
                </Table.Th>
              ))}
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {networks.map((n) => (
              <Table.Tr key={n}>
                <Table.Th scope="row">{n}</Table.Th>
                {data.experiment.losses.map((l) => {
                  const t = data.trials.find((x) => x.network === n && x.loss === l)
                  if (!t) return <Table.Td key={l} />
                  const share = relative(t.summary?.[metric], all, METRICS.find((m) => m.value === metric)!.lowerIsBetter)
                  const details = METRICS.map((m) => `${m.label} ${metricText(m.value, t.summary)}`).join(' · ')
                  return (
                    <Table.Td
                      key={l}
                      ta="center"
                      style={{
                        background:
                          share === null
                            ? undefined
                            : `color-mix(in srgb, var(--mantine-color-blue-6) ${Math.round(share * 40)}%, transparent)`,
                      }}
                    >
                      <Tooltip label={t.summary ? details : t.status} multiline maw={320}>
                        <Anchor component={Link} to={`/models/${data.id}/${t.id}`} c="inherit" fw={share === 1 ? 700 : 400} ff="monospace">
                          {t.summary ? metricText(metric, t.summary) : t.status}
                        </Anchor>
                      </Tooltip>
                    </Table.Td>
                  )
                })}
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      </Table.ScrollContainer>
      <Text size="xs" c="dimmed" mt="xs">
        The stronger the blue, the better within this table. Training losses are not shown here, because different losses have different units.
      </Text>
    </Paper>
  )
}

/** Whether the best ranking is more than luck, given how many models were tried. */
function LuckCheck({ data }: { data: ExperimentOut }) {
  const values = data.trials.flatMap((t) => (t.summary?.ic_t != null ? [t.summary.ic_t] : []))
  if (values.length === 0) return null
  const best = Math.max(...values)
  const passes = best > data.chance_t
  return (
    <Alert variant="light" color={passes ? 'green' : 'yellow'} title={passes ? 'More than luck within this experiment' : 'Could be luck'}>
      With {data.trials.length} {data.trials.length === 1 ? 'model' : 'models'}, the best IC t should be above {data.chance_t.toFixed(1)}. It
      is {best.toFixed(1)}. Every further experiment on the same years raises this bar.
    </Alert>
  )
}

/** One experiment: progress, the networks-by-losses grid and every model with its numbers. */
export default function ExperimentPage() {
  const { experimentId = '' } = useParams<{ experimentId: string }>()
  const navigate = useNavigate()
  const qc = useQueryClient()
  const q = useExperiment(experimentId)
  const catalog = useModelCatalog()
  const remove = useMutation({
    mutationFn: () => deleteExperiment(experimentId),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ['experiments'] })
      void navigate('/models')
    },
  })
  const lossLabel = (name: string) => catalog.data?.losses.find((l) => l.name === name)?.label ?? name
  const data = q.data
  const done = data?.trials.filter((t) => t.finished_at).length ?? 0
  const running = data?.trials.find((t) => t.status === 'running')
  const d = data?.experiment.dataset

  return (
    <PageScaffold>
      <Button component={Link} to="/models" variant="default" w="fit-content">
        ← Models
      </Button>
      <ApiErrorAlert error={q.error ?? remove.error} />
      {data && d && (
        <Stack gap="lg">
          <Group justify="space-between" align="flex-start">
            <div>
              <Title order={1}>{data.experiment.name}</Title>
              <Text c="dimmed" size="sm">
                {universeLabel(d)} · {d.features.length} features · {d.horizon} days ahead
                {d.neutral ? ' · beta and volatility removed' : ''} · tested from {d.first_test}
              </Text>
            </div>
            <Group>
              <Button component={Link} to={`/models/new?from=${data.id}`} variant="default">
                Change and run again
              </Button>
              <Button
                variant="light"
                color="red"
                loading={remove.isPending}
                onClick={() => {
                  if (window.confirm('Delete this experiment and all its results?')) remove.mutate()
                }}
              >
                Delete
              </Button>
            </Group>
          </Group>

          {done < data.trials.length && (
            <Stack gap={4}>
              <Progress value={(100 * done) / data.trials.length} aria-label="Models finished" />
              <Text size="sm">
                {done} of {data.trials.length} models finished
              </Text>
              {running && <Running key={running.id} job={running} />}
            </Stack>
          )}
          {done === data.trials.length && <LuckCheck data={data} />}
          <Comparison data={data} lossLabel={lossLabel} />

          <Table.ScrollContainer minWidth={900}>
            <Table striped highlightOnHover>
              <Table.Thead>
                <Table.Tr>
                  <Table.Th>Model</Table.Th>
                  <Table.Th>Loss</Table.Th>
                  <Table.Th>Status</Table.Th>
                  {METRICS.map((m) => (
                    <Table.Th key={m.value} ta="right">
                      {m.label}
                    </Table.Th>
                  ))}
                  <Table.Th ta="right">Test loss</Table.Th>
                  <Table.Th ta="right">Parameters</Table.Th>
                </Table.Tr>
              </Table.Thead>
              <Table.Tbody>
                {data.trials.map((t) => (
                  <Table.Tr key={t.id}>
                    <Table.Td>
                      <Anchor component={Link} to={`/models/${data.id}/${t.id}`} style={{ whiteSpace: 'nowrap' }}>
                        {t.network}
                      </Anchor>
                    </Table.Td>
                    <Table.Td>{lossLabel(t.loss)}</Table.Td>
                    <Table.Td>
                      <Badge variant="light" miw="max-content" color={STATUS_COLOR[t.status] ?? 'gray'}>
                        {t.status}
                      </Badge>
                    </Table.Td>
                    {METRICS.map((m) => (
                      <Table.Td key={m.value} ta="right" ff="monospace">
                        {metricText(m.value, t.summary)}
                      </Table.Td>
                    ))}
                    <Table.Td ta="right" ff="monospace">
                      {t.summary?.test_loss?.toFixed(4) ?? '–'}
                    </Table.Td>
                    <Table.Td ta="right" ff="monospace">
                      {t.summary?.parameters?.toLocaleString() ?? '–'}
                    </Table.Td>
                  </Table.Tr>
                ))}
              </Table.Tbody>
            </Table>
          </Table.ScrollContainer>
          <Text size="xs" c="dimmed">
            IC is the daily rank correlation between prediction and later return. Accuracy is the share of stocks put on the
            right side of the day&apos;s middle; 50% is a coin flip.
          </Text>
        </Stack>
      )}
    </PageScaffold>
  )
}
