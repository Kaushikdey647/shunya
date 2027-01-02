import { Alert, Button, Code, Group, Paper, Select, SimpleGrid, Stack, Table, Text, Title } from '@mantine/core'
import { useQuery } from '@tanstack/react-query'
import { useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Legend, Line, LineChart, Tooltip, XAxis, YAxis } from 'recharts'
import { getBacktestLogs, getBacktestResult } from '../api/endpoints'
import type { TrainingReport } from '../api/types'
import ApiErrorAlert from '../components/ApiErrorAlert'
import BacktestResultCharts from '../components/BacktestResultCharts'
import { useBacktestChartTheme } from '../components/backtest/useBacktestChartTheme'
import { RechartsPanel } from '../components/charts/RechartsPanel'
import Stat from '../components/live/Stat'
import PageScaffold from '../components/PageScaffold'
import { useExperiment, useModelCatalog } from '../hooks/useExperiments'
import { lossCurve } from '../lib/modelLab'

const fixed = (v: number | null | undefined, digits: number) => (v == null ? '–' : v.toFixed(digits))
const percent = (v: number | null | undefined) => (v == null ? '–' : `${(v * 100).toFixed(1)}%`)

function LossCurves({ report }: { report: TrainingReport }) {
  const c = useBacktestChartTheme()
  const [year, setYear] = useState(report.folds.at(-1)!.label)
  const curve = lossCurve(report.folds.find((f) => f.label === year)!)
  return (
    <Paper withBorder p="md" radius="md">
      <Group justify="space-between" mb="sm">
        <Title order={3} size="h5">
          Loss while training
        </Title>
        <Select
          aria-label="Test year"
          w={130}
          allowDeselect={false}
          value={year}
          onChange={(v) => v && setYear(v)}
          data={report.folds.map((f) => f.label)}
        />
      </Group>
      <RechartsPanel heightPx={240} dataLength={curve.length}>
        <LineChart data={curve} margin={{ top: 8, right: 12, bottom: 4, left: 0 }}>
          <CartesianGrid stroke={c.gridStroke} vertical={false} />
          <XAxis dataKey="epoch" tick={c.chartAxisStyle} />
          <YAxis tick={c.chartAxisStyle} width={64} domain={['auto', 'auto']} tickFormatter={(v: number) => v.toPrecision(3)} />
          <Tooltip contentStyle={c.tooltipStyle} formatter={(v: number) => v.toFixed(4)} labelFormatter={(l) => `Pass ${l}`} />
          <Legend formatter={(name) => <span style={{ color: c.textColor }}>{name}</span>} />
          <Line dataKey="train" name="Training" stroke={c.concBlue} strokeWidth={2} dot={curve.length < 3} isAnimationActive={false} />
          <Line dataKey="valid" name="Validation" stroke={c.accent} strokeWidth={2} dot={curve.length < 3} isAnimationActive={false} />
        </LineChart>
      </RechartsPanel>
      <Text size="xs" c="dimmed">
        Networks that predict {year}. Lower is better. Training falling while validation rises means it memorizes.
      </Text>
    </Paper>
  )
}

function Importance({ report, label }: { report: TrainingReport; label: (name: string) => string }) {
  const c = useBacktestChartTheme()
  const rows = [...report.dataset.features].sort((a, b) => b.ic_drop - a.ic_drop).map((f) => ({ ...f, label: label(f.name) }))
  return (
    <Paper withBorder p="md" radius="md">
      <Title order={3} size="h5" mb="sm">
        What it relies on
      </Title>
      <RechartsPanel heightPx={Math.max(120, rows.length * 22 + 30)} dataLength={rows.length}>
        <BarChart data={rows} layout="vertical" margin={{ top: 0, right: 12, bottom: 4, left: 0 }}>
          <CartesianGrid stroke={c.gridStroke} horizontal={false} />
          <XAxis type="number" tick={c.chartAxisStyle} tickFormatter={(v: number) => v.toFixed(3)} />
          <YAxis type="category" dataKey="label" width={230} tick={c.chartAxisStyle} interval={0} />
          <Tooltip contentStyle={c.tooltipStyle} formatter={(v: number) => v.toFixed(4)} />
          <Bar dataKey="ic_drop" name="IC lost without it" fill={c.concBlue} radius={[0, 4, 4, 0]} barSize={12} isAnimationActive={false} />
        </BarChart>
      </RechartsPanel>
      <Text size="xs" c="dimmed">
        How much IC the last test year loses when the feature is shuffled between stocks. Below zero, it did harm.
      </Text>
    </Paper>
  )
}

function Report({ report, featureLabel }: { report: TrainingReport; featureLabel: (name: string) => string }) {
  const { dataset } = report
  return (
    <Stack gap="lg">
      <SimpleGrid cols={{ base: 2, md: 4 }}>
        <Stat label="IC (unseen years)" value={`${fixed(report.ic, 3)} (t ${fixed(report.ic_t, 1)})`} />
        <Stat label="Accuracy" value={percent(report.accuracy)} />
        <Stat label="Loss: validation / test" value={`${fixed(report.valid_loss, 4)} / ${fixed(report.test_loss, 4)}`} />
        <Stat label="Same stocks, equal weight" value={`Sharpe ${fixed(report.equal_weight.sharpe_ratio, 2)}`} />
      </SimpleGrid>
      <SimpleGrid cols={{ base: 1, lg: 2 }} style={{ alignItems: 'start' }}>
        <LossCurves report={report} />
        <Importance report={report} label={featureLabel} />
      </SimpleGrid>
      <Title order={2} size="h4">
        Year by year
      </Title>
      <Table.ScrollContainer minWidth={760}>
        <Table striped>
          <Table.Thead>
            <Table.Tr>
              <Table.Th>Predicted year</Table.Th>
              <Table.Th>Trained on</Table.Th>
              <Table.Th>Validated on</Table.Th>
              <Table.Th ta="right">Examples</Table.Th>
              <Table.Th ta="right">Validation loss</Table.Th>
              <Table.Th ta="right">Test loss</Table.Th>
              <Table.Th ta="right">IC</Table.Th>
              <Table.Th ta="right">Accuracy</Table.Th>
              <Table.Th ta="right">Best pass</Table.Th>
            </Table.Tr>
          </Table.Thead>
          <Table.Tbody>
            {report.folds.map((f) => (
              <Table.Tr key={f.label}>
                <Table.Td>{f.label}</Table.Td>
                <Table.Td>
                  {f.train.start} to {f.train.end}
                </Table.Td>
                <Table.Td>
                  {f.valid.start} to {f.valid.end}
                </Table.Td>
                <Table.Td ta="right">{f.train.samples.toLocaleString()}</Table.Td>
                <Table.Td ta="right">{fixed(f.valid_loss, 4)}</Table.Td>
                <Table.Td ta="right">{fixed(f.test_loss, 4)}</Table.Td>
                <Table.Td ta="right">{fixed(f.ic, 3)}</Table.Td>
                <Table.Td ta="right">{percent(f.accuracy)}</Table.Td>
                <Table.Td ta="right">{f.networks.map((n) => n.best_epoch).join(', ')}</Table.Td>
              </Table.Tr>
            ))}
          </Table.Tbody>
        </Table>
      </Table.ScrollContainer>
      <Text size="xs" c="dimmed">
        Best pass is the one each network was kept from. If it is often the last allowed pass, give training more passes.
      </Text>
      <SimpleGrid cols={{ base: 1, lg: 2 }}>
        <div>
          <Title order={2} size="h4" mb="xs">
            Network
          </Title>
          <Text size="sm" mb="xs">
            {report.architecture.parameters.toLocaleString()} parameters
          </Text>
          <Code block fz="xs">
            {report.architecture.text}
          </Code>
        </div>
        <div>
          <Title order={2} size="h4" mb="xs">
            Dataset
          </Title>
          <Text size="sm" mb="xs">
            {dataset.start} to {dataset.end} · {dataset.stocks.toLocaleString()} stocks, about {Math.round(dataset.stocks_per_day)} a day ·{' '}
            {dataset.samples.toLocaleString()} examples
          </Text>
          <Table fz="xs">
            <Table.Thead>
              <Table.Tr>
                <Table.Th>Feature</Table.Th>
                <Table.Th ta="right">Has a value</Table.Th>
              </Table.Tr>
            </Table.Thead>
            <Table.Tbody>
              {dataset.features.map((f) => (
                <Table.Tr key={f.name}>
                  <Table.Td>{featureLabel(f.name)}</Table.Td>
                  <Table.Td ta="right">{percent(f.coverage)}</Table.Td>
                </Table.Tr>
              ))}
            </Table.Tbody>
          </Table>
        </div>
      </SimpleGrid>
    </Stack>
  )
}

/** One trained model: how it learned, how well it predicts, and what trading it would have earned. */
export default function TrainedModelPage() {
  const { experimentId = '', jobId = '' } = useParams<{ experimentId: string; jobId: string }>()
  const experiment = useExperiment(experimentId)
  const catalog = useModelCatalog()
  const model = experiment.data?.trials.find((t) => t.id === jobId)
  const finished = model?.status === 'succeeded'
  const result = useQuery({ queryKey: ['backtest-result', jobId], queryFn: () => getBacktestResult(jobId), enabled: finished })
  const logs = useQuery({
    queryKey: ['backtest-logs', jobId],
    queryFn: () => getBacktestLogs(jobId),
    refetchInterval: model && !model.finished_at ? 2500 : false,
  })
  const loss = catalog.data?.losses.find((l) => l.name === model?.loss)
  const featureLabel = (name: string) => catalog.data?.features.find((f) => f.name === name)?.label ?? name
  return (
    <PageScaffold>
      <Button component={Link} to={`/models/${encodeURIComponent(experimentId)}`} variant="default" w="fit-content">
        ← {experiment.data?.experiment.name ?? 'Experiment'}
      </Button>
      <ApiErrorAlert error={experiment.error ?? result.error} />
      {model && (
        <div>
          <Title order={1}>{model.network}</Title>
          <Text c="dimmed" size="sm">
            {loss ? `${loss.label}: ${loss.description}` : model.loss}
          </Text>
        </div>
      )}
      {model?.status === 'failed' && (
        <Alert color="red" variant="light" title="Training failed">
          {model.error_message?.split('\n')[0]}
        </Alert>
      )}
      {model && !finished && (
        <Code block fz="xs">
          {(logs.data ?? []).map((l) => l.message).join('\n') || 'Waiting for its turn.'}
        </Code>
      )}
      {result.data?.training && <Report report={result.data.training} featureLabel={featureLabel} />}
      {result.data && (
        <Stack gap="xl">
          <Title order={2} size="h4">
            Trading it
          </Title>
          <BacktestResultCharts data={result.data} show="metrics" metricsStrip />
          <BacktestResultCharts data={result.data} show="charts" balancedChartColumns />
        </Stack>
      )}
    </PageScaffold>
  )
}
