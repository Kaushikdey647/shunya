import {
  Button,
  Checkbox,
  Group,
  NumberInput,
  Paper,
  SegmentedControl,
  Select,
  SimpleGrid,
  Stack,
  Switch,
  Text,
  TextInput,
  Title,
} from '@mantine/core'
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { useState, type ReactNode } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { createExperiment, listEquityIndices, listUniverses } from '../api/endpoints'
import type { Experiment, LiquidityTier, ModelCatalog, ModelDataset, NetworkSpec } from '../api/types'
import ApiErrorAlert from '../components/ApiErrorAlert'
import DataIncompletePrompt from '../components/DataIncompletePrompt'
import NetworkEditor from '../components/NetworkEditor'
import PageScaffold from '../components/PageScaffold'
import { useExperiment, useModelCatalog } from '../hooks/useExperiments'
import { NETWORK_NAMES, problem, TIER_LABELS } from '../lib/modelLab'

function Section({ title, hint, children }: { title: string; hint: string; children: ReactNode }) {
  return (
    <Paper withBorder p="md" radius="md" component="section" aria-label={title}>
      <Stack gap="md">
        <div>
          <Title order={2} size="h4">
            {title}
          </Title>
          <Text size="sm" c="dimmed">
            {hint}
          </Text>
        </div>
        {children}
      </Stack>
    </Paper>
  )
}

/** ``kind:value`` of the chosen stocks for one select over tiers, indexes and saved universes. */
function universeValue(d: ModelDataset): string {
  if (d.tier) return `tier:${d.tier}`
  return d.index ? `index:${d.index}` : `universe:${d.universe_id}`
}

function UniverseSelect({ value, onChange }: { value: ModelDataset; onChange: (v: Partial<ModelDataset>) => void }) {
  const indices = useQuery({ queryKey: ['indices'], queryFn: listEquityIndices })
  const universes = useQuery({ queryKey: ['universes', 'all'], queryFn: () => listUniverses({ limit: 200 }) })
  const pick = (v: string | null) => {
    if (!v) return
    const [kind, ...rest] = v.split(':')
    const id = rest.join(':')
    onChange({
      tier: kind === 'tier' ? (id as LiquidityTier) : null,
      index: kind === 'index' ? id : null,
      universe_id: kind === 'universe' ? id : null,
    })
  }
  return (
    <Select
      label="Stocks"
      description="Only the most traded lists include companies that were delisted later."
      w={340}
      searchable
      allowDeselect={false}
      value={universeValue(value)}
      onChange={pick}
      data={[
        { group: 'Most traded each month', items: Object.entries(TIER_LABELS).map(([k, label]) => ({ value: `tier:${k}`, label })) },
        { group: 'Indexes', items: (indices.data ?? []).map((i) => ({ value: `index:${i.code}`, label: i.display_name })) },
        { group: 'Saved universes', items: (universes.data ?? []).map((u) => ({ value: `universe:${u.id}`, label: u.name })) },
      ].filter((g) => g.items.length > 0)}
    />
  )
}

function FeaturePicker({ catalog, value, onChange }: { catalog: ModelCatalog; value: string[]; onChange: (v: string[]) => void }) {
  const groups = [...new Set(catalog.features.map((f) => f.group))]
  return (
    <SimpleGrid cols={{ base: 1, sm: 2, lg: 4 }}>
      {groups.map((group) => {
        const names = catalog.features.filter((f) => f.group === group).map((f) => f.name)
        const chosen = names.filter((n) => value.includes(n)).length
        return (
          <Stack key={group} gap={6}>
            <Checkbox
              fw={600}
              label={`${group} (${chosen}/${names.length})`}
              checked={chosen === names.length}
              indeterminate={chosen > 0 && chosen < names.length}
              onChange={() =>
                onChange(
                  chosen === names.length ? value.filter((v) => !names.includes(v)) : [...new Set([...value, ...names])],
                )
              }
            />
            {catalog.features
              .filter((f) => f.group === group)
              .map((f) => (
                <Checkbox
                  key={f.name}
                  ml="md"
                  size="xs"
                  label={f.label}
                  checked={value.includes(f.name)}
                  onChange={() =>
                    onChange(value.includes(f.name) ? value.filter((v) => v !== f.name) : [...value, f.name])
                  }
                />
              ))}
          </Stack>
        )
      })}
    </SimpleGrid>
  )
}

type Row = { key: number; network: NetworkSpec }

function Builder({ catalog, start }: { catalog: ModelCatalog; start: Experiment }) {
  const navigate = useNavigate()
  const qc = useQueryClient()
  const [draft, setDraft] = useState(start)
  // Networks have no id of their own; a key keeps each editor's text while others are removed.
  const [rows, setRows] = useState<Row[]>(() => start.networks.map((network, key) => ({ key, network })))
  const experiment: Experiment = { ...draft, networks: rows.map((r) => r.network) }
  const create = useMutation({
    mutationFn: () => createExperiment(experiment),
    onSuccess: (e) => {
      void qc.invalidateQueries({ queryKey: ['experiments'] })
      void navigate(`/models/${e.id}`)
    },
  })

  const dataset = (v: Partial<ModelDataset>) => setDraft((d) => ({ ...d, dataset: { ...d.dataset, ...v } }))
  const number = <S extends 'dataset' | 'training' | 'portfolio'>(
    section: S,
    key: keyof Experiment[S] & string,
    label: string,
    description: string,
    range: { min: number; max: number; step?: number; scale?: number },
  ) => {
    const scale = range.scale ?? 1
    return (
      <NumberInput
        label={label}
        description={description}
        min={range.min}
        max={range.max}
        step={range.step ?? 1}
        decimalScale={6}
        clampBehavior="strict"
        value={Number(((draft[section][key] as number) * scale).toPrecision(12))}
        onChange={(v) =>
          v !== '' &&
          setDraft((d) => ({ ...d, [section]: { ...d[section], [key]: Number((Number(v) / scale).toPrecision(12)) } }))
        }
      />
    )
  }

  const toggleLoss = (name: string) =>
    setDraft((d) => ({
      ...d,
      losses: d.losses.includes(name) ? d.losses.filter((l) => l !== name) : [...d.losses, name],
    }))
  const issue = problem(experiment, catalog.max_models)
  const count = rows.length * draft.losses.length
  const usesWeights = catalog.losses.some((l) => l.portfolio && draft.losses.includes(l.name))

  return (
    <Stack gap="lg">
      <TextInput
        label="Name"
        placeholder="For example: depth against loss, top 500"
        maxLength={100}
        w={420}
        maw="100%"
        value={draft.name}
        onChange={(e) => {
          const name = e.currentTarget.value
          setDraft((d) => ({ ...d, name }))
        }}
      />

      <Section title="1. Dataset" hint="Which stocks, what the model sees about them, and what it has to predict.">
        <Group align="flex-start">
          <UniverseSelect value={draft.dataset} onChange={dataset} />
          <Select
            label="Feature scale"
            description="How stocks are made comparable each day."
            w={220}
            allowDeselect={false}
            value={draft.dataset.scaling}
            onChange={(v) => dataset({ scaling: v as ModelDataset['scaling'] })}
            data={[
              { value: 'rank', label: 'Rank' },
              { value: 'zscore', label: 'Z-score' },
              { value: 'none', label: 'As is' },
            ]}
          />
        </Group>
        <FeaturePicker catalog={catalog} value={draft.dataset.features} onChange={(features) => dataset({ features })} />
        <SimpleGrid cols={{ base: 1, sm: 3 }}>
          {number('dataset', 'horizon', 'Days ahead', 'Trading days the prediction covers. Position losses use 1.', { min: 1, max: 126 })}
          <TextInput
            type="date"
            label="First predicted day"
            description="Earlier data only trains. Data starts in 2016."
            value={draft.dataset.first_test}
            onChange={(e) => {
              const first_test = e.currentTarget.value
              if (first_test) dataset({ first_test })
            }}
          />
          {number('dataset', 'valid_days', 'Validation days', 'Latest days before each test year, used to stop training.', { min: 20, max: 756 })}
        </SimpleGrid>
        <Switch
          label="Ignore beta and volatility"
          description="Without this, ranking models mostly learn to prefer calm stocks. Position losses are not affected."
          checked={draft.dataset.neutral}
          onChange={(e) => dataset({ neutral: e.currentTarget.checked })}
        />
      </Section>

      <Section title="2. Networks" hint="Add as many as you want to compare, including one type with different sizes.">
        {rows.map((row) => (
          <NetworkEditor
            key={row.key}
            value={row.network}
            onChange={(network) => setRows((all) => all.map((r) => (r.key === row.key ? { ...r, network } : r)))}
            onRemove={() => setRows((all) => all.filter((r) => r.key !== row.key))}
          />
        ))}
        <SimpleGrid cols={{ base: 1, sm: 2, lg: 4 }}>
          {catalog.networks.map((n) => (
            <Stack key={n.kind} gap={4}>
              <Button
                variant="default"
                disabled={n.kind === 'linear' && rows.some((r) => r.network.kind === 'linear')}
                onClick={() =>
                  setRows((all) => [...all, { key: Math.max(-1, ...all.map((r) => r.key)) + 1, network: n.defaults }])
                }
              >
                Add {NETWORK_NAMES[n.kind]}
              </Button>
              <Text size="xs" c="dimmed">
                {n.description}
              </Text>
            </Stack>
          ))}
        </SimpleGrid>
      </Section>

      <Section title="3. Loss functions" hint="What counts as a mistake. Every network is trained with every loss you tick.">
        <SimpleGrid cols={{ base: 1, md: 2 }}>
          {[false, true].map((portfolio) => (
            <Stack key={String(portfolio)} gap="sm">
              <Text size="sm" fw={600}>
                {portfolio ? 'Learn the positions directly' : 'Learn to rank stocks'}
              </Text>
              {catalog.losses
                .filter((l) => l.portfolio === portfolio)
                .map((l) => (
                  <Checkbox
                    key={l.name}
                    label={l.label}
                    description={l.description}
                    checked={draft.losses.includes(l.name)}
                    onChange={() => toggleLoss(l.name)}
                  />
                ))}
            </Stack>
          ))}
        </SimpleGrid>
      </Section>

      <Section title="4. Training" hint="The defaults are a sensible start. Each test year gets newly trained networks.">
        <SimpleGrid cols={{ base: 1, xs: 2, md: 5 }}>
          {number('training', 'epochs', 'Most passes', 'Over the training data', { min: 1, max: 300 })}
          {number('training', 'patience', 'Patience', 'Passes without progress', { min: 1, max: 100 })}
          {number('training', 'learning_rate', 'Learning rate', 'Step size', { min: 0.00001, max: 0.1, step: 0.0005 })}
          {number('training', 'weight_decay', 'Weight decay', 'Keeps weights small', { min: 0, max: 1, step: 0.01 })}
          {number('training', 'seeds', 'Networks averaged', 'More is steadier, slower', { min: 1, max: 10 })}
        </SimpleGrid>
      </Section>

      <Section title="5. Portfolio" hint="How predictions are traded in the backtest. Orders fill at the next open.">
        <Group align="flex-end">
          <SegmentedControl
            aria-label="Positions"
            value={draft.portfolio.long_only ? 'long' : 'both'}
            onChange={(v) => setDraft((d) => ({ ...d, portfolio: { ...d.portfolio, long_only: v === 'long' } }))}
            data={[
              { value: 'both', label: 'Buy and short' },
              { value: 'long', label: 'Buy only' },
            ]}
          />
          {number('portfolio', 'max_weight', 'Largest position (%)', 'For ranking losses', { min: 0.1, max: 100, scale: 100 })}
          {usesWeights &&
            number('portfolio', 'cost', 'Training cost (%)', 'Per amount traded, for position losses', { min: 0, max: 5, step: 0.05, scale: 100 })}
        </Group>
      </Section>

      <ApiErrorAlert error={create.error} />
      <DataIncompletePrompt error={create.error} />
      <Group>
        <Button color="yellow" size="md" disabled={issue !== null} loading={create.isPending} onClick={() => create.mutate()}>
          Train {count} {count === 1 ? 'model' : 'models'}
        </Button>
        <Text size="sm" c="dimmed">
          {issue ?? `${rows.length} × ${draft.losses.length}. They train one after another and other backtests wait behind them.`}
        </Text>
      </Group>
    </Stack>
  )
}

/** Put together an experiment from data, networks, losses and training settings; ``?from=`` copies an earlier one. */
export default function NewExperimentPage() {
  const [params] = useSearchParams()
  const from = params.get('from')
  const catalog = useModelCatalog()
  const source = useExperiment(from)
  const start = from ? source.data && { ...source.data.experiment, name: '' } : catalog.data && { ...catalog.data.defaults, name: '' }
  return (
    <PageScaffold>
      <Button component={Link} to="/models" variant="default" w="fit-content">
        ← Models
      </Button>
      <Title order={1}>New experiment</Title>
      <ApiErrorAlert error={catalog.error ?? source.error} />
      {catalog.data && start && <Builder key={from ?? 'new'} catalog={catalog.data} start={start} />}
    </PageScaffold>
  )
}
