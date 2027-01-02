import { ActionIcon, Group, NumberInput, Paper, Text, TextInput } from '@mantine/core'
import { useState } from 'react'
import type { NetworkSpec } from '../api/types'
import { NETWORK_NAMES, parseLayers } from '../lib/modelLab'

function Layers({ value, onChange }: { value: number[]; onChange: (v: number[]) => void }) {
  const [text, setText] = useState(value.join(', '))
  return (
    <TextInput
      label="Units per layer"
      w={150}
      value={text}
      error={parseLayers(text) ? undefined : 'For example 32, 16'}
      onChange={(e) => {
        setText(e.currentTarget.value)
        onChange(parseLayers(e.currentTarget.value) ?? [])
      }}
    />
  )
}

/** One network of an experiment, with the settings its type has. */
export default function NetworkEditor({
  value,
  onChange,
  onRemove,
}: {
  value: NetworkSpec
  onChange: (v: NetworkSpec) => void
  onRemove: () => void
}) {
  const number = (key: string, label: string, min: number, max: number, step = 1) => (
    <NumberInput
      key={key}
      label={label}
      w={120}
      min={min}
      max={max}
      step={step}
      clampBehavior="strict"
      value={(value as unknown as Record<string, number>)[key]}
      onChange={(v) => v !== '' && onChange({ ...value, [key]: Number(v) } as NetworkSpec)}
    />
  )
  return (
    <Paper withBorder p="sm" radius="md">
      <Group align="flex-end" gap="sm">
        <Text fw={600} w={90} pb={8}>
          {NETWORK_NAMES[value.kind]}
        </Text>
        {value.kind === 'linear' && (
          <Text size="sm" c="dimmed" pb={8}>
            Nothing to set. The baseline to beat.
          </Text>
        )}
        {value.kind === 'mlp' && <Layers value={value.hidden} onChange={(hidden) => onChange({ ...value, hidden })} />}
        {value.kind === 'gru' && [number('hidden', 'Units', 1, 256), number('lookback', 'Days it reads', 2, 60)]}
        {value.kind === 'attention' && [number('width', 'Units per stock', 1, 256), number('heads', 'Heads', 1, 16)]}
        {value.kind !== 'linear' && number('dropout', 'Dropout', 0, 0.8, 0.05)}
        <ActionIcon variant="subtle" color="red" ml="auto" mb={4} aria-label={`Remove ${NETWORK_NAMES[value.kind]}`} onClick={onRemove}>
          ×
        </ActionIcon>
      </Group>
    </Paper>
  )
}
