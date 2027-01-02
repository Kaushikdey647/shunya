import { describe, expect, it } from 'vitest'
import type { Experiment, TrainingFold } from '../api/types'
import { lossCurve, metricText, parseLayers, problem, relative } from './modelLab'

const experiment: Experiment = {
  name: 'x',
  notes: null,
  dataset: {
    tier: 'top500', index: null, universe_id: null, features: ['beta'], scaling: 'rank', horizon: 21, neutral: true,
    first_test: '2019-01-01', valid_days: 252,
  },
  networks: [{ kind: 'linear' }],
  losses: ['ic'],
  training: { epochs: 1, patience: 1, learning_rate: 0.001, weight_decay: 0, seeds: 1 },
  portfolio: { long_only: false, max_weight: 0.05, cost: 0.001 },
}

describe('problem', () => {
  it('accepts a complete experiment and names what is missing', () => {
    expect(problem(experiment, 24)).toBeNull()
    expect(problem({ ...experiment, name: ' ' }, 24)).toMatch(/name/)
    expect(problem({ ...experiment, losses: [] }, 24)).toMatch(/loss/)
    expect(problem({ ...experiment, networks: [{ kind: 'linear' }, { kind: 'linear' }] }, 24)).toMatch(/same/)
    expect(problem({ ...experiment, losses: ['ic', 'mse'] }, 1)).toMatch(/At most 1/)
    const attention = { kind: 'attention', width: 10, heads: 4, dropout: 0 } as const
    expect(problem({ ...experiment, networks: [attention] }, 24)).toMatch(/multiple/)
  })
})

describe('helpers', () => {
  it('parses layer sizes', () => {
    expect(parseLayers('32, 16')).toEqual([32, 16])
    expect(parseLayers('32 x')).toBeNull()
    expect(parseLayers('')).toBeNull()
  })

  it('places a value between the worst and the best', () => {
    expect(relative(1, [0, 1, 2, null])).toBe(0.5)
    expect(relative(1, [1, undefined])).toBeNull()
    expect(relative(10, [10, 30], true)).toBe(1)
  })

  it('shows a dash without a value', () => {
    expect(metricText('accuracy', { accuracy: 0.512 })).toBe('51.2%')
    expect(metricText('ic', null)).toBe('–')
  })

  it('averages the networks that are still training', () => {
    const network = { best_epoch: 1, untrained: 1, test: 1 }
    const networks = [
      { ...network, train: [4, 2], valid: [6, 4] },
      { ...network, train: [2], valid: [2] },
    ]
    expect(lossCurve({ networks } as TrainingFold)).toEqual([
      { epoch: 1, train: 3, valid: 4 },
      { epoch: 2, train: 2, valid: 4 },
    ])
  })
})
