import type { BenchReport } from '../src/bench'

export const environment: BenchReport['environment'] = {
  jabara: '0.0.1',
  python: '3.13',
  platform: 'test',
  machine: 'arm64',
  cpu_model: null,
  cpu_count: 10,
  load_average_1m: 1,
  threads: 1,
  repeats: 5,
  warmup_passes: 1,
  spin_seconds: 0.1,
  chunk_size: 2 ** 24,
  numpy: '2',
  zstandard: '0.25',
  optional_packages: {},
}
