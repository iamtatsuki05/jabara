import type { Group } from './config'

/** What the page calls a codec, and one sentence on what it does. The id stays the name the library uses. */
export interface CodecInfo {
  label: string
  blurb: string
}

/** Every built-in codec, in the order the page lists them within a group. A test checks it covers the registry. */
export const CODEC_INFO: Readonly<Record<string, CodecInfo>> = {
  'raw/1': { label: 'Stored as is', blurb: 'Copies the bytes unchanged. The baseline.' },
  'zstd/1': { label: 'Zstandard', blurb: 'Compresses the bytes with Zstandard.' },
  'bytegroup-zstd/1': {
    label: 'Byte planes + Zstandard',
    blurb: 'Puts the first byte of every value together, then the second, and so on, and compresses each group with Zstandard.',
  },
  'sub-delta/1': {
    label: 'Subtract the earlier step',
    blurb: 'Subtracts the same tensor of the earlier checkpoint, then compresses the difference by byte planes.',
  },
  'xor-delta/1': {
    label: 'XOR with the earlier step',
    blurb: 'XORs the bytes with the same tensor of the earlier checkpoint, then compresses the result by byte planes.',
  },
  'quant8-linear/1': {
    label: '8-bit, even steps',
    blurb: 'Rounds each value to one of at most 256 evenly spaced levels per chunk, then compresses. The values change.',
  },
  'quant8-log/1': {
    label: '8-bit, log steps',
    blurb: 'Keeps the sign and rounds each magnitude to one of 255 levels spaced evenly on a log scale, then compresses. The values change.',
  },
  'zipnn/1': { label: 'ZipNN', blurb: 'Compresses floats with the zipnn package.' },
}

/** A codec id the page has no entry for, as a newer library would report it: shown by its id. */
export const codecInfo = (id: string): CodecInfo => CODEC_INFO[id] ?? { label: id, blurb: '' }

export const codecOrder = (id: string): number => {
  const i = Object.keys(CODEC_INFO).indexOf(id)
  return i < 0 ? Number.MAX_SAFE_INTEGER : i
}

/** The heading of each group of codecs in the chart and the picker. `base` is the step the delta codecs read. */
export function groupTitle(group: Group, base: number | null): { title: string; note: string } {
  switch (group) {
    case 'lossless':
      return { title: 'Lossless', note: 'decodes to the same bytes' }
    case 'delta':
      return {
        title: base === null ? 'Lossless, as a difference from an earlier checkpoint' : `Lossless, as a difference from step ${base}`,
        note: 'restoring needs that checkpoint too',
      }
    case 'lossy':
      return { title: 'Lossy', note: 'the decoded values differ from the original' }
    case 'unavailable':
      return { title: 'Not available in the browser', note: 'the library skips it here' }
  }
}

/** A part of a checkpoint: what the page calls a tensor role, and a sentence on what it holds. */
export interface RoleInfo {
  label: string
  blurb: string
  /** The categorical color slot, 1 to 6, fixed per role so that a role keeps its color in every view. */
  slot: number
}

/** Every role a tensor can take in the demo: `weight`, and each role of the library's OptimizerSchema. */
export const ROLE_INFO: Readonly<Record<string, RoleInfo>> = {
  weight: { label: 'Weights', blurb: "The model's parameters: what you need to run the model.", slot: 1 },
  adam_m: { label: 'First moment', blurb: "Adam's running average of each weight's gradient. One value per weight.", slot: 2 },
  adam_v: {
    label: 'Second moment',
    blurb: "Adam's running average of each weight's squared gradient. One value per weight, never negative.",
    slot: 3,
  },
  step: { label: 'Step counter', blurb: 'How many updates the optimizer has made. A few bytes: the thin bar is wider than its true share.', slot: 4 },
  momentum: { label: 'Momentum', blurb: "SGD's momentum buffer, a running sum of past gradients. One value per weight.", slot: 5 },
  adam_vmax: { label: 'Largest second moment', blurb: 'The largest second moment so far, kept by AMSGrad. One value per weight.', slot: 6 },
}

export const roleInfo = (role: string): RoleInfo => ROLE_INFO[role] ?? { label: role, blurb: '', slot: 6 }

export const roleOrder = (role: string): number => {
  const i = Object.keys(ROLE_INFO).indexOf(role)
  return i < 0 ? Number.MAX_SAFE_INTEGER : i
}
