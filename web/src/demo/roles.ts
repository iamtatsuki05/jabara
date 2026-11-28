import { OPTIMIZER_ROLES } from './registry.generated'

/**
 * The role of a tensor of a dropped file, from its name. Names are split at `/` and `.`, and the last part is looked
 * up in the table of the library's `OptimizerSchema` (`exp_avg` is `adam_m`, `exp_avg_sq` is `adam_v`, `step` is
 * `step`, and so on). A name whose last part is not in the table is a `weight`.
 */
export function roleFor(name: string): string {
  const last = name.split(/[/.]/).at(-1) ?? ''
  return Object.hasOwn(OPTIMIZER_ROLES, last) ? OPTIMIZER_ROLES[last] : 'weight'
}

export function rolesFor(names: readonly string[]): Record<string, string> {
  return Object.fromEntries(names.map((n) => [n, roleFor(n)]))
}
