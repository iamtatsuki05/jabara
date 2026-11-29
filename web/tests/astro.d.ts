// tsc has no Astro language plugin: a test sees an .astro page only as a component that the container renders.
declare module '*.astro' {
  import type { experimental_AstroContainer } from 'astro/container'
  const component: Parameters<experimental_AstroContainer['renderToString']>[0]
  export default component
}
