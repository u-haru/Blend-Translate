// WGSL sources are imported as text: `import src from '../wgsl/x.wgsl' with { type: 'text' };`
declare module '*.wgsl' {
  const src: string;
  export default src;
}
