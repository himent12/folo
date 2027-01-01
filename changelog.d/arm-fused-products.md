Changed
- On 64-bit ARM (the Linux wheel and the macOS program), matrix products and convolutions on the CPU now use the
  processor's fused multiply-add, which every such processor has, and no longer write their running sums to memory at
  each step. A product is rounded once instead of twice, so results there can differ from earlier versions in the last
  digits. Nothing changes on x86-64 and in the browser.
