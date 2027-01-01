Changed
- On 64-bit ARM (the Linux wheel and the macOS program), matrix products on the CPU now use the processor's fused
  multiply-add. That includes the convolutions and attention layers computed with them, but not depthwise convolutions.
  Each multiply-add rounds once instead of twice, so results there can differ from earlier versions in the last digits.
  Nothing changes on x86-64 and in the browser.
