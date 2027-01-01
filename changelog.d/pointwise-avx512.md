Changed
- Detection on the CPU: 1x1 layers now use their faster path on processors with AVX-512 too. On an AMD EPYC (Zen 5), the
  network of folo-n took 5% less time at 640x640 with 8 threads and 2% less with one. Other processors with AVX-512 were
  not measured. The results are the same, bit for bit.
