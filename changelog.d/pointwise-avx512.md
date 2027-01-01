Changed
- Detection on the CPU takes less time on processors with AVX-512. Their 1x1 layers now use the faster path that
  processors with AVX2 already had. On an AMD EPYC (Zen 5), the network of folo-n took 5% less time at 640x640 with 8
  threads and 2% less with one. The results are the same, bit for bit.
