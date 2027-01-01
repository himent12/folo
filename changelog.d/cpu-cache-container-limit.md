Fixed
- In a container with a small memory limit, the system could stop FOLO, because it keeps up to 1 GiB of freed memory on
  the CPU. With 512 MB and pictures of many sizes at 960, that happened within 15 pictures. It now keeps a quarter
  of the limit, at least 64 MiB and at most 1 GiB. Where one picture needs more than that, such as 960 in a 512 MB
  container, it can take longer ([docs/DOCKER.md](docs/DOCKER.md#memory-limits)).
