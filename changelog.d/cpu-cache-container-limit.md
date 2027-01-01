Fixed
- In a container with a small memory limit, the system could stop FOLO, because it keeps up to 1 GiB of freed memory on
  the CPU. With 512 MB and pictures of many sizes at 960, that happened within 15 pictures. It now keeps at most a
  quarter of the limit. Where one picture needs more than that, such as 960 in a 512 MB container, it can take longer
  ([docs/DOCKER.md](docs/DOCKER.md#memory-limits)).
