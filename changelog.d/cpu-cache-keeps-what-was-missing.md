Fixed
- A program that loads task models again and again, or that makes an input tensor from its own memory for each picture,
  held more and more memory on the CPU, up to 1 GiB. With a limit of 512 MB, a service that loads a pose model for each
  request was stopped after 45 requests. The CPU buffer cache now keeps no more free buffers of a length than were once
  asked for and missing ([docs/CORE.md](docs/CORE.md#the-buffer-cache)).
