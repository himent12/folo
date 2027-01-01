Fixed
- On the CPU, every picture given to an Omni model and every reset of a world or Omni session kept its memory for
  later use, up to 1 GiB. At 256×256 that is 768 KiB per picture, and a browser tab never gives memory back. These
  pictures now share their memory.
