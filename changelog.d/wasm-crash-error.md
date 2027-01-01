Fixed
- Browser: when FOLO ran out of memory in a call, its promise never ended, and other open calls could hang too. The call
  now fails with an error that says what to do, and the others end as usual
  ([docs/WASM.md](docs/WASM.md#when-a-call-crashes)).
