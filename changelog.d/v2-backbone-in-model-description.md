Fixed
- The API (`GET /api/models`, `GET /api/models/{id}`) and the MCP tool `list_models` described a FOLO v2 model with a
  DINOv2 or ConvNeXt backbone exactly like one with the standard backbone. Its `v2` now names the backbone in
  `vit_backbone` or `convnext_backbone`, and has `sta_rich` when that is on. Answers for all other models stay the same
  ([docs/API.md](docs/API.md#models)).
