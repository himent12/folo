Fixed
- Studio, the desktop app and the API took a model's GFLOPs from a table by size, so optional parts were missing. They
  are now counted from the model's own settings. A v2 Nano with a DINOv2-S backbone shows 93 GFLOPs at 640 px instead of
  5.4, and the Small download shows 20.56 instead of 20.46. Plain models with 80 classes keep their numbers at 640 px.
  Models with fewer classes, and v1 models at other image sizes, change by a few percent
  ([docs/API.md](docs/API.md)).
