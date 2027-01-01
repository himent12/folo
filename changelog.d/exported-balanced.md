Changed
- Python: `preset="balanced"` now refines the boxes of exported ONNX, OpenVINO and TensorRT detectors. If you already pass it
  to an exported model, your results change: until now it ran as `fast`. It fuses overlapping boxes, and for models fitted to
  COCO it also scores them again, so choose your `conf` again there. To keep the old results, pass `preset="fast"` or leave
  `preset` out. Export TensorRT engines again, because older ones still run as `fast`
  ([docs/PYTHON.md](docs/PYTHON.md#balanced-for-exported-models)).
- Python: `info` of an exported model says whether it is fitted to COCO (`coco_fit`) and which rules apply to it
  (`checkpoint_profile`). Before, it said `False` and `exported` for all of them.
- Python: for an exported model with an IoU head, `effective.iou_alpha` says 0.5, which its scores always used. Some exports
  showed 0.
