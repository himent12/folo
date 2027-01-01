Fixed
- `folo` commands called a valid depth or semantic segmentation model "not a .folo weights file". They now name the task
  and say what can run the model, also for world and omni models. `folo describe` shows the settings of depth and semantic
  segmentation models ([docs/VISION.md](docs/VISION.md#vision-tasks)). For a model file that does not exist, it ends with
  exit code 3 and `model_not_found`, as the other commands do.
- `folo predict` names a folder without images. `folo val` of a detector names the dataset and the split that has no
  images, and the folder if it does not exist.
