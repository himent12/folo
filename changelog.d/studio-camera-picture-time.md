Fixed
- Studio: with Track IDs on, fast people and objects in front of a live camera keep their IDs more often, measured in a
  simulation at 12 and 20 results per second. The tracker now gets the camera's own time of each picture, where the
  browser tells it, and not the moment at which it was copied. Firefox keeps that moment as before, because Firefox 162
  gives only whole seconds.
