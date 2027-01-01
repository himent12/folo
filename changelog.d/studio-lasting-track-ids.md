Changed
- Studio: with Track IDs, the live view counts an ID as unique once it was seen for at least one second. Before, each
  short ID counted, so a street with about 24 people and cars came to 275. Now it is 107, still too many, because one
  object can get several IDs. In the JSON export `unique_tracks` still counts all of them, and the new `lasting_tracks`
  is the number in the live view.
