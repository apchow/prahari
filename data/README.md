# data

`cache/` is created by `python -m prahari fetch` and holds CelesTrak downloads (OMM JSON).
It is git-ignored; CelesTrak updates element sets about every two hours, so download fresh copies rather than committing them.

The offline demo generates its SYNTHETIC catalogue in memory, so nothing needs to be stored here for it.
