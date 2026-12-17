# dls

Data list: a small terminal UI to read and inspect scientific data files.

Supported: NetCDF, HDF5, Parquet.

    pip install datals          # the command it installs is still `dls`
    pip install git+https://github.com/iliasreg/dls
    dls file.nc

Keys: arrows/enter to browse the tree, `s` stats of the selected variable, `v` table view of it, or of the whole table when you press it on a Parquet file name (arrows, page keys and nano keys scroll; `[` `]` step the leading dimension of N-D data, `d` switches which one; esc closes), `f` jump to a variable by name (enter: next match, esc: close), `ctrl+s` list the data files in the same folder (enter opens one, `ctrl+s` or esc closes), `m` file metadata on its own screen (arrows, page up/down to scroll, `ctrl+f` to search the text, `m` or esc to close), `q` quit. Also in the command palette (`ctrl+p`).

Shows groups, variables, dimensions, dtypes, attributes and a small data preview. Read-only.

Large files: the tree loads group by group as you expand it, and stats stream through the data in chunks. Percentiles are exact up to 1M values, approximate from an even subsample beyond that (the table says so).

The metadata screen shows keys in cyan. `enter` on a variable focuses the detail pane, where the arrow keys scroll; esc goes back to the tree.

Fast navigation, nano style, on whichever pane has focus (tree, detail, metadata screen, folder list): `ctrl+y` / `ctrl+up` page up, `ctrl+v` / `ctrl+down` page down, `ctrl+home` / `alt+\` top, `ctrl+end` / `alt+/` bottom. Some terminals (Windows Terminal) take `ctrl+v` for paste, so `ctrl+down` is the fallback.
