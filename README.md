# dls

Data list: a small terminal UI to read and inspect scientific data files.

Supported: NetCDF, HDF5, Parquet.

    pip install -e .
    dls file.nc

Keys: arrows/enter to browse the tree, `t` stats table of the selected variable, `f` jump to a variable by name (enter: next match, esc: close), `ctrl+s` list the data files in the same folder (enter opens one, `ctrl+s` or esc closes), `q` quit. Also in the command palette (`ctrl+p`).

Shows groups, variables, dimensions, dtypes, attributes and a small data preview. Read-only.

Large files: the tree loads group by group as you expand it, and stats stream through the data in chunks. Percentiles are exact up to 1M values, approximate from an even subsample beyond that (the table says so).
