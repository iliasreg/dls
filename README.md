# dls

Data list: a small terminal UI to read and inspect scientific data files.

Supported: NetCDF, HDF5, Parquet.

    pip install -e .
    dls file.nc

Keys: arrows/enter to browse the tree, `t` for a stats table of the selected variable (min, max, mean, std, percentiles), `q` to quit.

Shows groups, variables, dimensions, dtypes, attributes and a small data preview. Read-only.

Large files: the tree loads group by group as you expand it, and stats stream through the data in chunks. Percentiles are exact up to 1M values, approximate from an even subsample beyond that (the table says so).
