#   Copyright 2026 Seweryn Dynerowicz
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#          http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.

from pathlib import Path

import pandas


def load_dataframe(
    results: pandas.DataFrame,
    *filenames: Path,
):
    index = results.index.name
    columns = list(results.columns) if index is None else [index, *results.columns]
    datatypes = results.dtypes.to_dict()
    if index is not None:
        datatypes[index] = results.index.dtype

    for file in filenames:
        header = list(pandas.read_csv(file, nrows=0).columns)
        if not set(columns) <= set(header):
            raise ValueError(f"{file}: expected {columns}, got {header}")
        df = pandas.read_csv(file, dtype=datatypes, usecols=columns, index_col=index)
        results = pandas.concat([results, df], ignore_index=index is None)

    return results
