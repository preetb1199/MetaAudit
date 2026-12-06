"""SQLite evidence store: every judgment, label and result table lands in one queryable database
(see sql/queries.sql for root-cause queries)."""
from __future__ import annotations

import sqlite3

import pandas as pd


def write_tables(path: str, tables: dict[str, pd.DataFrame]) -> None:
    con = sqlite3.connect(path)
    try:
        for name, df in tables.items():
            if df is None or len(df) == 0:
                safe = str(name).replace('"', '""')
                con.execute(f'DROP TABLE IF EXISTS "{safe}"')
                continue
            d = df.copy()
            seen, cols = set(), []
            for c in d.columns:  # SQLite column names are case-insensitive
                k = str(c)
                while k.lower() in seen:
                    k += "_"
                seen.add(k.lower())
                cols.append(k)
            d.columns = cols
            for c in d.columns:
                if d[c].map(lambda v: isinstance(v, (list, dict))).any():
                    d[c] = d[c].astype(str)
            d.to_sql(name, con, if_exists="replace", index=False)
        con.commit()
    finally:
        con.close()
