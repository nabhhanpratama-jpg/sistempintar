import sqlite3
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

DB = Path(__file__).resolve().parent.parent / "database" / "history.db"
WIB = timezone(timedelta(hours=7))


def connect():
    DB.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(DB)
    con.execute("CREATE TABLE IF NOT EXISTS riwayat (sesi TEXT, waktu TEXT, ear REAL,"
                " mar REAL, durasi_tertutup REAL, kedipan_per_menit REAL, hasil TEXT)")
    return con


def save(v, label, session):
    with closing(connect()) as con, con:
        con.execute("INSERT INTO riwayat VALUES (?,?,?,?,?,?,?)", (
            session, datetime.now(WIB).strftime("%Y-%m-%d %H:%M:%S"), v["EAR_mean"],
            v["MAR_mean"], v["eye_closed_duration_sec"], v["blink_rate_per_min"], label))


def load(session):
    """Setiap pengunjung hanya melihat riwayatnya sendiri."""
    with closing(connect()) as con:
        return pd.read_sql("SELECT waktu, ear, mar, durasi_tertutup, kedipan_per_menit, hasil"
                           " FROM riwayat WHERE sesi = ? ORDER BY waktu DESC",
                           con, params=(session,))


def clear(session):
    with closing(connect()) as con, con:
        con.execute("DELETE FROM riwayat WHERE sesi = ?", (session,))
