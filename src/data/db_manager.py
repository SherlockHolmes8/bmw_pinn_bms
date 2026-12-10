import sqlite3
import pandas as pd
import os

# Proje ana dizinindeki data klasörünün yolu
DB_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../data/battery_telemetry.db'))

def init_db() -> sqlite3.Connection:
    """Telemetri veritabanını başlatır ve otomotiv hız standartları için WAL modunu açar."""
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS telemetry (
            cycle_id INTEGER,
            initial_soc REAL,
            timestamp REAL,
            dt REAL,
            current_a REAL,
            voltage_v REAL,
            heat_gen_w_m3 REAL,
            temp_surface_k REAL,
            temp_core_k REAL,
            PRIMARY KEY (cycle_id, timestamp)
        )
    ''')

    cursor.execute('PRAGMA journal_mode=WAL;')
    conn.commit()
    return conn

def save_to_db(df: pd.DataFrame, table_name: str = 'telemetry'):
    """Pandas DataFrame'ini güvenli ve hızlı bir şekilde SQLite'a yazar."""
    conn = init_db()
    df.to_sql(table_name, conn, if_exists='replace', index=False)
    conn.close()
    cycles = df['cycle_id'].nunique() if 'cycle_id' in df.columns else 1
    print(f"[{len(df)} Satır | {cycles} Döngü] Veri SQLite veritabanına kaydedildi: {DB_PATH}")