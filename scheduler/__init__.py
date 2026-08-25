"""scheduler package — APScheduler job definitions."""
import sqlite3
conn = sqlite3.connect('storage/trading_agent.db')
tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
print([t[0] for t in tables])
cols = conn.execute('PRAGMA table_info(no_trade_log)').fetchall()
print([c[1] for c in cols])
conn.close()
