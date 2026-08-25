import sqlite3

conn = sqlite3.connect("storage/trading_agent.db")
cur = conn.cursor()

# List of 15 queries
queries = [
    """SELECT * FROM paper_positions ;""",
    """SELECT * FROM paper_orders WHERE DATE(placed_at) = '2026-08-24';""",
    """SELECT * FROM trade_theses WHERE DATE(created_at) = '2026-08-24';""",
    """SELECT * FROM signals WHERE DATE(generated_at) = '2026-08-24';""",
    """SELECT * FROM watchlist ;""",
    """SELECT * FROM quota_usage WHERE DATE(last_updated) = '2026-08-24';""",
    """SELECT * FROM trades WHERE DATE(closed_at) = '2026-08-24';""",
    """SELECT * FROM no_trade_log WHERE DATE(created_at) = '2026-08-24';""",
    """SELECT * FROM cycle_summaries WHERE DATE(started_at) = '2026-08-24';""",
    """SELECT * FROM execution_logs WHERE DATE(logged_at) = '2026-08-24';"""
]



# Write results to a text file
with open("query_results.txt", "w", encoding="utf-8") as f:
    for i, query in enumerate(queries, start=1):
        f.write(f"\nQuery {i}: {query}\n")
        try:
            cur.execute(query)
            rows = cur.fetchall()
            if rows:
                for row in rows:
                    f.write(f"   {row}\n")
            else:
                f.write("   (No results)\n")
        except Exception as e:
            f.write(f"   Error: {e}\n")
conn.commit()

cur.close()
conn.close()

