import sqlite3

conn = sqlite3.connect("storage/trading_agent.db")
cur = conn.cursor()

# List of 15 queries
queries = [
    """PRAGMA table_info(no_trade_log)"""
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

