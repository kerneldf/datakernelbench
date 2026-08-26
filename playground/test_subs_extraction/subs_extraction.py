# Use it with DuckDB 1.2.0; newer versions may not work.
import duckdb
import json

con = duckdb.connect()

# 1. Setup
con.execute("INSTALL substrait FROM community; LOAD substrait;")
con.execute("LOAD substrait; INSTALL tpch; LOAD tpch; CALL dbgen(sf=0.01);")

query = "SELECT * FROM nation WHERE n_nationkey = 1"

# 2. Get DuckDB's Internal JSON Plan
# DuckDB returns this as a list of rows; the plan is in the second column
duck_json = con.execute(f"EXPLAIN (FORMAT JSON) {query}").fetchone()[1]
print("--- DUCKDB JSON PLAN ---")
print(json.dumps(json.loads(duck_json), indent=2))

# 3. Get Substrait JSON Plan
subs_json = con.execute("SELECT * FROM get_substrait_json(?)", [query]).fetchone()[0]
print("\n--- SUBSTRAIT PLAN ---")
print(json.dumps(json.loads(subs_json), indent=2))