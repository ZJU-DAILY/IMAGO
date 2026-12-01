"""The local MemOS server that VisualMem uses as its text memory: python -m baselines.memos_server --port 8731,
run in .venvs/visualmem with the MemOS environment (runs/console-memories/memos/memos.env).

MemOS's postgres graph backend reads pgvector columns back as text; a psycopg2 typecaster returns them as lists, and
the stock MemOS server app is served on localhost only.
"""
import argparse
import json
import os


def register_vector():
    import psycopg2
    import psycopg2.extensions
    with psycopg2.connect(host=os.environ["POSTGRES_HOST"], port=int(os.environ["POSTGRES_PORT"]), user=os.environ["POSTGRES_USER"],
                          password=os.environ.get("POSTGRES_PASSWORD", ""), dbname=os.environ["POSTGRES_DB"]) as connection:
        with connection.cursor() as cursor:
            cursor.execute("SELECT oid FROM pg_type WHERE typname = 'vector'")
            oid = cursor.fetchone()[0]
    vector = psycopg2.extensions.new_type((oid,), "VECTOR", lambda value, cursor: None if value is None else json.loads(value))
    psycopg2.extensions.register_type(vector)


def main():
    parser = argparse.ArgumentParser(prog="python -m baselines.memos_server")
    parser.add_argument("--port", type=int, default=8731)
    args = parser.parse_args()
    register_vector()
    import uvicorn
    from memos.api.server_api import app
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
