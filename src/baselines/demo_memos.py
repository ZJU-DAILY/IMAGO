"""Copy a frozen VisualMem text seed into an isolated MemOS namespace."""
import json
from pathlib import Path
import re
import sys
import uuid


def connect(root):
    import psycopg2
    from .services import ensure_postgres
    ensure_postgres()                       # an import may come before any VisualMem worker started it
    env = {}
    for line in (Path(root) / "runs/console-memories/memos/memos.env").read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip() and not key.startswith("#"):
            env[key.strip()] = value.strip()
    return psycopg2.connect(host=env["POSTGRES_HOST"], port=env["POSTGRES_PORT"], user=env["POSTGRES_USER"],
                            password=env.get("POSTGRES_PASSWORD", ""), dbname=env["POSTGRES_DB"])


def apply(root, operation, snapshot, user_id):
    from psycopg2.extras import Json
    if not re.fullmatch(r"visualmem_[a-f0-9]{32}", user_id):
        raise ValueError("Invalid demo text namespace")
    seed = json.loads(Path(snapshot).read_text())
    if user_id == seed["user_id"]:
        raise ValueError("The original text store cannot be changed")
    with connect(root) as db:
        with db.cursor() as cursor:
            if operation == "discard":
                cursor.execute("DELETE FROM memos.edges WHERE source_id IN (SELECT id FROM memos.memories WHERE user_name=%s) OR target_id IN (SELECT id FROM memos.memories WHERE user_name=%s)", (user_id, user_id))
                cursor.execute("DELETE FROM memos.memories WHERE user_name=%s", (user_id,))
                return
            if operation != "clone":
                raise ValueError("Unknown demo text operation")
            cursor.execute("SELECT 1 FROM memos.memories WHERE user_name=%s LIMIT 1", (user_id,))
            if cursor.fetchone():
                raise ValueError("The new text namespace already exists")
            ids = {row["id"]: str(uuid.uuid4()) for row in seed["memories"]}
            for row in seed["memories"]:
                properties = json.loads(json.dumps(row["properties"]).replace(seed["user_id"], user_id))
                cursor.execute("INSERT INTO memos.memories (id,memory,properties,embedding,user_name,created_at,updated_at) VALUES (%s,%s,%s,%s::vector,%s,%s,%s)",
                               (ids[row["id"]], row["memory"], Json(properties), row["embedding"], user_id, row["created_at"], row["updated_at"]))
            for edge in seed.get("edges", []):
                cursor.execute("INSERT INTO memos.edges (source_id,target_id,edge_type,created_at) VALUES (%s,%s,%s,%s)",
                               (ids[edge["source_id"]], ids[edge["target_id"]], edge["edge_type"], edge["created_at"]))


if __name__ == "__main__":
    request = json.load(sys.stdin)
    apply(request["root"], request["op"], request["snapshot"], request["user_id"])
