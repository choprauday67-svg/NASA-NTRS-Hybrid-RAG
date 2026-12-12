"""Apply db/schema.sql to DATABASE_URL (no psql needed).

    python -m scripts.init_db
"""
import psycopg

from config import ROOT, settings


def main() -> None:
    sql = (ROOT / "db" / "schema.sql").read_text(encoding="utf-8")
    with psycopg.connect(settings.database_url, autocommit=True) as conn:
        conn.execute(sql)
        ver = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
        tables = conn.execute(
            "SELECT table_name FROM information_schema.tables WHERE table_schema='public' ORDER BY 1"
        ).fetchall()
    print(f"pgvector {ver[0] if ver else 'MISSING'}; tables: {[t[0] for t in tables]}")


if __name__ == "__main__":
    main()
