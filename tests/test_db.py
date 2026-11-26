from selfietl.config import load_config
from selfietl.db import Database


def test_database_migration_creates_catalog_tables(tmp_path):
    config = load_config(tmp_path / "home")
    db = Database(config.db_path)

    tables = {
        row["name"]
        for row in db.fetchall("SELECT name FROM sqlite_master WHERE type = 'table'")
    }

    assert {"photos", "projects", "renders", "project_photos"}.issubset(tables)


def test_upgrade_restores_only_automatic_landmark_exclusions(tmp_path):
    db = Database(load_config(tmp_path / "home").db_path)
    with db.connect() as conn:
        conn.execute("PRAGMA user_version=0")
        for reason, override in [("landmark_outlier", 0), ("landmark_outlier", 1), ("user_skipped", 0),
                                 ("low_quality", 0), ("replaced_by_newer_capture", 0), ("no_face", 0)]:
            key = f"{reason}-{override}"
            conn.execute("INSERT INTO photos (hash,path,captured_at,skipped,skip_reason,user_override) VALUES (?,?,'2026-11-26',1,?,?)",
                         (key, key, reason, override))
    db.migrate()
    db.migrate()
    restored = db.fetchall("SELECT hash,skip_reason,user_override FROM photos WHERE skipped=0")
    assert [tuple(row) for row in restored] == [("landmark_outlier-0", None, 0)]
