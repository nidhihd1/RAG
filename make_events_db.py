"""Create events.db: a small SQLite database of SYNTHETIC security events.

Run once (re-running rebuilds it from scratch):
    python make_events_db.py

Three hosts, each a different scenario, so the agent has to tell them apart:
    web-01         - compromised: brute force -> login -> new admin account ->
                     scheduled task -> large outbound transfer
    db-01          - benign: ordinary logins and a backup job (a "not compromised" control)
    hr-laptop-07   - phishing: attachment opened -> PowerShell -> connection to a bad server

All IPs come from reserved documentation ranges (203.0.113.0/24, 198.51.100.0/24)
and private ranges, so none of them are real machines.
"""

import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "events.db"

BAD_IP = "203.0.113.45"      # brute-force source
C2_IP = "198.51.100.23"      # command-and-control / data drop

EVENTS = []  # (timestamp, host, event_type, username, source_ip, detail)


def add(ts, host, etype, user, ip, detail):
    EVENTS.append((ts, host, etype, user, ip, detail))


# ---- web-01: compromised -------------------------------------------------
add("2026-11-27 17:05:12", "web-01", "successful_login", "jsmith", "10.0.0.15",
    "SSH login, normal working hours")
for i in range(15):
    add(f"2026-11-28 03:{10 + i // 4:02d}:{(i * 13) % 60:02d}", "web-01", "failed_login",
        "admin", BAD_IP, "SSH failed password for admin")
add("2026-11-28 03:14:41", "web-01", "successful_login", "admin", BAD_IP,
    "SSH login succeeded after repeated failures")
add("2026-11-28 03:20:05", "web-01", "account_created", "admin", BAD_IP,
    "New local administrator account 'svc_backup2' created")
add("2026-11-28 03:22:30", "web-01", "scheduled_task_created", "svc_backup2", BAD_IP,
    "Cron job added: runs /tmp/.sysd every reboot")
add("2026-11-28 03:40:18", "web-01", "outbound_transfer", "svc_backup2", C2_IP,
    "2.3 GB sent to external host over HTTPS (normal daily volume: ~50 MB)")

# ---- db-01: benign -------------------------------------------------------
add("2026-11-28 01:00:00", "db-01", "backup_job", "backup", "10.0.0.22",
    "Nightly backup completed successfully")
add("2026-11-28 08:55:10", "db-01", "successful_login", "dba_priya", "10.0.0.15",
    "SSH login, normal working hours")
add("2026-11-28 09:02:44", "db-01", "failed_login", "dba_priya", "10.0.0.15",
    "Single failed password, succeeded on retry")
add("2026-11-28 09:03:01", "db-01", "successful_login", "dba_priya", "10.0.0.15",
    "SSH login, normal working hours")
add("2026-11-28 13:30:20", "db-01", "successful_login", "dba_ravi", "10.0.0.22",
    "SSH login, normal working hours")

# ---- hr-laptop-07: phishing ---------------------------------------------
add("2026-11-28 10:12:03", "hr-laptop-07", "attachment_opened", "nidhi", None,
    "Opened invoice_Nov.docm from external email, macros enabled")
add("2026-11-28 10:12:09", "hr-laptop-07", "process_start", "nidhi", None,
    "WINWORD.EXE spawned powershell.exe -EncodedCommand (obfuscated)")
add("2026-11-28 10:12:15", "hr-laptop-07", "outbound_connection", "nidhi", C2_IP,
    "powershell.exe connected to external host on port 443")


def main():
    if DB_PATH.exists():
        DB_PATH.unlink()
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE events (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            host TEXT NOT NULL,
            event_type TEXT NOT NULL,
            username TEXT,
            source_ip TEXT,
            detail TEXT
        )""")
    con.execute("CREATE INDEX idx_events_host_time ON events(host, timestamp)")
    con.executemany(
        "INSERT INTO events (timestamp, host, event_type, username, source_ip, detail) "
        "VALUES (?, ?, ?, ?, ?, ?)", EVENTS)
    con.commit()
    for host, n in con.execute("SELECT host, COUNT(*) FROM events GROUP BY host"):
        print(f"{host}: {n} events")
    con.close()
    print(f"Created {DB_PATH.name}")


if __name__ == "__main__":
    main()
