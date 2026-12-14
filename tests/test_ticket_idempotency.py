"""真实 PostgreSQL 集成测试：只在自动创建的独立 schema 中写入测试数据。

运行：python tests/test_ticket_idempotency.py
测试结束后删除该 schema；不修改 public 中的业务记录。
"""

import contextlib
import io
import os
from pathlib import Path
from secrets import token_urlsafe
import sys
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg2
from psycopg2 import sql
from psycopg2.extensions import make_dsn
from dotenv import dotenv_values
from fastapi.testclient import TestClient

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from service_desk import api
from service_desk.auth import password_hasher
from service_desk.paths import ENV_FILE, PROJECT_ROOT
from service_desk.repairs import create_ticket as service
from service_desk.repairs.append_fault import append_ticket_fault, get_ticket_faults
from service_desk.repairs.ticket_operations import TicketClosedError, TicketNotFoundError, TicketOwnershipError


class ProbeConnection:
    """强制两个请求同时查到“没有旧提交”，稳定重现并发竞争。"""

    def __init__(self, connection, barrier, fail_recheck):
        self.connection = connection
        self.barrier = barrier
        self.fail_recheck = fail_recheck
        self.checked_request = False

    def __getattr__(self, name):
        return getattr(self.connection, name)

    def cursor(self, *args, **kwargs):
        return ProbeCursor(self, self.connection.cursor(*args, **kwargs))


class ProbeCursor:
    def __init__(self, connection, cursor):
        self.connection = connection
        self.cursor = cursor
        self.wait_after_fetch = False

    def __getattr__(self, name):
        return getattr(self.cursor, name)

    def execute(self, query, params=None):
        query_text = " ".join(query.split()).lower()
        if query_text.startswith("select") and "from repair_requests" in query_text:
            if not self.connection.checked_request:
                self.connection.checked_request = True
                self.wait_after_fetch = True
            elif self.connection.fail_recheck:
                raise psycopg2.OperationalError("injected recovery query failure")
        return self.cursor.execute(query, params)

    def fetchone(self):
        result = self.cursor.fetchone()
        if self.wait_after_fetch:
            self.wait_after_fetch = False
            self.connection.barrier.wait(timeout=8)
        return result


class TicketIdempotencyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_url = os.getenv("TEST_DATABASE_URL") or dotenv_values(ENV_FILE).get("DATABASE_URL", "")
        target = urlsplit(cls.base_url)
        if target.hostname not in ("localhost", "127.0.0.1", "::1") or target.path != "/repair_system":
            raise RuntimeError("Tests require the local repair_system database")
        cls.real_connect = staticmethod(psycopg2.connect)
        cls.schema = "test_idempotency_" + uuid4().hex
        cls.original_url = os.environ.get("DATABASE_URL")
        with cls.real_connect(cls.base_url) as conn:
            with conn.cursor() as cur:
                cls.public_before = cls.public_counts(cur)
                cur.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(cls.schema)))
        cls.addClassCleanup(cls.cleanup_schema)
        cls.test_url = make_dsn(cls.base_url, options="-c search_path=" + cls.schema)
        with cls.real_connect(cls.test_url) as conn:
            with conn.cursor() as cur:
                # 测试真正的初始化顺序，避免测试表与项目 SQL 文件不一致。
                for migration in sorted((PROJECT_ROOT / "sql").glob("*.sql")):
                    cur.execute(migration.read_text(encoding="utf-8-sig"))
                password = token_urlsafe(24)
                password_hash = password_hasher.hash(password)
                cur.execute(
                    "INSERT INTO users (user_id, username, password_hash) VALUES ('U001', 'U001', %s), ('U002', 'U002', %s)",
                    (password_hash, password_hash),
                )
                cur.execute("ALTER TABLE repair_ticket_faults ADD CHECK "
                            "(fault_description <> 'fault-write-probe')")
                cur.execute("ALTER TABLE repair_requests ADD CHECK (request_id <> 'rollback-probe')")
                cur.executemany("INSERT INTO devices(device_id, device_name, user_id) VALUES (%s,%s,%s)",
                                [(f"D-{i}", "test-device", "U001" if i < 20 else "U002")
                                 for i in range(1, 25)])
                cur.executemany("INSERT INTO devices(device_id, device_name, user_id) VALUES (%s,%s,%s)",
                                [(f"D-{i}", "test-device", "U001") for i in range(25, 40)])
        os.environ["DATABASE_URL"] = cls.test_url
        cls.tokens = {}
        with TestClient(api.app) as client:
            for user_id in ("U001", "U002"):
                response = client.post("/auth/login", json={"username": user_id, "password": password})
                if response.status_code != 200:
                    raise RuntimeError(f"Test employee login failed (HTTP {response.status_code})")
                cls.tokens[user_id] = response.json()["token"]

    def auth_headers(self, user_id="U001"):
        return {"Authorization": f"Bearer {self.tokens[user_id]}"}

    @classmethod
    def public_counts(cls, cur):
        counts = {}
        for table in ("devices", "repair_tickets", "repair_ticket_faults", "repair_requests"):
            cur.execute(sql.SQL("SELECT count(*) FROM public.{}").format(sql.Identifier(table)))
            counts[table] = cur.fetchone()[0]
        return counts

    @classmethod
    def cleanup_schema(cls):
        if cls.original_url is None:
            os.environ.pop("DATABASE_URL", None)
        else:
            os.environ["DATABASE_URL"] = cls.original_url
        if not cls.schema.startswith("test_idempotency_") or len(cls.schema) != 49:
            raise RuntimeError("Unexpected test schema name")
        with cls.real_connect(cls.base_url) as conn:
            with conn.cursor() as cur:
                cur.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(cls.schema)))
                after = cls.public_counts(cur)
        if after != cls.public_before:
            raise AssertionError("public table counts changed during tests")
        print("Cleanup: test schema removed; public row counts unchanged", flush=True)

    def query(self, statement, params=()):
        with self.real_connect(self.test_url) as conn:
            with conn.cursor() as cur:
                cur.execute(statement, params)
                return cur.fetchall() if cur.description else None

    def count(self, table, column, value):
        self.assertIn(table, ("repair_tickets", "repair_ticket_faults", "repair_requests"))
        self.assertIn(column, ("device_id", "request_id", "ticket_id", "fault_description"))
        return self.query(f"SELECT count(*) FROM {table} WHERE {column} = %s", (value,))[0][0]

    def race(self, requests, fail_recheck=False, operation=None):
        barrier = threading.Barrier(2)

        def connect(*args, **kwargs):
            return ProbeConnection(self.real_connect(*args, **kwargs), barrier, fail_recheck)

        def invoke(arguments):
            try:
                return (operation or service.create_repair_ticket)(*arguments)
            except Exception as exc:
                return exc

        with patch.object(service.psycopg2, "connect", side_effect=connect):
            with ThreadPoolExecutor(max_workers=2) as pool:
                return list(pool.map(invoke, requests))

    def test_01_retry_returns_same_ticket_and_closed_ticket(self):
        args = ("D-1", "  screen problem  ", "U001", "R-basic")
        first = service.create_repair_ticket(*args)
        retry = service.create_repair_ticket(*args)
        self.assertEqual(first["ticket_id"], retry["ticket_id"])
        self.assertEqual(first["fault_description"], "screen problem")
        self.query("UPDATE repair_tickets SET status='closed' WHERE ticket_id=%s", (first["ticket_id"],))
        late_retry = service.create_repair_ticket(*args)
        self.assertEqual(late_retry["ticket_id"], first["ticket_id"])
        self.assertEqual(late_retry["status"], "closed")
        self.assertEqual(self.count("repair_tickets", "device_id", "D-1"), 1)
        self.assertEqual(self.count("repair_requests", "request_id", "R-basic"), 1)
        self.assertEqual(self.query(
            "SELECT reporter_id, fault_description, created_at FROM repair_ticket_faults WHERE ticket_id=%s",
            (first["ticket_id"],)), [("U001", "screen problem", first["created_at"])])

    def test_02_changed_payload_conflicts_and_new_operation_is_blocked(self):
        service.create_repair_ticket("D-2", "fault", "U001", "R-conflict")
        for device, description in [("D-2", "different fault"), ("D-3", "fault")]:
            with self.assertRaises(service.RequestConflictError):
                service.create_repair_ticket(device, description, "U001", "R-conflict")
        with self.assertRaises(service.PendingTicketExistsError):
            service.create_repair_ticket("D-2", "fault", "U001", "R-new-operation")
        self.assertEqual(self.count("repair_requests", "request_id", "R-new-operation"), 0)

    def test_03_same_key_is_independent_for_two_employees(self):
        a = service.create_repair_ticket("D-4", "fault", "U001", "R-shared")
        b = service.create_repair_ticket("D-20", "fault", "U002", "R-shared")
        self.assertNotEqual(a["ticket_id"], b["ticket_id"])
        self.assertEqual(self.count("repair_requests", "request_id", "R-shared"), 2)

    def test_04_request_write_failure_rolls_back_ticket_and_propagates(self):
        faults_before = self.query("SELECT count(*) FROM repair_ticket_faults")[0][0]
        with self.assertRaises(psycopg2.errors.CheckViolation):
            service.create_repair_ticket("D-5", "fault", "U001", "rollback-probe")
        self.assertEqual(self.count("repair_tickets", "device_id", "D-5"), 0)
        self.assertEqual(self.count("repair_requests", "request_id", "rollback-probe"), 0)
        self.assertEqual(self.query("SELECT count(*) FROM repair_ticket_faults")[0][0], faults_before)

    def test_05_invalid_request_keys(self):
        for key in (None, "", "   ", "x" * 101):
            with self.subTest(key_length=len(key) if key is not None else None):
                with self.assertRaises(ValueError):
                    service.create_repair_ticket("D-6", "fault", "U001", key)
        self.assertEqual(self.count("repair_tickets", "device_id", "D-6"), 0)

    def test_06_concurrent_identical_requests_create_once(self):
        args = ("D-7", "fault", "U001", "R-race-same")
        results = self.race([args, args])
        self.assertTrue(all(isinstance(r, dict) for r in results), [type(r).__name__ for r in results])
        self.assertEqual(results[0]["ticket_id"], results[1]["ticket_id"])
        self.assertEqual(self.count("repair_tickets", "device_id", "D-7"), 1)
        self.assertEqual(self.count("repair_requests", "request_id", "R-race-same"), 1)
        self.assertEqual(self.count("repair_ticket_faults", "ticket_id", results[0]["ticket_id"]), 1)

    def test_07_concurrent_same_key_different_devices_rolls_back_loser(self):
        results = self.race([("D-8", "fault", "U001", "R-race-conflict"),
                             ("D-9", "fault", "U001", "R-race-conflict")])
        self.assertEqual(sum(isinstance(r, dict) for r in results), 1)
        self.assertEqual(sum(isinstance(r, service.RequestConflictError) for r in results), 1)
        self.assertEqual(self.count("repair_tickets", "device_id", "D-8") +
                         self.count("repair_tickets", "device_id", "D-9"), 1)
        self.assertEqual(self.count("repair_requests", "request_id", "R-race-conflict"), 1)
        winner = next(r for r in results if isinstance(r, dict))
        self.assertEqual(self.count("repair_ticket_faults", "ticket_id", winner["ticket_id"]), 1)

    def test_08_recovery_database_error_is_not_business_duplicate(self):
        args = ("D-10", "fault", "U001", "R-race-failure")
        results = self.race([args, args], fail_recheck=True)
        self.assertEqual(sum(isinstance(r, dict) for r in results), 1)
        self.assertEqual(sum(isinstance(r, psycopg2.OperationalError) for r in results), 1,
                         [type(r).__name__ for r in results])

    def test_09_http_header_conflict_and_validation(self):
        client = TestClient(api.app)
        headers = {**self.auth_headers(), "Idempotency-Key": "R-http"}
        body = {"device_id": "D-11", "fault_description": "fault"}
        first = client.post("/tickets", headers=headers, json=body)
        self.assertEqual(first.status_code, 201, first.json())
        retry = client.post("/tickets", headers=headers, json=body)
        self.assertEqual(retry.status_code, 201)
        self.assertEqual(first.json()["ticket_id"], retry.json()["ticket_id"])
        changed = client.post("/tickets", headers=headers,
                              json={**body, "fault_description": "different fault"})
        self.assertEqual(changed.status_code, 409)
        for key in (None, "", "   ", "x" * 101):
            h = self.auth_headers()
            if key is not None:
                h["Idempotency-Key"] = key
            self.assertEqual(client.post("/tickets", headers=h, json=body).status_code, 422)
        self.assertEqual(client.post("/tickets", headers={"Idempotency-Key": "R-no-auth"},
                                     json=body).status_code, 401)
        self.assertEqual(self.count("repair_tickets", "device_id", "D-11"), 1)
        self.assertEqual(self.count("repair_ticket_faults", "ticket_id", first.json()["ticket_id"]), 1)

    def test_10_initial_fault_failure_rolls_back_all_three_tables(self):
        with self.assertRaises(psycopg2.errors.CheckViolation):
            service.create_repair_ticket("D-12", "fault-write-probe", "U001", "R-fault-failure")
        self.assertEqual(self.count("repair_tickets", "device_id", "D-12"), 0)
        self.assertEqual(self.count("repair_ticket_faults", "fault_description", "fault-write-probe"), 0)
        self.assertEqual(self.count("repair_requests", "request_id", "R-fault-failure"), 0)

    def test_11_description_length_validation_before_database(self):
        client = TestClient(api.app)
        headers = {**self.auth_headers(), "Idempotency-Key": "R-length"}
        with patch.object(api, "create_repair_ticket") as create:
            response = client.post("/tickets", headers=headers,
                                   json={"device_id": "D-13", "fault_description": "x" * 501})
            self.assertEqual(response.status_code, 422)
            create.assert_not_called()
        with self.assertRaises(ValueError):
            service.create_repair_ticket("D-13", "x" * 501, "U001", "R-length")
        self.assertEqual(self.count("repair_tickets", "device_id", "D-13"), 0)

    def test_12_append_dedup_replay_and_cross_operation_conflict(self):
        ticket = service.create_repair_ticket("D-14", "initial", "U001", "C-14")
        target = ticket["ticket_id"]
        first = append_ticket_fault(target, "  new fault  ", "U001", "A-14")
        self.assertTrue(first["added"])
        self.assertEqual(append_ticket_fault(target, "new fault", "U001", "A-14"), first)
        duplicate = append_ticket_fault(target, "new fault", "U001", "A-14-duplicate")
        self.assertFalse(duplicate["added"])
        self.assertEqual(duplicate["fault_id"], first["fault_id"])
        self.assertFalse(append_ticket_fault(target, "initial", "U001", "A-14-initial")["added"])
        with self.assertRaises(service.RequestConflictError):
            append_ticket_fault(target, "initial", "U001", "C-14")
        with self.assertRaises(service.RequestConflictError):
            service.create_repair_ticket("D-14", "new fault", "U001", "A-14")
        with self.assertRaises(service.RequestConflictError):
            append_ticket_fault(target, "changed", "U001", "A-14")
        self.assertEqual(len(get_ticket_faults(target, "U001")), 2)
        self.assertEqual(self.query("SELECT fault_description FROM repair_tickets WHERE ticket_id=%s", (target,)), [("initial",)])
        self.query("UPDATE repair_tickets SET status='closed' WHERE ticket_id=%s", (target,))
        self.assertEqual(append_ticket_fault(target, "new fault", "U001", "A-14"), first)
        self.assertEqual(append_ticket_fault(target, "new fault", "U001", "A-14-duplicate"), duplicate)
        with self.assertRaises(TicketClosedError):
            append_ticket_fault(target, "later fault", "U001", "A-14-later")

    def test_13_append_permissions_and_http(self):
        ticket = service.create_repair_ticket("D-15", "initial", "U001", "C-15")
        target = ticket["ticket_id"]
        with self.assertRaises(TicketOwnershipError):
            append_ticket_fault(target, "new", "U002", "A-15-denied")
        with self.assertRaises(TicketNotFoundError):
            append_ticket_fault("missing", "new", "U001", "A-15-missing")
        client = TestClient(api.app)
        path = f"/tickets/{target}/faults"
        own = {**self.auth_headers(), "Idempotency-Key": "A-15-http"}
        other = {**own, **self.auth_headers("U002")}
        self.assertEqual(client.get(path, headers=own).status_code, 200)
        self.assertEqual(client.get(path, headers=other).status_code, 403)
        self.assertEqual(client.get("/tickets/missing/faults", headers=own).status_code, 404)
        self.assertEqual(client.post(path, headers=other, json={"fault_description": "new"}).status_code, 403)
        self.assertEqual(client.post(path, headers={"Idempotency-Key": "no-auth"}, json={"fault_description": "new"}).status_code, 401)
        for body in [{"fault_description": "   "}, {"fault_description": "x" * 501},
                     {"fault_description": 123}, {"fault_description": None},
                     {"fault_description": "new", "device_id": "D-15"}]:
            self.assertEqual(client.post(path, headers=own, json=body).status_code, 422)
        first = client.post(path, headers=own, json={"fault_description": "new"})
        self.assertEqual(first.status_code, 200, first.json())
        self.assertTrue(first.json()["added"])
        self.assertEqual(client.post(path, headers=own, json={"fault_description": "new"}).json(), first.json())
        self.assertEqual(client.post(path, headers=own, json={"fault_description": "different"}).status_code, 409)
        self.assertEqual(len(client.get(path, headers=own).json()), 2)
        self.query("UPDATE repair_tickets SET status='closed' WHERE ticket_id=%s", (target,))
        self.assertEqual(client.post(path, headers={**own, "Idempotency-Key": "A-15-closed"}, json={"fault_description": "later"}).status_code, 409)

    def test_14_append_write_failures_roll_back_fault_and_request(self):
        target = service.create_repair_ticket("D-16", "initial", "U001", "C-16")["ticket_id"]
        with self.assertRaises(psycopg2.errors.CheckViolation):
            append_ticket_fault(target, "new", "U001", "rollback-probe")
        with self.assertRaises(psycopg2.errors.CheckViolation):
            append_ticket_fault(target, "fault-write-probe", "U001", "A-16-fail")
        self.assertEqual(len(get_ticket_faults(target, "U001")), 1)
        self.assertEqual(self.count("repair_requests", "request_id", "rollback-probe"), 0)
        self.assertEqual(self.count("repair_requests", "request_id", "A-16-fail"), 0)
        self.assertTrue(append_ticket_fault(target, "new", "U001", "A-16-ok")["added"])

    def test_15_concurrent_append_retries_and_duplicate_phenomena(self):
        target = service.create_repair_ticket("D-17", "initial", "U001", "C-17")["ticket_id"]
        args = (target, "new", "U001", "A-17-race")
        same = self.race([args, args], operation=append_ticket_fault)
        self.assertTrue(all(isinstance(r, dict) for r in same), [type(r).__name__ for r in same])
        self.assertEqual(same[0], same[1])
        self.assertTrue(same[0]["added"])
        different_keys = self.race([(target, "another", "U001", "A-17-first"),
                                    (target, "another", "U001", "A-17-second")], operation=append_ticket_fault)
        self.assertTrue(all(isinstance(r, dict) for r in different_keys), [type(r).__name__ for r in different_keys])
        self.assertEqual(sorted(r["added"] for r in different_keys), [False, True])
        self.assertEqual(different_keys[0]["fault_id"], different_keys[1]["fault_id"])
        self.assertEqual(len(get_ticket_faults(target, "U001")), 3)

    def test_16_same_append_key_concurrently_targets_different_tickets(self):
        a = service.create_repair_ticket("D-18", "initial", "U001", "C-18")["ticket_id"]
        b = service.create_repair_ticket("D-19", "initial", "U001", "C-19")["ticket_id"]
        results = self.race([(a, "new", "U001", "A-cross-ticket"),
                             (b, "new", "U001", "A-cross-ticket")], operation=append_ticket_fault)
        self.assertEqual(sum(isinstance(r, dict) for r in results), 1)
        self.assertEqual(sum(isinstance(r, service.RequestConflictError) for r in results), 1)
        self.assertEqual(len(get_ticket_faults(a, "U001")) + len(get_ticket_faults(b, "U001")), 3)
        self.assertEqual(self.count("repair_requests", "request_id", "A-cross-ticket"), 1)

    def test_17_clean_before_length_validation(self):
        client = TestClient(api.app)
        response = client.post("/tickets", headers={**self.auth_headers(), "Idempotency-Key": "R-trimmed-500"},
                               json={"device_id": " D-27 ", "fault_description": "  " + "x" * 500 + "  "})
        self.assertEqual(response.status_code, 201, response.json())
        self.assertEqual(len(response.json()["fault_description"]), 500)

    def test_18_database_failures_remain_server_errors(self):
        client = TestClient(api.app)
        headers = {**self.auth_headers(), "Idempotency-Key": "R-db-fail"}
        body = {"device_id": "D-28", "fault_description": "fault"}
        for error, status in [(psycopg2.OperationalError("probe"), 503),
                              (psycopg2.ProgrammingError("probe"), 500), (KeyError("probe"), 500)]:
            with self.assertLogs(api.logger, level="ERROR"):
                with patch.object(api, "create_repair_ticket", side_effect=error):
                    self.assertEqual(client.post("/tickets", headers=headers, json=body).status_code, status)

    def test_19_request_fault_must_belong_to_its_ticket(self):
        a = service.create_repair_ticket("D-28", "initial", "U001", "C-28")["ticket_id"]
        b = service.create_repair_ticket("D-29", "initial", "U001", "C-29")["ticket_id"]
        fault = get_ticket_faults(a, "U001")[0]["fault_id"]
        with self.assertRaises(psycopg2.errors.ForeignKeyViolation):
            self.query("""INSERT INTO repair_requests
                (request_id, reporter_id, device_id, fault_description, ticket_id, operation_type, fault_id, result_added)
                VALUES ('R-wrong-link','U001','D-29','initial',%s,'append',%s,FALSE)""", (b, fault))

    def test_20_fresh_schema_requires_request_fault_link(self):
        ticket = service.create_repair_ticket("D-30", "initial", "U001", "C-30")
        result = self.query("""
            SELECT r.operation_type, r.result_added, f.fault_description, f.created_at
            FROM repair_requests r JOIN repair_ticket_faults f
              ON f.ticket_id = r.ticket_id AND f.fault_id = r.fault_id
            WHERE r.reporter_id = %s AND r.request_id = %s
        """, ("U001", "C-30"))
        self.assertEqual(result, [("create", True, "initial", ticket["created_at"])])

        with self.assertRaises(psycopg2.errors.NotNullViolation):
            self.query("""
                UPDATE repair_requests SET fault_id = NULL
                WHERE reporter_id = %s AND request_id = %s
            """, ("U001", "C-30"))

    def test_21_create_and_append_concurrently_share_one_key(self):
        target = service.create_repair_ticket("D-26", "initial", "U001", "C-26")["ticket_id"]

        def operation(first_argument, description, user, key):
            if first_argument == "D-25":
                return service.create_repair_ticket(first_argument, description, user, key)
            return append_ticket_fault(first_argument, description, user, key)

        results = self.race([("D-25", "new", "U001", "R-mixed-race"),
                             (target, "new", "U001", "R-mixed-race")], operation=operation)
        self.assertEqual(sum(isinstance(r, dict) for r in results), 1)
        self.assertEqual(sum(isinstance(r, service.RequestConflictError) for r in results), 1)
        self.assertEqual(self.count("repair_requests", "request_id", "R-mixed-race"), 1)
        winner = next(r for r in results if isinstance(r, dict))
        create_won = "added" not in winner
        self.assertEqual(self.count("repair_tickets", "device_id", "D-25"), int(create_won))
        self.assertEqual(len(get_ticket_faults(target, "U001")), 1 if create_won else 2)


if __name__ == "__main__":
    # 服务端错误输出可能含测试 SQL 信息，测试只保留 unittest 的验收结果。
    with contextlib.redirect_stdout(io.StringIO()) as captured:
        result = unittest.main(verbosity=2, exit=False).result
    for line in captured.getvalue().splitlines():
        if line.startswith("Cleanup:"):
            print(line)
    raise SystemExit(0 if result.wasSuccessful() else 1)
