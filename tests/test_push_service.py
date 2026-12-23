"""Mobile push: device registration, who gets pushed, and stale-token cleanup.

Run: .venv/bin/python -m unittest tests.test_push_service
"""

import unittest
from unittest import mock

from bson import ObjectId

from services import push_service


def _matches(doc, query):
    for key, cond in query.items():
        val = doc.get(key)
        if isinstance(cond, dict):
            if "$in" in cond and val not in cond["$in"]:
                return False
        elif val != cond:
            return False
    return True


class _Cursor:
    def __init__(self, docs):
        self.docs = docs

    async def to_list(self, length=None):
        return list(self.docs)


class _Collection:
    def __init__(self, docs=None):
        self.docs = list(docs or [])

    def find(self, query, _projection=None):
        return _Cursor([d for d in self.docs if _matches(d, query)])

    async def update_one(self, query, update, upsert=False):
        for d in self.docs:
            if _matches(d, query):
                d.update(update.get("$set", {}))
                return
        if upsert:
            self.docs.append({**query, **update.get("$setOnInsert", {}), **update.get("$set", {})})

    async def delete_one(self, query):
        for d in self.docs:
            if _matches(d, query):
                self.docs.remove(d)
                return

    async def delete_many(self, query):
        self.docs = [d for d in self.docs if not _matches(d, query)]


class _DB(dict):
    def __getitem__(self, name):
        return self.setdefault(name, _Collection())


class _Response:
    def __init__(self, data):
        self._data = data

    def json(self):
        return {"data": self._data}


class _Client:
    sent: list = []
    tickets: list = []

    def __init__(self, *_, **__):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def post(self, _url, json=None, headers=None):
        _Client.sent.append(json)
        return _Response(_Client.tickets[: len(json)])


TOKEN_A = "ExponentPushToken[aaa]"
TOKEN_B = "ExponentPushToken[bbb]"
TOKEN_C = "ExponentPushToken[ccc]"


class PushServiceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        _Client.sent = []
        _Client.tickets = []

    def test_token_format(self):
        self.assertTrue(push_service.is_valid_token(TOKEN_A))
        self.assertTrue(push_service.is_valid_token("ExpoPushToken[x-y_z]"))
        self.assertFalse(push_service.is_valid_token("hello"))
        self.assertFalse(push_service.is_valid_token(""))

    async def test_same_phone_moves_to_the_new_account(self):
        db = _DB()
        await push_service.register_device(db, "company1", TOKEN_A)
        await push_service.register_device(db, "company2", TOKEN_A)
        devices = db["push_devices"].docs
        self.assertEqual(len(devices), 1)
        self.assertEqual(devices[0]["company_id"], "company2")

    async def test_removed_team_member_gets_no_push(self):
        active_id, revoked_id = ObjectId(), ObjectId()
        db = _DB()
        db["team_access"].docs = [
            {"_id": active_id, "status": "active"},
            {"_id": revoked_id, "status": "revoked"},
        ]
        await push_service.register_device(db, "c1", TOKEN_A)                      # owner
        await push_service.register_device(db, "c1", TOKEN_B, str(active_id))      # active member
        await push_service.register_device(db, "c1", TOKEN_C, str(revoked_id))     # removed member
        await push_service.register_device(db, "c2", "ExponentPushToken[other]")   # another company
        tokens = await push_service._active_tokens(db, "c1")
        self.assertEqual(sorted(tokens), sorted([TOKEN_A, TOKEN_B]))

    async def test_send_and_drop_uninstalled_phones(self):
        db = _DB()
        await push_service.register_device(db, "c1", TOKEN_A)
        await push_service.register_device(db, "c1", TOKEN_B)
        _Client.tickets = [
            {"status": "ok", "id": "1"},
            {"status": "error", "details": {"error": "DeviceNotRegistered"}},
        ]
        with mock.patch.object(push_service.httpx, "AsyncClient", _Client):
            sent = await push_service.send_to_company(
                db, "c1", "New lead captured", "Jane left her details", {"lead_id": "L1"})
        self.assertEqual(sent, 1)
        msg = _Client.sent[0][0]
        self.assertEqual(msg["title"], "New lead captured")
        self.assertEqual(msg["data"], {"lead_id": "L1"})
        self.assertEqual([d["token"] for d in db["push_devices"].docs], [TOKEN_A])

    async def test_no_devices_no_request(self):
        with mock.patch.object(push_service.httpx, "AsyncClient", _Client):
            self.assertEqual(await push_service.send_to_company(_DB(), "c1", "t", "b"), 0)
        self.assertEqual(_Client.sent, [])


class NotificationPushHookTests(unittest.IsolatedAsyncioTestCase):
    async def test_new_lead_notification_is_pushed(self):
        from services import notification_service

        class _InsertResult:
            inserted_id = ObjectId()

        class _Notifications:
            async def insert_one(self, _doc):
                return _InsertResult()

        class _Users:
            async def find_one(self, *_a, **_k):
                return None

        db = {"notifications": _Notifications(), "users": _Users()}
        with mock.patch.object(notification_service.push_service, "send_in_background") as push, \
             mock.patch.object(notification_service.ws_manager, "notify_admin", mock.AsyncMock()):
            await notification_service.create_lead_notification(db, "c1", "L1", "Jane", None)
        push.assert_called_once()
        _db, company_id, title, body = push.call_args.args
        self.assertEqual(company_id, "c1")
        self.assertEqual(title, "New lead captured")
        self.assertIn("Jane", body)
        self.assertEqual(push.call_args.kwargs["data"]["lead_id"], "L1")


if __name__ == "__main__":
    unittest.main()
