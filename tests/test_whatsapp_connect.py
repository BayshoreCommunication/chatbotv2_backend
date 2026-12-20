"""
tests/test_whatsapp_connect.py
──────────────────────────────
Unit tests for connecting a WhatsApp number (connect_whatsapp_embedded).
Meta's Graph API and Mongo are faked — nothing leaves the process.
"""

import json
import unittest
from unittest.mock import patch

import httpx
from pydantic import ValidationError

from config import settings
from model.apps_integration_model import WhatsAppEmbeddedConnectRequest
from services.apps_integration import channel_connections_service as service
from utils.token_encryption import decrypt_token, encrypt_token

WABA = "900"
NUMBER = "100"
OTHER_BUSINESS_NUMBER = "666"

_RealAsyncClient = httpx.AsyncClient


class FakeGraph:
    """Answers the Graph API calls the connect flow makes and records them."""

    def __init__(self, numbers=(NUMBER,), status="PENDING", register_error=None, down=()):
        self.numbers = list(numbers)
        self.status = status
        self.register_error = register_error
        self.down = down  # path endings that fail with a network error
        self.calls = []
        self.pins = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.split("/", 2)[2]
        self.calls.append(f"{request.method} {path}")
        if any(path.endswith(ending) for ending in self.down):
            raise httpx.ConnectError("network down", request=request)
        if path == "oauth/access_token":
            return httpx.Response(200, json={"access_token": "token"})
        if path == f"{WABA}/phone_numbers":
            return httpx.Response(200, json={"data": [{"id": n} for n in self.numbers]})
        if path == f"{WABA}/subscribed_apps":
            return httpx.Response(200, json={"success": True})
        if path.endswith("/register"):
            self.pins.append(json.loads(request.content)["pin"])
            if self.register_error:
                return httpx.Response(400, json={"error": {"code": self.register_error}})
            return httpx.Response(200, json={"success": True})
        if request.url.params.get("fields") == "status":
            return httpx.Response(200, json={"status": self.status})
        if request.url.params.get("fields") == "verified_name,display_phone_number":
            return httpx.Response(200, json={"verified_name": "Test Shop"})
        return httpx.Response(404, json={"error": {"code": 100}})

    def called(self, ending: str) -> bool:
        return any(call.endswith(ending) for call in self.calls)


class FakeCollection:
    def __init__(self, saved_pin_doc=None):
        self.saved_pin_doc = saved_pin_doc
        self.saved = []

    async def find_one(self, *args, **kwargs):
        return self.saved_pin_doc

    async def update_one(self, query, update, upsert=False):
        self.saved.append({**query, **update["$set"]})


class WhatsAppConnectTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        key = patch.object(settings, "TOKEN_ENCRYPTION_KEY", "ab" * 32)
        key.start()
        self.addCleanup(key.stop)

    async def connect(self, graph, phone_number_id=NUMBER, collection=None):
        self.collection = collection or FakeCollection()
        db = {service.CHANNEL_CONNECTIONS_COLLECTION: self.collection}

        def client(**kwargs):
            return _RealAsyncClient(transport=httpx.MockTransport(graph), **kwargs)

        with patch.object(httpx, "AsyncClient", client):
            return await service.connect_whatsapp_embedded(db, "company", "code", phone_number_id, WABA)

    async def test_new_number_is_registered_and_saved(self):
        graph = FakeGraph()
        connection = await self.connect(graph)
        self.assertEqual(connection.external_id, NUMBER)
        self.assertEqual(connection.page_name, "Test Shop")
        saved = self.collection.saved[0]
        self.assertEqual(saved["status"], "active")
        self.assertEqual(decrypt_token(saved["registration_pin"]), graph.pins[0])

    async def test_number_of_another_business_is_rejected(self):
        graph = FakeGraph()
        with self.assertRaises(service.ChannelOAuthError):
            await self.connect(graph, phone_number_id=OTHER_BUSINESS_NUMBER)
        self.assertEqual(self.collection.saved, [])
        self.assertFalse(graph.called("/register"))
        self.assertFalse(graph.called("/subscribed_apps"))

    async def test_unreadable_account_is_rejected(self):
        with self.assertRaises(service.ChannelOAuthError):
            await self.connect(FakeGraph(down=("/phone_numbers",)))
        self.assertEqual(self.collection.saved, [])

    async def test_failed_registration_is_not_saved(self):
        with self.assertRaises(service.ChannelOAuthError) as caught:
            await self.connect(FakeGraph(register_error=133005))
        self.assertIn("two-step verification", str(caught.exception))
        self.assertEqual(self.collection.saved, [])

    async def test_unknown_registration_error_is_not_saved(self):
        for graph in (FakeGraph(register_error=1), FakeGraph(down=("/register",))):
            with self.assertRaises(service.ChannelOAuthError):
                await self.connect(graph)
            self.assertEqual(self.collection.saved, [])

    async def test_already_registered_number_is_not_registered_again(self):
        graph = FakeGraph(status="CONNECTED")
        await self.connect(graph)
        self.assertFalse(graph.called("/register"))
        # Left out of the update so a PIN saved earlier isn't overwritten.
        self.assertNotIn("registration_pin", self.collection.saved[0])

    async def test_saved_pin_is_reused(self):
        graph = FakeGraph()
        await self.connect(graph, collection=FakeCollection({"registration_pin": encrypt_token("123456")}))
        self.assertEqual(graph.pins, ["123456"])

    async def test_business_app_number_is_looked_up_and_never_registered(self):
        graph = FakeGraph()
        connection = await self.connect(graph, phone_number_id="")
        self.assertEqual(connection.external_id, NUMBER)
        self.assertFalse(graph.called("/register"))
        self.assertTrue(self.collection.saved[0]["business_app_coexistence"])

    async def test_business_app_account_without_a_number_is_rejected(self):
        with self.assertRaises(service.ChannelOAuthError):
            await self.connect(FakeGraph(numbers=()), phone_number_id="")
        self.assertEqual(self.collection.saved, [])

    def test_request_ids_must_be_numeric(self):
        WhatsAppEmbeddedConnectRequest(code="c", waba_id=WABA)
        for ids in ({"waba_id": "me/accounts"}, {"waba_id": ""}, {"waba_id": WABA, "phone_number_id": "1?x"}):
            with self.assertRaises(ValidationError):
                WhatsAppEmbeddedConnectRequest(code="c", **ids)


if __name__ == "__main__":
    unittest.main()
