"""The new-lead email names where the lead came from.

Run: .venv/bin/python -m unittest tests.test_new_lead_email
"""

import unittest
from unittest import mock

from utils import email


class _Response:
    status_code = 200
    text = ""


class _Client:
    sent: list[dict] = []

    def __init__(self, *_, **__):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        return False

    async def post(self, _url, headers=None, json=None):
        _Client.sent.append(json)
        return _Response()


class NewLeadEmailTests(unittest.IsolatedAsyncioTestCase):
    def test_subject_names_the_source(self):
        cases = {
            "widget": "New lead from Website: Jane",
            "messenger": "New lead from Facebook Messenger: Jane",
            "instagram": "New lead from Instagram: Jane",
            "whatsapp": "New lead from WhatsApp: Jane",
            None: "New lead from Website: Jane",
            "something-new": "New lead from Website: Jane",
        }
        for source, subject in cases.items():
            with self.subTest(source=source):
                self.assertEqual(email.new_lead_email_subject(source, "Jane", None, None), subject)

    def test_subject_falls_back_to_contact_details(self):
        self.assertEqual(
            email.new_lead_email_subject("whatsapp", None, None, "+15551234567"),
            "New lead from WhatsApp: +15551234567",
        )

    async def test_email_body_shows_the_source(self):
        _Client.sent = []
        with mock.patch.object(email.httpx, "AsyncClient", _Client):
            await email.send_new_lead_email(
                to_email="owner@example.com", company_name="Acme", lead_name="Jane",
                lead_email="jane@example.com", lead_phone=None, lead_message="Price?",
                created_at=None, lead_id="abc", source="instagram",
            )
        sent = _Client.sent[0]
        self.assertEqual(sent["subject"], "New lead from Instagram: Jane")
        self.assertIn("New lead from Instagram</h2>", sent["html"])
        self.assertIn(">Source</td>", sent["html"])


if __name__ == "__main__":
    unittest.main()
