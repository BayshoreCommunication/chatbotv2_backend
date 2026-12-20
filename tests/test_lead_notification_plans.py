"""Which plans can send new leads to extra addresses.

Run: .venv/bin/python -m unittest tests.test_lead_notification_plans
"""

import unittest

from bson import ObjectId

from services import lead_notification_service as svc

COMPANY_ID = str(ObjectId())


class _Cursor:
    def __init__(self, docs):
        self._docs = docs

    def sort(self, *_):
        return self

    async def __aiter__(self):
        for doc in self._docs:
            yield doc


class _Collection:
    def __init__(self, docs):
        self._docs = docs

    async def find_one(self, *_):
        return self._docs[0] if self._docs else None

    def find(self, *_):
        return _Cursor(self._docs)


def _db(tier, status="active"):
    return {
        "users": _Collection([{"email": "owner@example.com", "company_name": "Acme"}]),
        "subscriptions": _Collection([{"subscription_tier": tier, "subscription_status": status}]),
        svc.COLLECTION: _Collection([{"email": "sales@example.com"}]),
    }


class LeadNotificationPlanTests(unittest.IsolatedAsyncioTestCase):
    async def _recipients(self, *args):
        return (await svc.get_recipients(_db(*args), COMPANY_ID))[0]

    async def test_paid_plans_email_extra_addresses(self):
        for tier in ("professional", "advanced", "enterprise"):
            for status in ("active", "trialing", "past_due"):
                with self.subTest(tier=tier, status=status):
                    self.assertEqual(
                        await self._recipients(tier, status),
                        ["owner@example.com", "sales@example.com"],
                    )

    async def test_free_or_cancelled_emails_only_the_owner(self):
        for tier, status in (("free", "active"), ("professional", "canceled")):
            with self.subTest(tier=tier, status=status):
                self.assertEqual(await self._recipients(tier, status), ["owner@example.com"])


if __name__ == "__main__":
    unittest.main()
