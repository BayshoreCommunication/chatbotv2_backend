"""The app-store review account signs in with a fixed code and gets no email.

Run: .venv/bin/python -m unittest tests.test_review_login
"""

import unittest
from unittest import mock

from schemas.user import LoginOTPRequest, LoginOTPVerifyRequest
from services import auth_service


class _Users:
    def __init__(self, doc):
        self.doc = doc

    async def find_one(self, query):
        return self.doc if query.get("email") == self.doc["email"] else None

    async def update_one(self, _query, update):
        self.doc.update(update["$set"])


class _DB:
    def __init__(self, doc):
        self.users = _Users(doc)

    def __getitem__(self, name):
        assert name == "users"
        return self.users


def _user(email):
    return {
        "_id": "u1", "email": email, "role": "user", "company_name": "Acme",
        "is_verified": True, "is_active": True,
    }


class ReviewLoginTests(unittest.IsolatedAsyncioTestCase):
    async def test_review_account_uses_fixed_code_without_email(self):
        db = _DB(_user("review@goconverto.com"))
        with mock.patch.object(auth_service.settings, "APP_REVIEW_EMAIL", "Review@GoConverto.com"), \
             mock.patch.object(auth_service.settings, "APP_REVIEW_OTP", "246810"), \
             mock.patch.object(auth_service, "send_login_otp_email", mock.AsyncMock()) as send:
            res = await auth_service.request_login_otp(db, LoginOTPRequest(email="review@goconverto.com"))
            self.assertNotIn("error", res)
            send.assert_not_called()
            token = await auth_service.verify_login_otp(
                db, LoginOTPVerifyRequest(email="review@goconverto.com", otp_code="246810"))
        self.assertIn("access_token", token)

    async def test_other_accounts_still_get_a_random_emailed_code(self):
        db = _DB(_user("owner@example.com"))
        with mock.patch.object(auth_service.settings, "APP_REVIEW_EMAIL", "review@goconverto.com"), \
             mock.patch.object(auth_service.settings, "APP_REVIEW_OTP", "246810"), \
             mock.patch.object(auth_service, "send_login_otp_email", mock.AsyncMock()) as send:
            await auth_service.request_login_otp(db, LoginOTPRequest(email="owner@example.com"))
        send.assert_called_once()
        self.assertNotEqual(db.users.doc["otp_code"], "246810")

    def test_off_unless_both_settings_are_valid(self):
        for email, otp in [("", "246810"), ("review@goconverto.com", ""), ("review@goconverto.com", "12ab56")]:
            with mock.patch.object(auth_service.settings, "APP_REVIEW_EMAIL", email), \
                 mock.patch.object(auth_service.settings, "APP_REVIEW_OTP", otp):
                self.assertIsNone(auth_service._review_login_otp("review@goconverto.com"))


if __name__ == "__main__":
    unittest.main()
