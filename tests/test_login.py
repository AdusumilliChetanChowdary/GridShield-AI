"""Offline sign-in checks. No real service or operator credentials are used."""
import os
import re
import secrets
import unittest
from unittest.mock import patch

from hosted.site import create_preview, credentials


HOST = "gridshield-test.onrender.com"
BASE = "https://" + HOST


class LoginTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.password = "test phrase " + secrets.token_urlsafe(24)
        with patch.dict(os.environ, RENDER_EXTERNAL_HOSTNAME=HOST,
                        GRIDSHIELD_ACCESS_KEY=cls.password):
            os.environ.pop("GRIDSHIELD_TOTP_SECRET", None)
            cls.app = create_preview()
        cls.addClassCleanup(cls.app.extensions["workdir"].cleanup)

    def setUp(self):
        from src import database
        database.clear_logins("owner")
        self.client = self.app.test_client()

    def form(self, client=None):
        page = (client or self.client).get("/login", base_url=BASE)
        token = re.search(r'name="csrf_token" value="([^"]+)"', page.text)[1]
        return dict(csrf_token=token, username="admin", password=self.password)

    def login(self, data, client=None, origin=BASE):
        return (client or self.client).post("/login", base_url=BASE, data=data,
                                            headers={"Origin": origin})

    def test_no_public_password(self):
        for value in ("", "too short", " " * 20):
            with patch.dict(os.environ, RENDER_EXTERNAL_HOSTNAME=HOST,
                            GRIDSHIELD_ACCESS_KEY=value):
                with self.assertRaises(RuntimeError):
                    credentials()

    def test_login_page_and_private_routes(self):
        page = self.client.get("/login", base_url=BASE)
        self.assertEqual(page.status_code, 200)
        self.assertIn('name="username"', page.text)
        self.assertIn('type="password"', page.text)
        self.assertIn('autocomplete="current-password"', page.text)
        for text in ("Authenticator", "Access key", 'name="otp"', self.password):
            self.assertNotIn(text, page.text)
        for path in ("/dashboard", "/simulation", "/logs.csv", "/api/grid-state"):
            self.assertEqual(self.client.get(path, base_url=BASE).location, "/login")
        self.assertEqual(self.client.get("/first-password", base_url=BASE).status_code, 404)

    def test_sign_in_session_replacement_and_logout(self):
        response = self.login(self.form())
        self.assertEqual(response.location, "/dashboard")
        for attr in ("__Host-gridshield", "HttpOnly", "Secure", "SameSite=Strict"):
            self.assertIn(attr, response.headers["Set-Cookie"])
        self.assertEqual(self.client.get("/simulation", base_url=BASE).status_code, 200)
        second = self.app.test_client()
        self.assertEqual(self.login(self.form(second), second).location, "/dashboard")
        self.assertEqual(self.client.get("/dashboard", base_url=BASE).location, "/login")
        dashboard = second.get("/dashboard", base_url=BASE)
        token = re.search(r'name="csrf_token" value="([^"]+)"', dashboard.text)[1]
        cookie = second.get_cookie("__Host-gridshield", domain=HOST)
        logout = second.post("/logout", base_url=BASE, data={"csrf_token": token},
                             headers={"Origin": BASE})
        self.assertEqual(logout.location, "/login")
        second.set_cookie("__Host-gridshield", cookie.value, domain=HOST)
        self.assertEqual(second.get("/dashboard", base_url=BASE).location, "/login")

    def test_form_protection_and_login_limit(self):
        form = self.form()
        self.assertEqual(self.login(dict(form, csrf_token="")).status_code, 400)
        self.assertEqual(self.login(form, origin="https://other.invalid").status_code, 403)
        self.assertEqual(self.login(dict(form, username="other")).status_code, 401)
        for _ in range(4):
            result = self.login(dict(form, password="incorrect"))
            self.assertEqual(result.status_code, 401)
            self.assertIn("Incorrect username or password", result.text)
        result = self.login(form)
        self.assertEqual(result.status_code, 429)
        self.assertEqual(result.headers["Retry-After"], "60")
        self.assertEqual(self.client.get("/simulation", base_url=BASE).location, "/login")
