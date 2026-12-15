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

    def demo_login(self, client):
        form = dict(self.form(client), password="Admin@123")
        result = self.login(form, client)
        self.assertEqual(result.status_code, 303)
        self.assertEqual(result.location, "/dashboard")
        self.assertIn("Change password", client.get("/dashboard", base_url=BASE).text)

    def submit(self, client, route, form):
        page = client.get(route, base_url=BASE)
        token = re.search(r'name="csrf_token" value="([^"]+)"', page.text)[1]
        return client.post(route, base_url=BASE, data=dict(form, csrf_token=token),
                           headers={"Origin": BASE})

    def record(self, client, phrase):
        data = dict(command=phrase, pv_output_kw=70, load_demand_kw=90,
                    battery_soc_pct=52, minimum_soc_pct=20, maximum_soc_pct=95)
        result = self.submit(client, "/detection", data)
        self.assertEqual(result.status_code, 200)
        self.assertIn("Command evaluation completed", result.text)

    def test_public_pair_only_starts_an_empty_demo(self):
        self.assertIn("admin /", self.client.get("/login", base_url=BASE).text)
        self.assertIn("Admin@123", self.client.get("/login", base_url=BASE).text)
        form = self.form()
        self.assertEqual(self.login(dict(form, username="other", password="Admin@123")).status_code, 401)
        for _ in range(4):
            self.assertEqual(self.login(dict(form, password="incorrect")).status_code, 401)
        self.assertEqual(self.login(form).status_code, 429)
        self.demo_login(self.client)
        self.assertIn("No command evaluations yet", self.client.get("/dashboard", base_url=BASE).text)
        # The public demo never clears private sign-in throttling.
        other = self.app.test_client()
        self.assertEqual(self.login(self.form(other), other).status_code, 429)

    def test_simultaneous_visitors_and_operator_are_separate(self):
        from concurrent.futures import ThreadPoolExecutor
        one, two, owner = (self.app.test_client() for _ in range(3))
        self.assertEqual(self.login(self.form(owner), owner).location, "/dashboard")
        self.assertEqual(owner.get("/demo/password", base_url=BASE).status_code, 404)
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(self.demo_login, (one, two)))
        self.record(one, "Start charging the battery")
        self.record(two, "Discharge the battery")
        self.record(owner, "Open the distribution switch")
        for client, own, other, private in (
            (one, "Start charging the battery", "Discharge the battery", "Open the distribution switch"),
            (two, "Discharge the battery", "Start charging the battery", "Open the distribution switch"),
            (owner, "Open the distribution switch", "Discharge the battery", "Start charging the battery"),
        ):
            for path in ("/logs", "/logs/1", "/logs.csv"):
                rows = client.get(path, base_url=BASE, buffered=True).text
                self.assertIn(own, rows)
                self.assertNotIn(other, rows)
                self.assertNotIn(private, rows)
            self.assertIn("Commands: 1", client.get("/report.txt", base_url=BASE).text)
        old = one.get_cookie("__Host-gridshield", domain=HOST)
        token = re.search(r'name="csrf_token" value="([^"]+)"', one.get("/dashboard", base_url=BASE).text)[1]
        one.post("/logout", base_url=BASE, data=dict(csrf_token=token), headers={"Origin": BASE})
        one.set_cookie("__Host-gridshield", old.value, domain=HOST)
        self.assertEqual(one.get("/simulation", base_url=BASE).location, "/login")
        self.assertEqual(two.get("/simulation", base_url=BASE).status_code, 200)
        self.assertEqual(owner.get("/simulation", base_url=BASE).status_code, 200)

    def test_browser_password_does_not_change_the_public_login(self):
        one, two = self.client, self.app.test_client()
        self.demo_login(one)
        self.record(one, "Start charging the battery")
        personal = secrets.token_urlsafe(8)
        form = dict(old_password="Admin@123", new_password=personal, confirm_password=personal)
        rejected = self.submit(one, "/demo/password", dict(form, old_password="wrong"))
        self.assertIn("Check your current password", rejected.text)
        self.assertEqual(self.submit(one, "/demo/password", form).location, "/dashboard")
        token = re.search(r'name="csrf_token" value="([^"]+)"', one.get("/dashboard", base_url=BASE).text)[1]
        one.post("/logout", base_url=BASE, data=dict(csrf_token=token), headers={"Origin": BASE})
        self.assertEqual(one.get("/simulation", base_url=BASE).location, "/login")
        self.assertEqual(self.login(dict(self.form(two), password=personal), two).status_code, 401)
        self.demo_login(two)
        self.assertIn("Commands: 0", two.get("/report.txt", base_url=BASE).text)
        self.assertEqual(self.login(dict(self.form(one), password=personal), one).location, "/dashboard")
        self.assertIn("Commands: 1", one.get("/report.txt", base_url=BASE).text)
        self.assertIn("Start charging the battery", one.get("/logs.csv", base_url=BASE).text)

    def test_expired_demo_cannot_reopen_private_data(self):
        self.demo_login(self.client)
        with patch("hosted.demos.monotonic", return_value=10**12):
            self.assertEqual(self.client.get("/logs.csv", base_url=BASE).location, "/login")
        self.demo_login(self.client)
        self.assertIn("Commands: 0", self.client.get("/report.txt", base_url=BASE).text)
