"""Run offline in a fresh process with the restored preview weights."""
import csv
import io
import os
import re
import secrets
import unittest
from unittest.mock import patch

from hosted.site import create_preview

HOST = "gridshield-test.onrender.com"
BASE = "https://" + HOST


class PreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict(os.environ, RENDER_EXTERNAL_HOSTNAME=HOST, RENDER="false"):
            os.environ.pop("GRIDSHIELD_DATABASE_URL", None)
            cls.app = create_preview()
        cls.app.config.update(TESTING=True)
        cls.addClassCleanup(cls.app.extensions["workdir"].cleanup)

    def setUp(self):
        self.client = self.app.test_client()
        self.email = secrets.token_hex(12) + "@example.com"
        self.password = secrets.token_urlsafe(15)

    def get(self, path, client=None):
        return (client or self.client).get(path, base_url=BASE)

    def post(self, path, client=None, *, origin=BASE, **data):
        client = client or self.client
        if "csrf_token" not in data:
            page = self.get("/dashboard" if path == "/logout" else path, client)
            data["csrf_token"] = re.search('name="csrf_token" value="([^"]+)"', page.text)[1]
        return client.post(path, base_url=BASE, data=data, headers={"Origin": origin})

    def register(self, client=None, **overrides):
        args = dict(full_name="Test User", email=self.email, password=self.password,
                    confirm_password=self.password)
        return self.post("/register", client, **dict(args, **overrides))

    def login(self, client=None, **overrides):
        args = dict(email=self.email, password=self.password)
        return self.post("/login", client, **dict(args, **overrides))

    def test_public_pages_do_not_open_account_connections(self):
        with patch("hosted.accounts.Accounts.transaction", side_effect=AssertionError):
            for path in ("/", "/healthz", "/login", "/register"):
                self.assertEqual(self.get(path).status_code, 200)
        self.assertIn("please register again", self.get("/login").text)
        self.assertNotIn("14 January 2027", self.get("/register").text)

    def test_outage_preserves_the_form_and_never_echoes_the_password(self):
        from hosted.accounts import AccountStoreError

        with patch("hosted.accounts.Accounts.transaction", side_effect=AccountStoreError):
            for send in (self.register, self.login):
                response = send()
                self.assertEqual(response.status_code, 503)
                self.assertEqual(response.headers["Retry-After"], "60")
                self.assertIn("temporarily unavailable", response.text)
                self.assertNotIn(self.password, response.text)
                self.assertIn('name="csrf_token"', response.text)
        self.assertEqual(self.register().location, "/dashboard")

    def test_postgres_starts_on_demand_and_retries_without_local_fallback(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import psycopg
        from hosted.accounts import Accounts, AccountStoreError

        with TemporaryDirectory() as folder, patch("hosted.accounts.psycopg.connect") as connect:
            accounts = Accounts(folder, "postgresql://host.invalid/example")
            connect.assert_not_called()
            db = connect.return_value.__enter__.return_value
            db.execute.side_effect = psycopg.OperationalError("internal diagnostic")
            with self.assertRaises(AccountStoreError) as failure:
                accounts.current({"account_id": "test", "version": 1})
            self.assertNotIn("internal diagnostic", str(failure.exception))
            self.assertFalse((Path(folder) / "accounts.sqlite").exists())
            db.execute.side_effect = None
            db.execute.return_value.fetchone.return_value = (1,)
            for _ in range(2):
                self.assertTrue(accounts.current({"account_id": "test", "version": 1}))
            args = connect.call_args.kwargs
            self.assertEqual(args["sslmode"], "verify-full")
            self.assertTrue(Path(args["sslrootcert"]).is_file())
            self.assertEqual(args["channel_binding"], "require")
            statements = [call.args[0] for call in db.execute.call_args_list]
            self.assertFalse(any("CREATE" in statement for statement in statements))
            self.assertIn("WHERE account_id=%s AND version=%s", statements[-1])

    def test_registration_required(self):
        for path in ("/dashboard", "/grid", "/project", "/reports", "/report.txt", "/simulation",
                     "/api/simulation-state", "/performance", "/logs.csv", "/api/grid-state",
                     "/performance/unknown/predictions.csv"):
            self.assertEqual(self.get(path).location, "/login")
        for path in ("/first-password", "/demo/password", "/materials", "/approved-abstract"):
            self.assertEqual(self.get(path).status_code, 404)
        page = self.get("/login")
        self.assertIn('type="email"', page.text)
        self.assertIn('href="/register"', page.text)
        self.assertNotIn('name="username"', page.text)
        self.assertNotIn("Authenticator", page.text)
        self.assertEqual(self.post("/login", username="admin", password="Admin@123").status_code, 400)
        self.assertEqual(self.get("/dashboard").location, "/login")

    def test_validation_duplicate_and_confirmation(self):
        for values in (dict(email="not an email"), dict(full_name=" "), dict(confirm_password="other"),
                       dict(password="short", confirm_password="short"), dict(full_name="x"*81)):
            self.assertEqual(self.register(**values).status_code, 400)
        self.assertEqual(self.register().location, "/dashboard")
        other = self.app.test_client()
        alt = secrets.token_urlsafe(14)
        duplicate = self.register(other, email=self.email.upper(), password=alt, confirm_password=alt)
        self.assertEqual(duplicate.status_code, 400)
        self.assertNotIn(alt, duplicate.text)
        self.assertEqual(self.login(other, password=alt).status_code, 401)
        self.assertEqual(self.login(other, email=self.email.upper()).location, "/dashboard")

    def test_origin_token_cookie_and_logout(self):
        self.assertEqual(self.post("/register", csrf_token="invalid").status_code, 400)
        self.assertEqual(self.post("/register", origin="https://example.com").status_code, 403)
        response = self.register()
        for part in ("__Host-gridshield", "HttpOnly", "Secure", "SameSite=Strict"):
            self.assertIn(part, response.headers["Set-Cookie"])
        cookie = self.client.get_cookie("__Host-gridshield", domain=HOST)
        self.assertEqual(self.post("/logout").location, "/login")
        self.client.set_cookie("__Host-gridshield", cookie.value, domain=HOST)
        self.assertEqual(self.get("/dashboard").location, "/login")

    def test_three_accounts_with_same_display_name_and_password_change(self):
        # Separate browsers and the same display name must never merge accounts.
        self.register()
        same = self.app.test_client()
        self.assertEqual(self.login(same).location, "/dashboard")
        others = [(self.app.test_client(), secrets.token_hex(8) + "@example.com",
                   secrets.token_urlsafe(12)) for _ in range(2)]
        for client, email, password in others:
            self.assertEqual(self.register(client, email=email, password=password,
                                           confirm_password=password).location, "/dashboard")
        new = secrets.token_urlsafe(12)
        for old, confirm in (("incorrect", new), (self.password, "mismatch")):
            self.assertEqual(self.post("/project", old_password=old, new_password=new,
                                       confirm_password=confirm).status_code, 400)
        self.assertEqual(self.post("/project", old_password=self.password, new_password=new,
                                   confirm_password=new).location, "/project#password")
        self.assertEqual(self.get("/dashboard", same).location, "/login")
        self.assertEqual(self.get("/dashboard").status_code, 200)
        self.post("/logout")
        self.assertEqual(self.login().status_code, 401)
        self.assertEqual(self.login(password=new).location, "/dashboard")
        for client, email, password in others:
            self.assertEqual(self.get("/dashboard", client).status_code, 200)
            self.post("/logout", client)
            self.assertEqual(self.login(client, email=email, password=password).location, "/dashboard")

    def test_login_throttling_is_per_identity(self):
        self.register()
        self.post("/logout")
        for _ in range(5):
            self.assertEqual(self.login(password="incorrect").status_code, 401)
        self.assertEqual(self.login().status_code, 429)
        other = self.app.test_client()
        self.assertEqual(self.register(other, email="second@example.com").location, "/dashboard")
        self.post("/logout", other)
        self.assertEqual(self.login(other, email="second@example.com").location, "/dashboard")

    def test_separate_activity_in_one_browser(self):
        from app import DEMO_SCENARIOS
        self.register()
        example = DEMO_SCENARIOS["malicious"]
        self.post("/detection", command=example["command"], **example["state"])
        for path in ("/dashboard", "/grid", "/simulation", "/alerts", "/logs", "/reports",
                     "/logs/1", "/project", "/api/simulation-state", "/api/grid-state"):
            self.assertEqual(self.get(path).status_code, 200, path)
        self.assertIn(example["command"], self.get("/logs.csv").text)
        self.post("/logout")
        self.register(email="unrelated@example.com")
        self.assertNotIn(example["command"], self.get("/logs.csv").text)
        self.assertEqual(self.get("/logs/1").location, "/logs")
        self.assertIn("log was not found", self.get("/logs").text)
        self.assertNotIn(example["command"], self.get("/alerts").text)
        self.post("/logout")
        self.login()
        self.assertIn(example["command"], self.get("/logs.csv").text)

    def test_expired_session_can_reopen_account(self):
        from hosted.demos import monotonic
        self.register()
        with patch("hosted.demos.monotonic", return_value=monotonic() + 1201):
            self.assertEqual(self.get("/dashboard").location, "/login")
            self.assertEqual(self.login().location, "/dashboard")

    def test_real_evaluation_and_download_isolation(self):
        self.register()
        other = self.app.test_client()
        self.register(other, email="benchmark@example.com")
        page = self.get("/performance")
        self.assertEqual(page.text.count('data-rows="'), 8)
        self.assertIn("Example result", page.text)
        args = dict(backend="minilm", evaluation_source="fresh", ablations="on", paper_reference="on")
        self.assertEqual(self.post("/performance", action="check_model", **args).status_code, 200)
        self.assertIn("Example result", self.get("/performance").text)
        self.assertEqual(self.post("/performance", action="evaluate", **args).location, "/performance#result")
        page = self.get("/performance")
        for name in ("Your saved result", "Published reference comparison", "Same-data system comparison",
                     "0 / 1856", "Three-class confusion matrix", "Evaluation audit"):
            self.assertIn(name, page.text)
        links = re.findall(r'href="(/performance/[^"]+\.csv)"', page.text)
        self.assertEqual(len(links), 3)
        for link in links:
            self.assertEqual(self.get(link, other).status_code, 409)
            data = self.get(link)
            self.assertEqual(data.mimetype, "text/csv")
            rows = list(csv.DictReader(io.StringIO(data.text)))
            if link.endswith("/predictions.csv"):
                self.assertEqual(len(rows), 1856)
                self.assertEqual(sum(r["true_label"] != r["predicted_label"] for r in rows), 0)
                self.assertEqual(sum(r["true_label"] != r["lexical_label"] for r in rows), 11)
        self.assertIn("YOUR SAVED RUN", self.get("/report.txt").text)
        self.assertIn("EXAMPLE RUN", self.get("/report.txt", other).text)
        self.assertEqual(self.post("/performance", backend="unknown", evaluation_source="fresh").status_code, 400)
        self.assertIn("Your saved result", self.get("/performance").text)
        self.assertEqual(self.post("/performance", backend="lexical", evaluation_source="all").status_code, 303)
        self.assertIn("0 / 3600", self.get("/performance").text)
        self.assertEqual(self.get(links[0]).status_code, 409)

    def test_project_and_auth_branding(self):
        homepage = self.get("/").text
        self.assertIn("Check a command", homepage)
        self.assertIn("Battery charging", homepage)
        self.assertIn('href="/register"', homepage)
        self.assertIn('href="/login"', homepage)
        self.assertIn("/static/preview.css", homepage)
        self.assertNotIn("power-lines.webp", homepage)
        self.assertNotIn("/static/app.css", homepage)
        with self.get("/static/preview.css") as response:
            self.assertEqual(response.status_code, 200)
            self.assertNotIn("power-lines.webp", response.text)
        for path in ("/login", "/register"):
            form = self.get(path).text
            self.assertIn("Smart Grid Threat Detection", form)
            self.assertIn("/static/app.css", form)
            self.assertIn('class="auth-page"', form)
        with self.get("/static/app.css") as response:
            self.assertIn("power-lines.webp", response.text)
        for path in ("/static/power-lines.webp", "/static/gridshield-overview.webp"):
            with self.get(path) as response:
                self.assertEqual(response.mimetype, "image/webp")
                self.assertEqual(response.status_code, 200)
        self.register()
        project = self.get("/project").text
        for phrase in ("Base Paper", "doi.org", "Li and colleagues", "98.66%", "97.73%", "GloVe"):
            self.assertNotIn(phrase.casefold(), project.casefold())
        for phrase in ("gridshield-overview.webp", "Command review", "Change Password"):
            self.assertIn(phrase, project)

    def test_preset_and_prediction_review(self):
        def cases_url():
            return re.search(r'href="(/performance/[^"/]+/cases)"', self.get("/performance").text)[1]
        self.register()
        other = self.app.test_client()
        self.register(other, email=secrets.token_hex(12) + "@example.com")
        self.assertIn("3600 matching rows", self.get(cases_url()).text)
        response = self.post("/performance", action="compare_3600")
        self.assertEqual(response.location, "/performance#result")
        page = self.get("/performance").text
        for text in ("Your saved result", "0 / 3600", "Same-data system comparison",
                     "Published reference comparison", "Hybrid versus Rules-only differences",
                     ">235<", ">61<", ">2751<", ">2127<", "100.00%"):
            self.assertIn(text, page)
        route = cases_url()
        self.assertEqual(self.get(route, other).status_code, 409)
        self.assertEqual(self.get(route, self.app.test_client()).location, "/login")
        subset = route + "?actual=normal&predicted=normal"
        first = self.get(subset).text
        for phrase in ("1200 matching rows", "Rows 1–20 of 1200", "Equipment and intent", ">Next<"):
            self.assertIn(phrase, first)
        self.assertIn("Rows 21–40 of 1200", self.get(subset + "&page=2").text)
        self.assertEqual(self.get(subset + "&page=61").status_code, 404)
        self.assertEqual(self.get(route + "?actual=unknown").status_code, 400)
        self.assertIn("0 matching rows", self.get(route + "?errors=1").text)
        self.assertEqual(self.post("/performance", backend="lexical", evaluation_source="fresh").status_code, 303)
        page = self.get("/performance").text
        self.assertIn("11 / 1856", page)
        self.assertIn('class="error"', page)
        self.assertIn("11 matching rows", self.get(cases_url() + "?errors=1").text)
        self.assertEqual(self.get(route).status_code, 409)
