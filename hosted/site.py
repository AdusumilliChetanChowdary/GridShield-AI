"""Private operator and independent visitor demos behind Render's TLS edge."""
import json
import os
import re
import secrets
import sqlite3
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

from flask import abort, flash, g, redirect, render_template, request, session, url_for
from jinja2 import FileSystemLoader, ChoiceLoader
from waitress import create_server

from .demos import DEMO_PASSWORD, DemoStore


def credentials():
    # Keep the existing private Render setting across upgrades and restarts.
    password = os.environ.pop("GRIDSHIELD_ACCESS_KEY", "")
    os.environ.pop("GRIDSHIELD_TOTP_SECRET", None)  # Discard legacy configuration.
    host = os.getenv("RENDER_EXTERNAL_HOSTNAME", "").lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,61}[a-z0-9]\.onrender\.com", host):
        raise RuntimeError("Set the exact onrender.com host. Refusing generic hosts.")
    if len(password.strip()) < 15 or len(password) > 128 or not password.isprintable():
        raise RuntimeError("Set a private password of 15 to 128 characters in GRIDSHIELD_ACCESS_KEY.")
    return host, password


def create_preview():
    if any(n in sys.modules for n in ("app","src.database","src.config")):
        raise RuntimeError("Run the preview as a new process.")
    host, password = credentials()
    os.umask(0o077)
    work=TemporaryDirectory(prefix="gridshield-web-")
    os.environ.pop("GRIDSHIELD_ADMIN_PASSWORD",None)
    os.environ.update(GRIDSHIELD_DB=str(Path(work.name)/"preview.db"),
                      APP_SECRET_KEY=secrets.token_urlsafe(48), GRIDSHIELD_HTTPS="1",
                      GRIDSHIELD_BACKEND="minilm", HF_HUB_OFFLINE="1")
    import app as core
    from src import database
    from src.auth import hash_password
    from src.grid_simulation import SimulationSettings, network_observations
    from src.rules import GridState
    from .encoder import load_compact
    app=core.app
    app.extensions["workdir"]=work
    database.initialize()
    database.set_admin_password(password)
    del password
    if database.first_sign_in_pending():
        raise RuntimeError("Preview cannot run with a starter password.")
    # No local provisioning path, interactive model fallback or on-demand batch jobs.
    core.PROJECT_FILES.clear()
    core._detector=load_compact()
    if core._detector.evaluate("Start charging the battery",GridState()).intent!="start_charge":
        raise RuntimeError("Model readiness check failed.")
    ac=network_observations(GridState(),SimulationSettings())
    if not ac["converged"] or round(ac["bus_voltage_pu"][2],4)!=.9802:
        raise RuntimeError("AC readiness check failed.")
    app.config.update(DEBUG=False,TESTING=False,TRUSTED_HOSTS=[host],
                      SESSION_COOKIE_NAME="__Host-gridshield",SESSION_COOKIE_SECURE=True,
                      SESSION_COOKIE_HTTPONLY=True,SESSION_COOKIE_SAMESITE="Strict",
                      SESSION_COOKIE_PATH="/",SESSION_COOKIE_DOMAIN=None,
                      SESSION_REFRESH_EACH_REQUEST=False,PERMANENT_SESSION_LIFETIME=timedelta(minutes=20),
                      MAX_CONTENT_LENGTH=65536,MAX_FORM_MEMORY_SIZE=65536,MAX_FORM_PARTS=64)
    app.jinja_loader=ChoiceLoader([FileSystemLoader(Path(__file__).parent / "pages"),app.jinja_loader])
    # The published password only provisions empty demo databases. It is never
    # checked against, written to, or substituted for the private account.
    starter_hash = hash_password(DEMO_PASSWORD)
    demos = DemoStore(work.name, lifetime=app.permanent_session_lifetime.total_seconds())
    app.extensions["demos"] = demos
    # Serialize session version updates and password changes.
    lock=Lock()
    public={"login","root","static","ready"}
    hidden={"first_password","project_material","approved_abstract"}
    def guard():
        if not request.is_secure or request.host.lower() not in (host,host+":443"):
            abort(400)
        if request.endpoint in hidden:
            abort(404)

        g.grid_db = database.DB_PATH
        key = session.get("demo_id")
        visitor = session.get("user", {}).get("role") == "demo"
        if key:
            if demos.resume(key) is None or (session.get("user") and not visitor):
                session.clear()
                return redirect(url_for("login"), code=303)
        elif visitor:
            session.clear()
            return redirect(url_for("login"), code=303)
        if request.method=="POST":
            if request.headers.get("Origin") != "https://"+host:
                abort(403)
            if request.endpoint in {"project","performance"}:
                abort(405)
            if request.mimetype!="application/x-www-form-urlencoded":
                abort(415)
            if request.endpoint=="simulation" and request.form.get("action") in {"custom_profile","commit_profile"}:
                try:
                    steps=json.loads(request.form.get("profile_json",""))
                except (ValueError, RecursionError):
                    abort(400)
                if not isinstance(steps,list) or not 1 <= len(steps) <= 12:
                    abort(400, "Online profiles must contain 1 to 12 steps.")
        if request.endpoint not in public and request.endpoint and not session.get("user"):
            return redirect(url_for("login"),code=303)
    app.before_request_funcs[None].insert(0,guard)
    @app.teardown_request
    def release_demo(error):
        demos.release()

    @app.errorhandler(400)
    def bad_request(error):
        if request.endpoint == "login" and error.description.startswith("Form token missing"):
            return login_page("The sign-in page expired. Please sign in again.", 400)
        return error

    @app.errorhandler(sqlite3.OperationalError)
    def storage_error(error):
        if g.get("demo") and getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL:
            return "Demo storage is full. Export your results and start a new demo.", 507
        app.logger.error("Simulator storage error", exc_info=error)
        return "Simulator storage is unavailable. Please try again.", 503

    @app.after_request
    def private_headers(response):
        # Keep the demo cookie in sync with navigation, without extending the
        # private operator session or refreshing sessions for automatic polling.
        if (g.get("demo") and session.get("demo_id") and response.status_code == 200
                and response.mimetype == "text/html" and request.endpoint != "static"):
            session.modified = True
        response.headers["Strict-Transport-Security"]="max-age=31536000"
        response.headers["Permissions-Policy"]="camera=(), microphone=(), geolocation=(), payment=()"
        response.headers["Cross-Origin-Opener-Policy"]="same-origin"
        response.headers["Cross-Origin-Resource-Policy"]="same-origin"
        response.headers["X-Robots-Tag"]="noindex, nofollow"
        return response

    @app.get("/healthz")
    def ready():
        return {"status":"ok"}

    def retire():
        with database.connection(account=True) as con:
            con.execute("UPDATE users SET session_version=session_version+1 WHERE username='admin'")

    def login_page(error=None, status=200):
        return render_template("login.html", starter_password=DEMO_PASSWORD,
                               returning=bool(g.get("demo")), error=error), status

    def login():
        if session.get("user"):
            return redirect(url_for("dashboard"))
        if request.method == "GET":
            return login_page()

        password = request.form.get("password", "")
        username = request.form.get("username", "").strip()
        if username == "admin" and password == DEMO_PASSWORD:
            # Even a returning visitor starts empty with the public credentials.
            # This path cannot unlock saved activity or reset anyone's password.
            demos.release()
            workspace = demos.start()
            if workspace is None:
                return login_page("All demo sessions are busy. Please try again shortly.", 503)
            try:
                user = database.initialize_demo(starter_hash)
            except Exception:
                demos.release(discard=True)
                raise
            core.start_session(user)
            session["demo_id"] = workspace.key
            return redirect(url_for("dashboard"), code=303)

        # The selected workspace has its own login budget and account.
        demo = g.get("demo")
        budget = "demo" if demo else "owner"
        if not database.reserve_login(budget):
            page, status = login_page("Please wait one minute before trying again.", 429)
            return page, status, {"Retry-After": "60"}
        with lock:
            user = database.authenticate("admin", password) if len(password) <= 128 else None
            expected_role = "demo" if demo else "admin"
            if user and username == "admin" and user["role"] == expected_role and not user["must_change"]:
                retire()
                user["version"] += 1
                database.clear_logins(budget)
                core.start_session(user)
                if demo:
                    session["demo_id"] = demo.key
                return redirect(url_for("dashboard"), code=303)
        return login_page("Incorrect username or password. Try again.", 401)

    @app.route("/demo/password", methods=["GET", "POST"])
    @core.login_required
    def demo_password():
        demo = g.get("demo")
        if not demo or session["user"]["role"] != "demo":
            abort(404)
        error = None
        if request.method == "POST":
            current = request.form.get("old_password", "")
            new = request.form.get("new_password", "")
            if new != request.form.get("confirm_password"):
                error = "The two new passwords must match."
            elif new.strip() == DEMO_PASSWORD:
                error = "Choose a password different from the shared demo password."
            elif not database.reserve_login("change"):
                return render_template("demo_password.html", error="Please wait a minute and try again."), 429
            else:
                with lock:
                    try:
                        if (len(current) <= 128 and database.valid_session(session["user"])
                                and database.change_password("admin", current, new)):
                            demo.personalized = True
                            session["user"] = dict(session["user"], version=session["user"]["version"] + 1)
                            session.pop("csrf_token", None)
                            database.clear_logins("change")
                            flash("Demo password saved for this browser until the demo expires.", "success")
                            return redirect(url_for("dashboard"), code=303)
                        error = "Check your current password."
                    except ValueError as problem:
                        error = str(problem)
        return render_template("demo_password.html", error=error)

    def logout():
        keep = None
        demo = g.get("demo")
        if session.get("user"):
            with lock:
                if database.valid_session(session["user"]):
                    retire()
                    if demo and demo.personalized:
                        keep = demo.key
        session.clear()
        if keep:
            session.permanent = True
            session["demo_id"] = keep
        elif demo and not demo.personalized:
            demos.release(discard=True)
        return redirect(url_for("login"), code=303)

    @core.login_required
    def performance():
        return render_template("preview_scores.html")

    @core.login_required
    def project():
        return render_template("preview_info.html")

    def home():
        return redirect(url_for("dashboard")) if session.get("user") else render_template("landing.html")

    app.view_functions.update(root=home,login=login,logout=logout,project=project,performance=performance)
    return app


def main():
    # Render terminates TLS and redirects incoming HTTP. Never run this binding on a raw public host.
    if os.environ.get("RENDER")!="true":
        raise SystemExit("Use the local launcher for an offline demo. This entry point requires Render.")
    port=int(os.getenv("PORT","10000"))
    if not 1<=port<=65535:
        raise SystemExit("Invalid bound port.")
    web=create_preview()
    srv=create_server(web,host="0.0.0.0",port=port,threads=2,url_scheme="https",
                      clear_untrusted_proxy_headers=True,expose_tracebacks=False,
                      max_request_body_size=65536,max_request_header_size=16384,
                      channel_timeout=30,connection_limit=60,ident="GridShield")
    print("GridShield preview ready. Model and default AC calculation passed.",flush=True)
    try:
        srv.run()
    finally:
        srv.close()
        web.extensions["workdir"].cleanup()


if __name__=="__main__":
    main()
