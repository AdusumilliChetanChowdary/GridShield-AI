"""Registered accounts on Render or an explicitly selected loopback server."""
import json
import os
import re
import secrets
import sqlite3
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

from flask import abort, flash, g, redirect, render_template, request, session, url_for
from jinja2 import FileSystemLoader, ChoiceLoader
from waitress import create_server


def preview_host():
    for legacy in ("GRIDSHIELD_ACCESS_KEY", "GRIDSHIELD_TOTP_SECRET", "GRIDSHIELD_ADMIN_PASSWORD"):
        os.environ.pop(legacy, None)
    host = os.getenv("RENDER_EXTERNAL_HOSTNAME", "").lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,61}[a-z0-9]\.onrender\.com", host):
        raise RuntimeError("Set the exact onrender.com host. Refusing generic hosts.")
    return host


def create_preview(*, local_port=None, account_directory=None):
    # The CLI and offline tests may have imported shared path constants.
    # The Flask app and the activity database still have to be fresh.
    if "app" in sys.modules or "src.database" in sys.modules:
        raise RuntimeError("Run the preview as a new process.")
    local = local_port is not None
    if local:
        if os.environ.get("RENDER") == "true":
            raise RuntimeError("The local server cannot run on Render.")
        if not isinstance(local_port, int) or not 1024 <= local_port <= 65535:
            raise ValueError("Select a local port from 1024 to 65535.")
        host = "127.0.0.1"
        allowed_hosts = {f"{host}:{local_port}"}
        origin = "http://" + next(iter(allowed_hosts))
    else:
        host = preview_host()
        allowed_hosts = {host, host + ":443"}
        origin = "https://" + host
    os.umask(0o077)
    work=TemporaryDirectory(prefix="gridshield-web-")
    os.environ.update(APP_SECRET_KEY=secrets.token_urlsafe(48), GRIDSHIELD_HTTPS="0" if local else "1",
                      GRIDSHIELD_BACKEND="minilm", HF_HUB_OFFLINE="1")
    import app as core
    from .accounts import Accounts, AccountStoreError, Attempts, identity
    from .demos import Workspaces
    from . import performance as results
    from src.grid_simulation import SimulationSettings, network_observations
    from src.rules import GridState
    from .encoder import load_compact
    app=core.app
    app.extensions["workdir"]=work
    # A local launch never connects to a hosted account database.
    url = "" if local else os.environ.pop("GRIDSHIELD_DATABASE_URL", "").strip()
    store = work.name
    if local and account_directory is not None:
        account_directory = Path(account_directory)
        account_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        store = str(account_directory)
    if os.getenv("RENDER") == "true" and not url:
        raise RuntimeError("Set GRIDSHIELD_DATABASE_URL in Render before starting the service.")
    accounts = Accounts(store, url or None)
    if url:
        print("PostgreSQL accounts configured. Connections open on demand.", flush=True)
    attempts = Attempts()
    core._detector=load_compact()
    if core._detector.evaluate("Start charging the battery",GridState()).intent!="start_charge":
        raise RuntimeError("Model readiness check failed.")
    ac=network_observations(GridState(),SimulationSettings())
    if not ac["converged"] or round(ac["bus_voltage_pu"][2],4)!=.9802:
        raise RuntimeError("AC readiness check failed.")
    app.config.update(DEBUG=False,TESTING=False,TRUSTED_HOSTS=[host],
                      LOCAL_MODE=local, DISPOSABLE_ACCOUNTS=local and account_directory is None,
                      SESSION_COOKIE_NAME=f"gridshield-local-{local_port}" if local else "__Host-gridshield",
                      SESSION_COOKIE_SECURE=not local,
                      SESSION_COOKIE_HTTPONLY=True,SESSION_COOKIE_SAMESITE="Strict",
                      SESSION_COOKIE_PATH="/",SESSION_COOKIE_DOMAIN=None,
                      SESSION_REFRESH_EACH_REQUEST=False,PERMANENT_SESSION_LIFETIME=timedelta(minutes=20),
                      MAX_CONTENT_LENGTH=65536,MAX_FORM_MEMORY_SIZE=65536,MAX_FORM_PARTS=64)
    app.jinja_loader=ChoiceLoader([FileSystemLoader(Path(__file__).parent / "pages"),app.jinja_loader])
    workspaces = Workspaces(work.name, lifetime=app.permanent_session_lifetime.total_seconds())
    public = {"login", "register", "root", "static", "ready"}

    def guard():
        if request.host.lower() not in allowed_hosts or request.scheme != ("http" if local else "https"):
            abort(400)
        if local and request.remote_addr != "127.0.0.1":
            abort(400)
        if request.endpoint in {"static", "ready"} or not request.endpoint:
            return
        if session.get("user") and (
                not workspaces.bind(session["user"], session.get("ticket"))
                or not accounts.current(session["user"])):
            session.clear()
        if request.endpoint not in public and not session.get("user"):
            return redirect(url_for("login"), code=303)
        if request.method == "POST":
            if request.headers.get("Origin") != origin:
                abort(403)
            if request.mimetype!="application/x-www-form-urlencoded":
                abort(415)
            if request.endpoint=="simulation" and request.form.get("action") in {"custom_profile","commit_profile"}:
                try:
                    steps=json.loads(request.form.get("profile_json",""))
                except (ValueError, RecursionError):
                    abort(400)
                if not isinstance(steps,list) or not 1 <= len(steps) <= 12:
                    abort(400, "Online profiles must contain 1 to 12 steps.")

    app.before_request_funcs[None].insert(0, guard)

    @app.teardown_request
    def release_workspace(error):
        workspaces.release()

    @app.errorhandler(400)
    def bad_request(error):
        if request.endpoint in {"login", "register"} and error.description.startswith("Form token missing"):
            return login_page("This page expired. Please try again.", 400)
        return error

    @app.errorhandler(AccountStoreError)
    def account_storage_error(error):
        message = "Account storage is temporarily unavailable. Please try again in a minute."
        if request.endpoint in {"login", "register"}:
            page, status = login_page(message, 503)
            return page, status, {"Retry-After": "60"}
        return message, 503, {"Retry-After": "60"}

    @app.errorhandler(sqlite3.OperationalError)
    def storage_error(error):
        if getattr(error, "sqlite_errorcode", None) == sqlite3.SQLITE_FULL:
            return "Activity storage is full. Export your results and let the workspace expire.", 507
        return "Simulator storage is unavailable. Please try again.", 503

    @app.after_request
    def private_headers(response):
        if (g.get("workspace") and session.get("ticket") and response.status_code == 200
                and response.mimetype == "text/html"):
            workspaces.refresh(session["ticket"])
            session.modified = True
        if not local:
            response.headers["Strict-Transport-Security"]="max-age=31536000"
        response.headers["Permissions-Policy"]="camera=(), microphone=(), geolocation=(), payment=()"
        response.headers["Cross-Origin-Opener-Policy"]="same-origin"
        response.headers["Cross-Origin-Resource-Policy"]="same-origin"
        response.headers["X-Robots-Tag"]="noindex, nofollow"
        return response

    @app.get("/healthz")
    def ready():
        return {"status":"ok"}


    def login_page(error=None, status=200):
        return render_template("login.html", registering=request.endpoint == "register",
                               error=error), status

    def sign_in(user):
        token = workspaces.issue(user)
        if not token:
            return login_page("No workspace is available. Please try logging in again shortly.", 503)
        core.start_session(user)
        session["ticket"] = token
        return redirect(url_for("dashboard"), code=303)

    def login():
        if session.get("user"):
            return redirect(url_for("dashboard"))
        if request.method == "GET":
            return login_page()
        data = request.form
        registering = request.endpoint == "register"
        password = data.get("password", "")
        try:
            email = identity(data.get("email", ""))
            if registering and password != data.get("confirm_password"):
                raise ValueError("The passwords must match.")
            key = (request.endpoint, email)
            if not attempts.allow(key, session["csrf_token"]):
                page, status = login_page("Please wait one minute before trying again.", 429)
                return page, status, {"Retry-After": "60"}
            if registering:
                user = accounts.register(email, data.get("full_name", ""), password)
            else:
                user = accounts.login(email, password)
                if not user:
                    return login_page("Incorrect email or password. Try again.", 401)
        except ValueError as error:
            return login_page(str(error), 400)
        attempts.clear(key)
        return sign_in(user)

    app.add_url_rule("/register", "register", login, methods=["GET", "POST"])

    def logout():
        workspaces.revoke(session["ticket"])
        session.clear()
        return redirect(url_for("login"), code=303)

    @core.login_required
    def performance():
        return results.page(core.detector())

    @app.get("/performance/<run_id>/<name>.csv")
    @core.login_required
    def predictions(run_id, name):
        return results.download(run_id, name)

    @app.get("/performance/<run_id>/cases")
    @core.login_required
    def cases(run_id):
        return results.cases(run_id)

    @core.login_required
    def project():
        if request.method == "GET":
            return render_template("project.html")
        user = session["user"]
        key = ("change", user["account_id"])
        if not attempts.allow(key, session["csrf_token"]):
            return render_template("project.html", password_error="Please wait a minute and try again."), 429
        try:
            new = request.form.get("new_password", "")
            if new != request.form.get("confirm_password"):
                raise ValueError("The two new passwords must match.")
            updated = accounts.change(user, request.form.get("old_password", ""), new)
        except ValueError as error:
            return render_template("project.html", password_error=str(error)), 400
        attempts.clear(key)
        token = workspaces.issue(updated)
        if not token:
            session.clear()
            return redirect(url_for("login"), code=303)
        session["user"] = updated
        session["ticket"] = token
        session.pop("csrf_token", None)
        flash("Your password has been updated. Other sessions for this account have ended.", "success")
        return redirect(url_for("project", _anchor="password"), code=303)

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
