"""One-operator, private, memory-limited GridShield preview behind Render's TLS edge."""
import base64
import json
import os
import re
import secrets
import sys
import time
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import pyotp
from flask import abort, redirect, render_template, request, session, url_for
from jinja2 import FileSystemLoader, ChoiceLoader
from waitress import create_server


def credentials():
    access = os.environ.pop("GRIDSHIELD_ACCESS_KEY", "")
    seed = os.environ.pop("GRIDSHIELD_TOTP_SECRET", "")
    host = os.getenv("RENDER_EXTERNAL_HOSTNAME", "").lower()
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,61}[a-z0-9]\.onrender\.com", host):
        raise RuntimeError("Set the exact onrender.com host. Refusing generic hosts.")
    if (not re.fullmatch(r"[A-Za-z0-9_-]{24,100}",access) or len(set(access))<10
            or not re.fullmatch("[A-Z2-7]{32}",seed) or len(set(seed))<10 or seed == access):
        raise RuntimeError("Set two distinct private credentials in the Render environment.")
    base64.b32decode(seed)
    return host, access, pyotp.TOTP(seed)


def create_preview():
    if any(n in sys.modules for n in ("app","src.database","src.config")):
        raise RuntimeError("Run the preview as a new process.")
    host,access,otp=credentials()
    os.umask(0o077)
    work=TemporaryDirectory(prefix="gridshield-web-")
    os.environ.pop("GRIDSHIELD_ADMIN_PASSWORD",None)
    os.environ.update(GRIDSHIELD_DB=str(Path(work.name)/"preview.db"),
                      APP_SECRET_KEY=secrets.token_urlsafe(48), GRIDSHIELD_HTTPS="1",
                      GRIDSHIELD_BACKEND="minilm", HF_HUB_OFFLINE="1")
    import app as core
    from src import database
    from src.grid_simulation import SimulationSettings, network_observations
    from src.rules import GridState
    from .encoder import load_compact
    app=core.app
    app.extensions["workdir"]=work
    database.initialize()
    database.set_admin_password(access)
    del access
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
    # The service uses one ephemeral account. Every successful login retires old
    # sessions. Reject the time interval in which this process was created as well.
    last_step=int(time.time())//30
    lock=Lock()
    public={"login","root","static","ready"}
    hidden={"first_password","project_material","approved_abstract"}
    def guard():
        if not request.is_secure or request.host.lower() not in (host,host+":443"):
            abort(400)
        if request.endpoint in hidden:
            abort(404)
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
    @app.after_request
    def private_headers(response):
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

    def login():
        nonlocal last_step
        if session.get("user"):
            return redirect(url_for("dashboard"))
        if request.method=="GET":
            return render_template("login.html")
        # Global per-owner budget avoids relying on user-supplied forwarded addresses.
        if not database.reserve_login("owner"):
            return render_template("login.html",error="Please wait one minute before trying again."),429,{"Retry-After":"60"}
        password=request.form.get("password","")
        code=request.form.get("otp","").strip()
        username=request.form.get("username","").strip()
        user=database.authenticate("admin",password) if len(password)<=128 else None
        with lock:
            step=int(time.time())//30
            if (user and username=="admin" and not user["must_change"] and re.fullmatch("[0-9]{6}",code)
                    and step>last_step and otp.verify(code,for_time=step*30,valid_window=0)):
                last_step=step
                retire()
                user["version"]+=1
                database.clear_logins("owner")
                core.start_session(user)
                return redirect(url_for("dashboard"),code=303)
        return render_template("login.html",error="Check your credentials and try the next authenticator code."),401

    def logout():
        if session.get("user"):
            with lock:
                if database.valid_session(session["user"]):
                    retire()
        session.clear()
        return redirect(url_for("login"),code=303)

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
