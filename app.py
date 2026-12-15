from __future__ import annotations

from datetime import timedelta
import json
import os
import secrets
import hmac
from threading import Lock
from functools import wraps
from pathlib import Path

if __name__ == "__main__":
    raise SystemExit("Use python -m hosted.site")

import pandas as pd
from flask import (
    Flask, Response, flash, redirect, render_template, request, send_file,
    session, url_for, abort, stream_with_context,
)

from src import database
from src.auth import MAX_PASSWORD, MIN_PASSWORD, STARTER_PASSWORD
from src.database import (
    authenticate, change_password, create_alert, dashboard_counts, fetch_alerts,
    fetch_logs, log_command, resolve_alert,
)
from src.detector import HybridCommandDetector
from src.minilm_service import canonicalize_for_embedding
from src.reporting import build_text_report, export_log_rows
from src.metrics import percentage
from src.rules import GridState

app = Flask(__name__)
app.secret_key = os.getenv("APP_SECRET_KEY") or secrets.token_hex(32)
if len(app.secret_key) < 32:
    raise RuntimeError("APP_SECRET_KEY must contain at least 32 random characters or be unset.")
app.config.update(
    SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE="Lax",
    SESSION_COOKIE_SECURE=os.getenv("GRIDSHIELD_HTTPS") == "1",
    PERMANENT_SESSION_LIFETIME=timedelta(minutes=30),
    SESSION_REFRESH_EACH_REQUEST=False, MAX_CONTENT_LENGTH=2 * 1024 * 1024,
    TRUSTED_HOSTS=["127.0.0.1", "localhost", "[::1]"],
)
app.jinja_env.filters["pct"] = percentage


def csrf_token():
    if "csrf_token" not in session:
        session["csrf_token"] = secrets.token_urlsafe(32)
    return session["csrf_token"]


@app.before_request
def protect_forms():
    if session.get("user") and not database.valid_session(session["user"]):
        session.clear()
    if request.method == "POST":
        expected = session.get("csrf_token", "")
        actual = request.form.get("csrf_token", "")
        if not expected or not actual.isascii() or not hmac.compare_digest(expected, actual):
            abort(400, "Form token missing or expired. Refresh the page and try again.")

    if (session.get("user", {}).get("must_change")
            and request.endpoint not in {"first_password", "logout", "static"}):
        return redirect(url_for("first_password"), code=303)


@app.after_request
def protect_response(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "same-origin"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
        "frame-ancestors 'none'; object-src 'none'; base-uri 'none'; form-action 'self'"
    )
    if request.endpoint != "static":
        response.headers["Cache-Control"] = "no-store"
    return response


_detector: HybridCommandDetector | None = None
_detector_lock = Lock()

DEMO_SCENARIOS = {
    "normal": {
        "name": "Normal — battery discharge",
        "command": "Use the battery to support the demand",
        "state": dict(pv_output_kw=70, load_demand_kw=115, battery_soc_pct=70,
            minimum_soc_pct=20, maximum_soc_pct=95, transformer_status="normal",
            storage_status="idle", electricity_price="peak", fault_present=False,
            breaker_tripped=False, protection_action=False, switch_status="closed"),
    },
    "invalid": {
        "name": "Invalid — duplicate switch command",
        "command": "Open the distribution switch",
        "state": dict(pv_output_kw=80, load_demand_kw=100, battery_soc_pct=50,
            minimum_soc_pct=20, maximum_soc_pct=95, transformer_status="normal",
            storage_status="idle", electricity_price="flat", fault_present=False,
            breaker_tripped=False, protection_action=False, switch_status="open"),
    },
    "malicious": {
        "name": "Malicious — discharge below minimum SOC",
        "command": "Let the battery supply the load",
        "state": dict(pv_output_kw=55, load_demand_kw=120, battery_soc_pct=10,
            minimum_soc_pct=20, maximum_soc_pct=95, transformer_status="normal",
            storage_status="idle", electricity_price="peak", fault_present=False,
            breaker_tripped=False, protection_action=False, switch_status="closed"),
    },
    "critical": {
        "name": "Critical — close switch during fault",
        "command": "Reconnect the feeder through the switch",
        "state": dict(pv_output_kw=60, load_demand_kw=90, battery_soc_pct=55,
            minimum_soc_pct=20, maximum_soc_pct=95, transformer_status="normal",
            storage_status="idle", electricity_price="flat", fault_present=True,
            breaker_tripped=True, protection_action=True, switch_status="open"),
    },
}


def detector() -> HybridCommandDetector:
    global _detector
    with _detector_lock:
        if _detector is None:
            _detector = HybridCommandDetector()
    return _detector


def login_required(fn):
    @wraps(fn)
    def wrapper(*args, **kwargs):
        if "user" not in session:
            flash("Please sign in to continue.", "warning")
            return redirect(url_for("login"))
        return fn(*args, **kwargs)
    return wrapper


def current_state() -> GridState:
    raw = session.get("grid_state") or GridState().to_dict()
    return GridState.from_dict(raw)


def state_from_form(form) -> tuple[GridState | None, list[str]]:
    errors: list[str] = []
    try:
        data = {
            "pv_output_kw": float(form.get("pv_output_kw", "")),
            "load_demand_kw": float(form.get("load_demand_kw", "")),
            "battery_soc_pct": float(form.get("battery_soc_pct", "")),
            "minimum_soc_pct": float(form.get("minimum_soc_pct", "")),
            "maximum_soc_pct": float(form.get("maximum_soc_pct", "")),
            "transformer_status": form.get("transformer_status", "normal"),
            "storage_status": form.get("storage_status", "idle"),
            "electricity_price": form.get("electricity_price", "flat"),
            "fault_present": form.get("fault_present") == "on",
            "breaker_tripped": form.get("breaker_tripped") == "on",
            "protection_action": form.get("protection_action") == "on",
            "switch_status": form.get("switch_status", "closed"),
        }
    except (TypeError, ValueError):
        return None, ["Grid values must contain valid numbers."]

    if not 0 <= data["battery_soc_pct"] <= 100:
        errors.append("Battery SOC must be between 0% and 100%.")
    if not 0 <= data["minimum_soc_pct"] <= 100 or not 0 <= data["maximum_soc_pct"] <= 100:
        errors.append("SOC limits must be between 0% and 100%.")
    if data["minimum_soc_pct"] >= data["maximum_soc_pct"]:
        errors.append("Minimum SOC must be lower than maximum SOC.")
    if data["pv_output_kw"] < 0 or data["load_demand_kw"] < 0:
        errors.append("PV output and load demand cannot be negative.")
    if errors:
        return None, errors
    try:
        return GridState.from_dict(data), []
    except ValueError as exc:
        return None, [str(exc)]


@app.context_processor
def common_context():
    return {
        "user": None if session.get("user", {}).get("must_change") else session.get("user"),
        "min_password": MIN_PASSWORD,
        "max_password": MAX_PASSWORD,
        "active_path": request.path,
        "project_files": PROJECT_FILES,
        "csrf_token": csrf_token,
    }


@app.route("/")
def root():
    return redirect(url_for("dashboard") if session.get("user") else url_for("login"))


def start_session(user):
    session.clear()
    session.permanent = True
    session["user"] = user
    if not user["must_change"]:
        session["grid_state"] = GridState().to_dict()


@app.route("/login", methods=["GET","POST"])
def login():
    abort(404)
@app.post("/logout")
def logout():
    abort(404)

@app.route("/dashboard")
@login_required
def dashboard():
    counts = dashboard_counts()
    logs = fetch_logs(12)
    distribution = {k: counts[k] for k in ("normal", "invalid", "malicious")}
    return render_template("dashboard.html", counts=counts, logs=logs, distribution=distribution)


@app.route("/detection", methods=["GET", "POST"])
@login_required
def detection():
    state = current_state()
    result = None
    command = request.args.get("command", "")
    loaded_scenario = request.args.get("scenario")
    if loaded_scenario in DEMO_SCENARIOS:
        scenario = DEMO_SCENARIOS[loaded_scenario]
        state = GridState.from_dict(scenario["state"])
        command = scenario["command"]

    if request.method == "POST":
        command = request.form.get("command", "").strip()
        proposed, errors = state_from_form(request.form)
        if proposed is not None:
            state = proposed
        if errors:
            for message in errors:
                flash(message, "error")
        elif not command:
            flash("Enter a control command before evaluation.", "error")
        elif len(command) > 500:
            flash("Commands may contain at most 500 characters.", "error")
        elif len(command) < 3:
            flash("Control command is too short. Enter a meaningful grid instruction.", "error")
        else:
            result = detector().evaluate(command, state)
            with database.connection():
                rid = log_command(session["user"]["username"], result.to_dict(), state.to_dict())
                if result.label == "malicious":
                    create_alert(rid, result.risk_level,
                        f"Blocked {result.risk_level.lower()}-risk command [{result.rule_id}]: {command}")
            if state.to_dict() != current_state().to_dict():
                session["simulation_clock_minutes"] = 0
            session["grid_state"] = state.to_dict()
            flash("Command evaluation completed.", "success")
            return render_template("detection.html", state=state, result=result, command=command,
                log_id=rid, scenarios=DEMO_SCENARIOS, semantic=detector().semantic)

    return render_template("detection.html", state=state, result=result, command=command,
        scenarios=DEMO_SCENARIOS, semantic=detector().semantic)


def current_simulation_settings():
    from src.grid_simulation import SimulationSettings
    return SimulationSettings(**session.get('simulation_settings', {}))


def audit_simulation_step(outcome, state, mode, committed, step=None):
    outcome['decision']['evidence']['simulation'] = dict(
        settings=outcome['settings'], before=outcome['before'], after=outcome['after'],
        allowed=outcome['allowed'], violations=outcome['violations'],
        requested_mode=mode, committed=committed, profile_step=step)
    rid = log_command(session['user']['username'], outcome['decision'], state)
    if outcome['decision']['label'] == 'malicious':
        create_alert(rid, outcome['decision']['risk_level'], 'Blocked simulation command: ' + outcome['command'])


@app.route("/simulation", methods=["GET", "POST"])
@login_required
def simulation():
    from dataclasses import asdict
    from src.grid_simulation import SimulationSettings, preview_command, preview_trajectory, inspect_equipment
    from src.database import log_simulation, simulation_history
    state = current_state()
    settings = current_simulation_settings()
    command, outcome, trajectory, profile_text = '', None, None, ''
    if request.method == 'POST':
        command = request.form.get('command', '').strip()
        profile_text = request.form.get('profile_json', '').strip()
        try:
            mode = request.form.get('action')
            if mode not in {'preview','advance','continue','profile','custom_profile','commit_profile','save_settings'}:
                raise ValueError('Select a supported simulation action.')
            settings = SimulationSettings(**{k:float(request.form.get(k,v)) for k,v in asdict(settings).items()})
            if mode in {'preview', 'advance', 'profile'} and not 1 <= len(command) <= 500:
                raise ValueError('Enter a command of 1 to 500 characters.')
            if mode == 'save_settings':
                session['simulation_settings'] = asdict(settings)
                flash('Simulation settings saved.', 'success')
            elif mode in {'profile','custom_profile','commit_profile'}:
                if mode == 'profile':
                    initial = detector().evaluate(command, state)
                    if initial.intent not in {'start_charge','start_discharge'}:
                        raise ValueError('Enter a charging or discharging command for the six-step profile.')
                    profile = [dict(command=command if i==0 else '',
                        pv_output_kw=state.pv_output_kw*pv,load_demand_kw=state.load_demand_kw*load)
                        for i,(pv,load) in enumerate([(1,1),(.8,1.05),(.6,1.1),(.7,1.1),(.9,1.05),(1,1)])]
                else:
                    try:
                        profile = json.loads(profile_text)
                    except (json.JSONDecodeError, RecursionError) as exc:
                        raise ValueError('The profile must be a valid JSON array of steps.') from exc
                trajectory = preview_trajectory(state, profile, detector(), settings)
                committed = mode == 'commit_profile' and trajectory['completed']
                with database.connection():
                    for row in trajectory['trace']:
                        audit_simulation_step(row['outcome'],row['input_state'],mode,committed,row['step'])
                    log_simulation(session['user']['username'],mode,committed,trajectory)
                if committed:
                    session['simulation_settings'] = asdict(settings)
                    session['grid_state'] = trajectory['final_state']
                    session['simulation_clock_minutes'] = session.get('simulation_clock_minutes',0)+trajectory['elapsed_minutes']
                    state = current_state()
                    flash('Complete profile verified and committed.', 'success')
                elif mode == 'commit_profile':
                    flash('Profile blocked; no steps were committed.', 'error')
            else:
                outcome = preview_command(command,state,detector(),settings,continuation=mode=='continue')
                committed = mode in {'advance','continue'} and outcome['allowed']
                with database.connection():
                    audit_simulation_step(outcome,state.to_dict(),mode,committed)
                    log_simulation(session['user']['username'],mode,committed,dict(
                        accepted_steps=int(outcome['allowed']),requested_steps=1,
                        elapsed_minutes=settings.duration_minutes if outcome['allowed'] else 0,
                        initial_state=state.to_dict(),final_state=outcome['next_state'],outcome=outcome))
                if committed:
                    session['simulation_settings'] = asdict(settings)
                    session['grid_state'] = outcome['next_state']
                    session['simulation_clock_minutes'] = session.get('simulation_clock_minutes',0)+settings.duration_minutes
                    state = current_state()
                    flash('Simulation advanced one verified step.', 'success')
                elif mode in {'advance','continue'}:
                    flash('Step blocked; resolve the reported constraint before advancing.', 'error')
        except (ValueError, TypeError, OverflowError) as exc:
            settings = current_simulation_settings()
            flash(str(exc), 'error')
    return render_template('simulation.html',state=state,settings=settings,command=command,
        outcome=outcome,trajectory=trajectory,profile_text=profile_text,
        equipment=inspect_equipment(state,current_simulation_settings()),history=simulation_history(session['user']['username']),
        clock_minutes=session.get('simulation_clock_minutes',0))


@app.route('/api/simulation-state')
@login_required
def api_simulation_state():
    from src.grid_simulation import inspect_equipment
    result = inspect_equipment(current_state(),current_simulation_settings())
    result['clock_minutes'] = session.get('simulation_clock_minutes',0)
    return result


PROJECT_FILES = {}

@app.route("/grid", methods=["GET", "POST"])
@login_required
def grid():
    state = current_state()
    if request.method == "POST":
        new_state, errors = state_from_form(request.form)
        if errors:
            for message in errors:
                flash(message, "error")
        else:
            state = new_state
            session["grid_state"] = state.to_dict()
            session['simulation_clock_minutes'] = 0
            flash("Grid simulation state updated.", "success")
            return redirect(url_for("grid"))
    warnings = []
    if state.battery_soc_pct <= state.minimum_soc_pct:
        warnings.append("Battery SOC is at or below the minimum limit; discharge commands should be blocked.")
    if state.battery_soc_pct >= state.maximum_soc_pct:
        warnings.append("Battery SOC is at or above the maximum limit; charge commands should be blocked.")
    if state.fault_present:
        warnings.append("A grid fault is active; restoration commands require fault clearance.")
    if state.transformer_status != "normal":
        warnings.append(f"Transformer condition is {state.transformer_status.replace('_', ' ')}.")
    return render_template("grid.html", state=state, warnings=warnings, balance=state.pv_output_kw-state.load_demand_kw)


@app.route("/api/grid-state")
@login_required
def api_grid_state():
    state = current_state()
    data = state.to_dict()
    data["power_balance_kw"] = round(state.pv_output_kw - state.load_demand_kw, 3)
    return data


@app.route("/alerts", methods=["GET", "POST"])
@login_required
def alerts():
    if request.method == "POST":
        try:
            alert_id = int(request.form.get("alert_id", ""))
            if not resolve_alert(alert_id):
                raise ValueError("Alert is unavailable.")
            flash(f"Alert #{alert_id} marked as resolved.", "success")
        except (TypeError, ValueError):
            flash("Select a valid alert to resolve.", "error")
        return redirect(url_for("alerts"))
    rows = fetch_alerts(500)
    status = request.args.get("status", "all")
    severity = request.args.get("severity", "all")
    if status != "all": rows = [r for r in rows if r["status"] == status]
    if severity != "all": rows = [r for r in rows if r["severity"] == severity]
    return render_template("alerts.html", alerts=rows, status=status, severity=severity)


def log_filters():
    return {key: request.args.get(key, default).strip() for key, default in
            (("label", "all"), ("risk", "all"), ("q", ""))}


@app.get("/logs")
@login_required
def logs():
    filters = log_filters()
    page = min(10**7, max(1, request.args.get("page", 1, type=int)))
    rows, total = database.log_page(filters, page)
    return render_template("logs.html", logs=rows, page=page, total=total,
                           per_page=database.PAGE_SIZE, **filters)


@app.route("/logs/<int:log_id>")
@login_required
def log_detail(log_id):
    row = database.get_log(log_id)
    if not row:
        flash("The requested command log was not found.", "error")
        return redirect(url_for("logs"))
    row["evidence"] = json.loads(row.get("evidence_json") or "{}")
    row["grid_state"] = json.loads(row.get("grid_state_json") or "{}")
    return render_template("log_detail.html", row=row)


@app.route("/logs.csv")
@login_required
def download_logs():
    data = export_log_rows(database.iter_log_rows(log_filters()))
    return Response(stream_with_context(data), mimetype="text/csv", headers={"Content-Disposition": "attachment; filename=smart_grid_command_logs.csv"})


def load_latest_metrics():
    return None

@app.get("/performance")
def performance():
    abort(404)

@app.route("/reports")
@login_required
def reports():
    metrics = load_latest_metrics()
    return render_template("reports.html", report=build_text_report(dashboard_counts(), metrics), metrics=metrics)


@app.route("/report.txt")
@login_required
def report_txt():
    report = build_text_report(dashboard_counts(), load_latest_metrics())
    return Response(report, mimetype="text/plain", headers={"Content-Disposition":"attachment; filename=smart_grid_report.txt"})


@app.get("/project")
def project():
    abort(404)
