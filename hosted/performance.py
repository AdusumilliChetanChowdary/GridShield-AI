"""One atomic, downloadable result per temporary account workspace."""
import gzip
import hashlib
import json
import sqlite3

import pandas as pd
from flask import Response, abort, current_app, flash, redirect, render_template, request, url_for

from src import database
from . import benchmark

FILES = ("predictions", "hybrid_rules_disagreements", "paper_predictions")


def saved():
    with database.connection() as con:
        row = con.execute("SELECT * FROM last_result WHERE id=1").fetchone()
    if row is None:
        return json.loads(benchmark.EXAMPLE.read_bytes()), None
    return json.loads(row["metrics"]), row


def save(metrics, files):
    payload = json.dumps(metrics, allow_nan=False)
    with database.connection() as con:
        con.execute("""INSERT OR REPLACE INTO last_result
            (id, metrics, predictions, hybrid_rules_disagreements, paper_predictions)
            VALUES (1, ?, ?, ?, ?)""", (payload, *(files.get(k) for k in FILES)))


def download(run_id, name):
    metrics, row = saved()
    if run_id != metrics["run_id"]:
        abort(409, "There is a newer result. Refresh Model Performance to get its downloads.")
    if name not in FILES or name not in metrics["files"]:
        abort(404)
    compressed = row[name] if row else (benchmark.ROOT / f"example_{name}.csv.gz").read_bytes()
    data = gzip.decompress(compressed)
    if hashlib.sha256(data).hexdigest() != metrics["files"][name]:
        abort(503, "The file could not be verified. Run the evaluation again.")
    return Response(data, mimetype="text/csv",
                    headers={"Content-Disposition": f'attachment; filename="{name}.csv"'})


def page(detector):
    metrics, _ = saved()
    selection = {} if metrics.get("example") else metrics
    source, backend = selection.get("source", "fresh"), selection.get("backend", "minilm")
    ablations = bool(selection.get("ablations"))
    reference = bool(selection.get("paper_compatible_benchmarks"))
    ready = True
    status = 200
    if request.method == "POST":
        action = request.form.get("action", "evaluate")
        source = request.form.get("evaluation_source", "")
        backend = request.form.get("backend", "")
        ablations = "ablations" in request.form
        reference = "paper_reference" in request.form
        if (source not in benchmark.SOURCES or backend not in {"minilm", "lexical"}
                or action not in {"check_model", "evaluate"}):
            abort(400, "Select a listed dataset and system.")
        if not benchmark.RUN_LOCK.acquire(blocking=False):
            flash("Another evaluation is running. Please try again in a moment.", "warning")
            status = 429
        else:
            try:
                if action == "check_model":
                    benchmark.model_check(detector)
                    flash("MiniLM and the trained classifier passed the live check.", "success")
                else:
                    save(*benchmark.evaluate(detector, source, backend, ablations, reference))
                    return redirect(url_for("performance", _anchor="result"), code=303)
            except sqlite3.Error:
                raise
            except Exception:
                current_app.logger.exception("Evaluation or model check failed")
                ready = action != "check_model"
                status = 503
                flash("The check could not finish. Your previous result is still available.", "error")
            finally:
                benchmark.RUN_LOCK.release()
    spec = benchmark.SOURCES[source]
    labels = metrics["confusion_matrix_labels"]
    cm = pd.DataFrame(metrics["confusion_matrix"], index=labels, columns=labels)
    return render_template("performance.html", sources=benchmark.SOURCES, source=source,
                           backend=backend, ablations=ablations, paper_reference=reference,
                           model_ready=ready, dataset_rows=spec["rows"], unique_commands=spec["commands"],
                           unique_semantic_forms=spec["forms"], metrics=metrics, cm=cm), status
