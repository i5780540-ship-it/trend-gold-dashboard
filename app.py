import os
import uuid
from functools import wraps
from flask import Flask, render_template, jsonify, request, session, redirect, url_for
from market_engine import (
    DEFAULT_LOOKBACK_PERIOD,
    get_market_data,
    compute_synergy_signal,
    calibrate_formula_coefficients,
    _clean_symbol_for_display,
    record_visit,
    update_stay_duration,
    get_analytics_summary,
)
import pandas as pd

app = Flask(__name__, template_folder=".")
app.secret_key = os.environ.get("SECRET_KEY", "trend_gold_secret_key_2026")
ADMIN_PASSWORD = os.environ.get("ADMIN_PASSWORD", "admin123")


def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get("is_admin"):
            return redirect(url_for("admin_login"))
        return f(*args, **kwargs)

    return decorated_function


@app.before_request
def track_visitor():
    if request.path.startswith("/api/") or request.path.startswith("/admin"):
        return

    if "user_session_id" not in session:
        session["user_session_id"] = str(uuid.uuid4())
        ip = request.headers.get("X-Forwarded-For", request.remote_addr)
        if ip and "," in ip:
            ip = ip.split(",")[0].strip()
        user_agent = request.headers.get("User-Agent", "")
        referrer = request.referrer or "直接造訪"
        record_visit(session["user_session_id"], ip, user_agent, referrer)


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/ping", methods=["POST"])
def api_ping():
    data = request.json or {}
    duration = data.get("duration", 0)
    session_id = session.get("user_session_id")
    if session_id:
        update_stay_duration(session_id, duration)
    return jsonify({"status": "ok"})


@app.route("/api/stock_data", methods=["GET"])
def api_stock_data():
    symbol = request.args.get("symbol", "^TWII")
    interval = request.args.get("interval", "1d")
    period = DEFAULT_LOOKBACK_PERIOD

    try:
        df = get_market_data(symbol, interval=interval, period=period)
        df = compute_synergy_signal(df)
        calibration_res = calibrate_formula_coefficients(df)

        disp_title = df.attrs.get("disp_title", symbol)
        clean_code = df.attrs.get("clean_code", _clean_symbol_for_display(symbol))

        dates = [ts.strftime("%Y-%m-%d") for ts in df.index]
        records = []

        for i in range(len(df)):
            row = df.iloc[i]
            records.append(
                {
                    "date": dates[i],
                    "close": round(float(row["Close"]), 2),
                    "open": round(float(row["Open"]), 2),
                    "high": round(float(row["High"]), 2),
                    "low": round(float(row["Low"]), 2),
                    "ma5": round(float(row["MA5"]), 2) if pd.notna(row["MA5"]) else None,
                    "ma20": round(float(row["MA20"]), 2) if pd.notna(row["MA20"]) else None,
                    "k": round(float(row["K"]), 1),
                    "d": round(float(row["D"]), 1),
                    "vix": round(float(row["VIX"]), 1),
                    "signal": bool(row["Is_VIX_Purple_Synergy"]),
                }
            )

        return jsonify(
            {
                "status": "success",
                "title": disp_title,
                "clean_code": clean_code,
                "window": "近1年",
                "calibration": calibration_res,
                "data": records,
            }
        )
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400


@app.route("/admin/login", methods=["GET", "POST"])
def admin_login():
    error = None
    if request.method == "POST":
        pwd = request.form.get("password")
        if pwd == ADMIN_PASSWORD:
            session["is_admin"] = True
            return redirect(url_for("admin_dashboard"))
        else:
            error = "密碼錯誤，請重新輸入"

    return f"""
    <!DOCTYPE html>
    <html lang="zh-TW">
    <head><title>管理員登入</title>
    <style>
        body {{ background:#0f172a; color:#fff; font-family:sans-serif; display:flex; justify-content:center; align-items:center; height:100vh; margin:0; }}
        .card {{ background:#1e293b; padding:30px; border-radius:10px; box-shadow:0 4px 6px rgba(0,0,0,0.3); text-align:center; width:300px; }}
        input {{ width:90%; padding:10px; margin:10px 0; border-radius:5px; border:1px solid #475569; background:#0f172a; color:#fff; }}
        button {{ width:97%; padding:10px; background:#0284c7; border:none; color:#fff; font-weight:bold; border-radius:5px; cursor:pointer; }}
        .err {{ color:#f87171; font-size:14px; margin-top:10px; }}
    </style>
    </head>
    <body>
        <div class="card">
            <h2>看盤系統管理後台</h2>
            <form method="post">
                <input type="password" name="password" placeholder="請輸入管理密碼" required autofocus>
                <button type="submit">登入管理後台</button>
            </form>
            {"<div class='err'>" + error + "</div>" if error else ""}
        </div>
    </body>
    </html>
    """


@app.route("/admin/logout")
def admin_logout():
    session.pop("is_admin", None)
    return redirect(url_for("admin_login"))


@app.route("/admin")
@admin_required
def admin_dashboard():
    analytics = get_analytics_summary()

    top_ref_html = (
        "".join([f"<li>{r[0]}: <b>{r[1]}</b> 次</li>" for r in analytics["top_referrers"]]) or "<li>尚無紀錄</li>"
    )
    logs_html = (
        "".join(
            [
                f"<tr><td>{l[0]} {l[1]}</td><td>{l[2]}</td><td>{l[3]} 秒</td><td>{l[4]}</td></tr>"
                for l in analytics["recent_logs"]
            ]
        )
        or "<tr><td colspan='4'>尚無訪客紀錄</td></tr>"
    )

    return f"""
    <!DOCTYPE html>
    <html lang="zh-TW">
    <head>
        <title>訪客數據後台</title>
        <style>
            body {{ background-color: #0f172a; color: #f8fafc; font-family: sans-serif; padding: 20px; }}
            .header {{ display: flex; justify-content: space-between; align-items: center; border-bottom: 1px solid #334155; padding-bottom: 15px; }}
            .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 15px; margin: 20px 0; }}
            .card {{ background: #1e293b; padding: 20px; border-radius: 8px; border: 1px solid #334155; }}
            .card h3 {{ margin: 0 0 10px 0; color: #94a3b8; font-size: 14px; }}
            .card .num {{ font-size: 28px; font-weight: bold; color: #38bdf8; }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 10px; }}
            th, td {{ padding: 10px; border-bottom: 1px solid #334155; text-align: left; }}
            th {{ background: #1e293b; color: #94a3b8; }}
            a {{ color: #f87171; text-decoration: none; font-weight: bold; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h2>📊 看盤網站訪客分析儀表板</h2>
            <div><a href="/admin/logout">安全登出</a></div>
        </div>

        <div class="grid">
            <div class="card"><h3>今日總點擊 (PV)</h3><div class="num">{analytics['today_pv']}</div></div>
            <div class="card"><h3>今日獨立訪客 (UV)</h3><div class="num">{analytics['today_uv']}</div></div>
            <div class="card"><h3>累積總點擊 (PV)</h3><div class="num">{analytics['total_pv']}</div></div>
            <div class="card"><h3>累積獨立訪客 (UV)</h3><div class="num">{analytics['total_uv']}</div></div>
            <div class="card"><h3>平均停留時間</h3><div class="num">{analytics['avg_duration']} 秒</div></div>
        </div>

        <div class="card" style="margin-bottom: 20px;">
            <h3>🔗 熱門訪客來源 (Referrer Top 5)</h3>
            <ul>{top_ref_html}</ul>
        </div>

        <div class="card">
            <h3>🕒 最近 10 筆造訪明細</h3>
            <table>
                <thead>
                    <tr><th>時間</th><th>訪客 IP</th><th>停留時間</th><th>來源網址</th></tr>
                </thead>
                <tbody>
                    {logs_html}
                </tbody>
            </table>
        </div>
    </body>
    </html>
    """


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)