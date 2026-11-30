from flask import Flask, render_template, jsonify, request
from market_engine import get_market_data, compute_synergy_signal, calibrate_formula_coefficients, _clean_symbol_for_display
import pandas as pd

app = Flask(__name__, template_folder=".")

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/stock_data", methods=["GET"])
def api_stock_data():
    symbol = request.args.get("symbol", "^TWII")
    interval = request.args.get("interval", "1d")
    period = request.args.get("period", "8y")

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
            records.append({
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
                "signal": bool(row["Is_VIX_Purple_Synergy"])
            })

        return jsonify({
            "status": "success",
            "title": disp_title,
            "clean_code": clean_code,
            "calibration": calibration_res,
            "data": records
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)