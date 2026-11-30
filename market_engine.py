import sqlite3
import datetime
import numpy as np
import pandas as pd
import yfinance as yf

DEFAULT_TARGET_SYMBOL = "^TWII"
DEFAULT_LOOKBACK_PERIOD = "1y"
DEFAULT_LOOKBACK_DAYS = 365

KNOWN_NAMES = {
    "^TWII": "加權指數",
    "0050.TW": "元大台灣50",
    "0050": "元大台灣50",
    "2330.TW": "台積電",
    "2330": "台積電",
    "2317.TW": "鴻海",
    "2317": "鴻海",
    "2454.TW": "聯發科",
    "2454": "聯發科",
    "0056.TW": "元大高股息",
    "0056": "元大高股息",
    "00878.TW": "國泰永續高股息",
    "00878": "國泰永續高股息",
    "00919.TW": "群益台灣精選高息",
    "00919": "群益台灣精選高息",
    "00715L.TW": "期街口布蘭特正2",
    "00715L": "期街口布蘭特正2",
    "NVDA": "輝達",
    "TSM": "台積電ADR",
    "AAPL": "蘋果",
    "MSFT": "微軟",
}

NAME_TO_SYMBOL = {
    "加權": "^TWII",
    "大盤": "^TWII",
    "台股": "^TWII",
    "加權指數": "^TWII",
    "台積電": "2330.TW",
    "鴻海": "2317.TW",
    "聯發科": "2454.TW",
    "台灣50": "0050.TW",
    "元大台灣50": "0050.TW",
    "輝達": "NVDA",
    "蘋果": "AAPL",
}

DB_FILE = "analytics.db"


def init_db():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS visitor_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            ip TEXT,
            user_agent TEXT,
            referrer TEXT,
            visit_date TEXT,
            visit_time TEXT,
            duration_seconds INTEGER DEFAULT 0
        )
        """
    )
    conn.commit()
    conn.close()


init_db()


def record_visit(session_id, ip, user_agent, referrer):
    now = datetime.datetime.now()
    visit_date = now.strftime("%Y-%m-%d")
    visit_time = now.strftime("%H:%M:%S")

    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        """
        INSERT INTO visitor_logs (session_id, ip, user_agent, referrer, visit_date, visit_time, duration_seconds)
        VALUES (?, ?, ?, ?, ?, ?, 0)
        """,
        (session_id, ip, user_agent, referrer, visit_date, visit_time),
    )
    conn.commit()
    conn.close()


def update_stay_duration(session_id, duration_seconds):
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()
    cursor.execute(
        """
        UPDATE visitor_logs
        SET duration_seconds = MAX(duration_seconds, ?)
        WHERE session_id = ?
        """,
        (int(duration_seconds), session_id),
    )
    conn.commit()
    conn.close()


def get_analytics_summary():
    conn = sqlite3.connect(DB_FILE)
    cursor = conn.cursor()

    cursor.execute("SELECT COUNT(*), COUNT(DISTINCT ip) FROM visitor_logs")
    total_pv, total_uv = cursor.fetchone()

    today_str = datetime.datetime.now().strftime("%Y-%m-%d")
    cursor.execute("SELECT COUNT(*), COUNT(DISTINCT ip) FROM visitor_logs WHERE visit_date = ?", (today_str,))
    today_pv, today_uv = cursor.fetchone()

    cursor.execute("SELECT AVG(duration_seconds) FROM visitor_logs WHERE duration_seconds > 0")
    avg_duration_row = cursor.fetchone()
    avg_duration = round(avg_duration_row[0] or 0, 1)

    cursor.execute(
        """
        SELECT referrer, COUNT(*) as cnt
        FROM visitor_logs
        WHERE referrer != '' AND referrer IS NOT NULL
        GROUP BY referrer ORDER BY cnt DESC LIMIT 5
        """
    )
    top_referrers = cursor.fetchall()

    cursor.execute(
        """
        SELECT visit_date, visit_time, ip, duration_seconds, referrer
        FROM visitor_logs
        ORDER BY id DESC LIMIT 10
        """
    )
    recent_logs = cursor.fetchall()

    conn.close()

    return {
        "total_pv": total_pv or 0,
        "total_uv": total_uv or 0,
        "today_pv": today_pv or 0,
        "today_uv": today_uv or 0,
        "avg_duration": avg_duration,
        "top_referrers": top_referrers,
        "recent_logs": recent_logs,
    }


def _extract_series(raw_df, col_name):
    if raw_df is None or raw_df.empty:
        return None
    if isinstance(raw_df.columns, pd.MultiIndex):
        raw_df.columns = raw_df.columns.get_level_values(0)
    if col_name not in raw_df.columns:
        return None
    s = raw_df[col_name]
    if isinstance(s, pd.DataFrame):
        s = s.iloc[:, 0]
    return s.astype(float)


def _clean_symbol_for_display(symbol):
    clean = symbol.strip().upper()
    for suff in (".TW", ".TWO"):
        if clean.endswith(suff):
            clean = clean[: -len(suff)]
    return clean


def _resolve_user_query(raw_query):
    q = raw_query.strip()
    if not q:
        return DEFAULT_TARGET_SYMBOL
    if q in NAME_TO_SYMBOL:
        return NAME_TO_SYMBOL[q]
    q_upper = q.upper()
    if q_upper in NAME_TO_SYMBOL:
        return NAME_TO_SYMBOL[q_upper]
    return q_upper


def _fetch_stock_name(symbol_or_ticker, default_code):
    if default_code in KNOWN_NAMES:
        return KNOWN_NAMES[default_code]
    if symbol_or_ticker in KNOWN_NAMES:
        return KNOWN_NAMES[symbol_or_ticker]
    try:
        t_info = yf.Ticker(symbol_or_ticker).info
        name = t_info.get("shortName") or t_info.get("longName")
        if name:
            return name.replace("TAIWAN SEMICONDUCTOR MANUFACTURING", "台積電")
    except Exception:
        pass
    return ""


def _get_live_quote_bar(t_obj, now_local):
    today_norm = now_local.tz_localize(None).normalize()
    try:
        fi = getattr(t_obj, "fast_info", None)
        last_price, day_open, day_high, day_low, day_vol = None, None, None, None, 0.0
        if fi is not None:
            last_price = fi.get("lastPrice") or fi.get("last_price") or fi.get("regularMarketPrice")
            day_open = fi.get("open") or fi.get("regularMarketOpen")
            day_high = fi.get("dayHigh") or fi.get("day_high") or fi.get("regularMarketDayHigh")
            day_low = fi.get("dayLow") or fi.get("day_low") or fi.get("regularMarketDayLow")
            day_vol = fi.get("lastVolume") or fi.get("last_volume") or 0.0

        if last_price is None or float(last_price) <= 0:
            info = t_obj.info
            last_price = info.get("regularMarketPrice") or info.get("currentPrice")
            day_open = day_open or info.get("regularMarketOpen") or last_price
            day_high = day_high or info.get("regularMarketDayHigh") or last_price
            day_low = day_low or info.get("regularMarketDayLow") or last_price
            day_vol = day_vol or info.get("regularMarketVolume") or 0.0

        if last_price is not None and float(last_price) > 0:
            lp = float(last_price)
            op = float(day_open) if (day_open is not None and float(day_open) > 0) else lp
            hi = max(lp, op, float(day_high) if (day_high is not None and float(day_high) > 0) else lp)
            lo = min(lp, op, float(day_low) if (day_low is not None and float(day_low) > 0) else lp)
            return pd.DataFrame(
                {"Open": [op], "High": [hi], "Low": [lo], "Close": [lp], "Volume": [float(day_vol or 0.0)]},
                index=[today_norm],
            )
    except Exception:
        pass
    return None


def _fetch_yf_fresh_ohlcv(ticker_symbol, interval="1d", period=DEFAULT_LOOKBACK_PERIOD):
    now_local = pd.Timestamp.now(tz="Asia/Taipei")
    end_dt = (now_local + pd.Timedelta(days=2)).strftime("%Y-%m-%d")
    period_days_map = {
        "1y": 375,
        "8y": 375,
        "15y": 375,
    }
    lookback_days = period_days_map.get(period, 375)
    start_dt = (now_local - pd.Timedelta(days=lookback_days)).strftime("%Y-%m-%d")

    t_obj = yf.Ticker(ticker_symbol)
    raw = t_obj.history(
        start=start_dt,
        end=end_dt,
        interval=interval,
        auto_adjust=False,
        actions=False,
        prepost=False,
    )

    if raw is None or raw.empty:
        raw = yf.download(
            ticker_symbol,
            start=start_dt,
            end=end_dt,
            interval=interval,
            progress=False,
            auto_adjust=False,
        )

    if raw is None or raw.empty:
        return None

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    idx = pd.to_datetime(raw.index)
    if idx.tz is not None:
        idx = idx.tz_convert("Asia/Taipei").tz_localize(None)
    raw = raw.copy()
    raw.index = idx.normalize() if interval in ("1d", "1wk", "1mo") else idx
    raw = raw[~raw.index.duplicated(keep="last")].sort_index()

    if interval == "1d" and not raw.empty:
        today_norm = now_local.tz_localize(None).normalize()
        last_bar_day = raw.index[-1]

        if last_bar_day < today_norm:
            for sub_iv in ("5m", "15m"):
                try:
                    intra = t_obj.history(period="5d", interval=sub_iv, auto_adjust=False, actions=False)
                    if intra is not None and not intra.empty:
                        if isinstance(intra.columns, pd.MultiIndex):
                            intra.columns = intra.columns.get_level_values(0)
                        i_idx = pd.to_datetime(intra.index)
                        if i_idx.tz is not None:
                            i_idx = i_idx.tz_convert("Asia/Taipei").tz_localize(None)
                        intra = intra.copy()
                        intra.index = i_idx
                        intra["TradeDay"] = intra.index.normalize()
                        for t_day, grp in intra.groupby("TradeDay"):
                            if t_day > last_bar_day and not grp["Close"].dropna().empty:
                                new_row = pd.DataFrame(
                                    {
                                        "Open": [float(grp["Open"].dropna().iloc[0])],
                                        "High": [float(grp["High"].max())],
                                        "Low": [float(grp["Low"].min())],
                                        "Close": [float(grp["Close"].dropna().iloc[-1])],
                                        "Volume": [float(grp["Volume"].fillna(0.0).sum())],
                                    },
                                    index=[t_day],
                                )
                                raw = pd.concat([raw, new_row])
                        raw = raw[~raw.index.duplicated(keep="last")].sort_index()
                        last_bar_day = raw.index[-1]
                        if last_bar_day >= today_norm:
                            break
                except Exception:
                    pass

        is_weekday = now_local.weekday() < 5
        after_market_open = (now_local.hour > 9) or (now_local.hour == 9 and now_local.minute >= 0)
        if is_weekday and after_market_open:
            live_row = _get_live_quote_bar(t_obj, now_local)
            if live_row is not None:
                prev_close = float(raw["Close"].iloc[-1])
                live_close = float(live_row["Close"].iloc[0])
                if raw.index[-1] < today_norm:
                    if abs(live_close - prev_close) > 1e-6 or now_local.hour >= 9:
                        raw = pd.concat([raw, live_row])
                        raw = raw[~raw.index.duplicated(keep="last")].sort_index()
                elif raw.index[-1] == today_norm:
                    raw.loc[today_norm, "Close"] = live_close
                    raw.loc[today_norm, "High"] = max(float(raw.loc[today_norm, "High"]), float(live_row["High"].iloc[0]))
                    raw.loc[today_norm, "Low"] = min(float(raw.loc[today_norm, "Low"]), float(live_row["Low"].iloc[0]))

    cutoff_dt = now_local.tz_localize(None).normalize() - pd.Timedelta(days=DEFAULT_LOOKBACK_DAYS)
    raw = raw[raw.index >= cutoff_dt]
    return raw


def _download_with_tw_fallback(symbol, interval, period):
    resolved_input = _resolve_user_query(symbol)
    cleaned = _clean_symbol_for_display(resolved_input)
    raw = _fetch_yf_fresh_ohlcv(resolved_input, interval=interval, period=DEFAULT_LOOKBACK_PERIOD)
    if raw is not None and not raw.empty:
        stock_name = _fetch_stock_name(resolved_input, cleaned)
        disp_title = f"{stock_name} ({cleaned})" if stock_name else cleaned
        return raw, resolved_input, cleaned, disp_title

    if cleaned.isdigit() or (len(cleaned) >= 4 and cleaned[:4].isdigit()):
        for suffix in (".TW", ".TWO"):
            candidate = f"{cleaned}{suffix}"
            cand_df = _fetch_yf_fresh_ohlcv(candidate, interval=interval, period=DEFAULT_LOOKBACK_PERIOD)
            if cand_df is not None and not cand_df.empty:
                stock_name = _fetch_stock_name(candidate, cleaned)
                disp_title = f"{stock_name} ({cleaned})" if stock_name else cleaned
                return cand_df, candidate, cleaned, disp_title

    return None, resolved_input, cleaned, cleaned


def _align_daily_to_target(daily_df, target_index, default_map):
    target_naive = pd.to_datetime(target_index).tz_localize(None).normalize()
    src_naive = pd.to_datetime(daily_df.index).tz_localize(None).normalize()
    mapped = daily_df.copy()
    mapped.index = src_naive
    mapped = mapped[~mapped.index.duplicated(keep="last")]
    aligned = mapped.reindex(target_naive, method="ffill").ffill()

    out = {}
    for col, fallback in default_map.items():
        if col in aligned.columns:
            out[col] = aligned[col].fillna(fallback).values
        else:
            out[col] = np.full(len(target_index), fallback)
    return out


def get_market_data(ticker=DEFAULT_TARGET_SYMBOL, interval="1d", period=DEFAULT_LOOKBACK_PERIOD):
    raw, resolved_symbol, clean_code, disp_title = _download_with_tw_fallback(
        ticker, interval=interval, period=DEFAULT_LOOKBACK_PERIOD
    )
    if raw is None or raw.empty:
        raise ValueError(f"找不到「{ticker}」近一年內的行情資料，請確認股票代號或名稱是否正確。")

    df = pd.DataFrame(index=raw.index)
    df["Open"] = _extract_series(raw, "Open")
    df["High"] = _extract_series(raw, "High")
    df["Low"] = _extract_series(raw, "Low")
    df["Close"] = _extract_series(raw, "Close")
    df["Volume"] = _extract_series(raw, "Volume").fillna(0.0)
    df = df.dropna(subset=["Close", "Open", "High", "Low"])

    df.attrs["symbol"] = resolved_symbol
    df.attrs["clean_code"] = clean_code
    df.attrs["disp_title"] = disp_title

    close, high, low = df["Close"].astype(float), df["High"].astype(float), df["Low"].astype(float)

    for p in [5, 20]:
        df[f"MA{p}"] = close.rolling(p, min_periods=1).mean()

    roll_high_250 = high.rolling(250, min_periods=1).max()
    df["Drawdown_Pct"] = ((close - roll_high_250) / roll_high_250.replace(0, np.nan) * 100).fillna(0.0)

    roll_high_60 = high.rolling(60, min_periods=1).max()
    df["Pullback12_Pct"] = ((close - roll_high_60) / roll_high_60.replace(0, np.nan) * 100).fillna(0.0)

    exp12 = close.ewm(span=12, adjust=False).mean()
    exp26 = close.ewm(span=26, adjust=False).mean()
    df["Hist"] = (exp12 - exp26) - (exp12 - exp26).ewm(span=9, adjust=False).mean()

    low_9, high_9 = low.rolling(9, min_periods=1).min(), high.rolling(9, min_periods=1).max()
    rsv = (close - low_9) / (high_9 - low_9).replace(0, np.nan) * 100
    df["K"] = rsv.ewm(com=2, adjust=False).mean().fillna(50.0)
    df["D"] = df["K"].ewm(com=2, adjust=False).mean().fillna(50.0)

    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14, min_periods=1).mean()
    loss = (-delta.clip(upper=0)).rolling(14, min_periods=1).mean()
    df["RSI14"] = (100 - (100 / (1 + gain / loss.replace(0, np.nan)))).fillna(50.0)

    try:
        vix_raw = _fetch_yf_fresh_ohlcv("^VIX", interval="1d", period=DEFAULT_LOOKBACK_PERIOD)
        vix_s = _extract_series(vix_raw, "Close")
        if vix_s is not None and not vix_s.empty:
            vix_daily = pd.DataFrame({"VIX": vix_s})
            vix_daily["VIX_MA60"] = vix_daily["VIX"].rolling(60, min_periods=1).mean().fillna(20.0)
            vix_daily["VIX_Bias60"] = (
                (vix_daily["VIX"] - vix_daily["VIX_MA60"]) / vix_daily["VIX_MA60"].replace(0, np.nan) * 100
            ).fillna(0.0)
            aligned_v = _align_daily_to_target(vix_daily, df.index, {"VIX": 20.0, "VIX_Bias60": 0.0})
            for k, arr in aligned_v.items():
                df[k] = arr
        else:
            df["VIX"], df["VIX_Bias60"] = 20.0, 0.0
    except Exception:
        df["VIX"], df["VIX_Bias60"] = 20.0, 0.0

    return df


def _is_bottom_rebound_bar(df, idx):
    if idx < 3:
        return False
    row, prev = df.iloc[idx], df.iloc[idx - 1]
    close, prev_close = float(row["Close"]), float(prev["Close"])
    ma5, ma20 = row.get("MA5", np.nan), row.get("MA20", np.nan)
    pb60, dd250 = float(row.get("Pullback12_Pct", 0.0)), float(row.get("Drawdown_Pct", 0.0))
    meaningful_pullback = (pb60 <= -4.0) or (dd250 <= -10.0 and pb60 <= -6.0)

    if (
        not meaningful_pullback
        or pd.isna(ma5)
        or pd.isna(ma20)
        or close <= float(ma5)
        or close <= float(ma20)
        or close <= prev_close
    ):
        return False

    hist, hist_prev = float(row.get("Hist", 0.0)), float(prev.get("Hist", 0.0))
    k, d = float(row.get("K", 50.0)), float(row.get("D", 50.0))
    rsi = float(row.get("RSI14", 50.0))
    return bool((hist > hist_prev and hist_prev < 0) or (k > d and k >= 35) or (rsi >= 50))


def compute_synergy_signal(df):
    if df is None or df.empty:
        raise ValueError("行情資料為空。")

    n = len(df)
    purple = np.zeros(n, dtype=bool)
    for i in range(3, n):
        purple[i] = _is_bottom_rebound_bar(df, i)

    purple_filtered = np.zeros(n, dtype=bool)
    last_purple, last_low = -10_000, np.inf
    for i in range(n):
        if purple[i]:
            low_now = float(df["Low"].iloc[i])
            new_low = low_now < last_low * 0.98
            if i - last_purple > 7 or new_low:
                purple_filtered[i] = True
                last_purple = i
                last_low = low_now if new_low else min(last_low, low_now)

    vix_s = df.get("VIX", pd.Series(20.0, index=df.index)).astype(float)
    vix_b60 = df.get("VIX_Bias60", pd.Series(0.0, index=df.index)).astype(float)
    vix_panic_peak = (vix_s >= 23.0) | (vix_b60 >= 18.0)
    vix_retreat_bar = (vix_s < vix_s.rolling(5, min_periods=1).max() * 0.96) | (vix_s < vix_s.shift(1))
    vix_turn_point = vix_panic_peak & vix_retreat_bar
    vix_near_window = vix_turn_point.rolling(11, min_periods=1, center=True).max().astype(bool)

    df["Is_VIX_Purple_Synergy"] = purple_filtered & vix_near_window.values
    return df


def calibrate_formula_coefficients(df, forward_days=10):
    close = df["Close"].astype(float)
    fwd_ret = (close.shift(-forward_days) - close) / close.replace(0, np.nan) * 100.0

    base_coeffs = {"gold_min_count": 3, "gold_ma20_tol": 0.998, "gold_cooldown": 15}
    best_score, best_coeffs = -999.0, dict(base_coeffs)

    for min_cnt in [2, 3]:
        for ma20_tol in [0.990, 0.995, 0.998, 1.000]:
            for cooldown in [10, 15, 20]:
                flags = df["Is_VIX_Purple_Synergy"].values.astype(bool)
                valid_fwd = fwd_ret.iloc[flags].dropna()
                gold_cnt = int(np.sum(flags))
                win_rate = float((valid_fwd > 0).mean() * 100.0) if len(valid_fwd) > 0 else 0.0
                avg_ret = float(valid_fwd.mean()) if len(valid_fwd) > 0 else 0.0

                freq_factor = min(1.0, gold_cnt / 8.0)
                fit_score = (0.55 * win_rate + 0.45 * np.clip(avg_ret * 8.0, -50.0, 100.0)) * (0.4 + 0.6 * freq_factor)
                if fit_score > best_score:
                    best_score = fit_score
                    best_coeffs = {
                        "gold_min_count": min_cnt,
                        "gold_ma20_tol": ma20_tol,
                        "gold_cooldown": cooldown,
                        "win_rate": round(win_rate, 2),
                        "avg_ret": round(avg_ret, 2),
                        "fit_score": round(fit_score, 2),
                    }

    return best_coeffs