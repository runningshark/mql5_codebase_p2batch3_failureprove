# -*- coding: utf-8 -*-
"""第 37 批：list_37.json 里能翻成规则的 EA。规则见 rules_37.md，全部 25 个的去留见 triage_37.json。
本批用到的自定义指标都翻在这里（每个指标一个函数）：TimeZonePivotsOpenSystem、RAVI、ColorSTLM_HISTOGRAM/STLMCandle、
Hans_Indicator_Cloud_System、MACD-2、CandlesticksBW、NRTR_extr、PercentageCrossover、BykovTrend、XHullTrend_Digit、
Stalin、EMA-Crossover_Signal、ExchangePrice、ColorX2MA、ForexProfitBoost_2nb、ColorXDerivative、FisherTransform、FatlMacd。
Kositsin 的 SmoothAlgorithms（CXMA/CJJMA/CT3/CFATL）一律用 smooth.py（SM.xma / SM.jjma / SM.satl / SM.fatl）。"""
from smooth import *          # 先导入 smooth，再导入 eng，让 eng 的 sma/ema/lwma 等同名函数生效；smooth 的用 SM.xxx
import smooth as SM
from eng import *
import numpy as np
import pandas as pd
from numba import njit


# ---------------- 小工具 ----------------
def stopsP(P, slp, tpp, trp):
    def f(j, d, e):
        p = P[j]
        return (e - d * slp * p) if slp else 0.0, (e + d * tpp * p) if tpp else 0.0, (trp * p) if trp else 0.0
    return f


def at_open(cond):
    """第 j 根开盘时就能判断的条件 → 放到 j−1 位置（在 j 开盘进）。"""
    return np.r_[cond[1:], False]


def srv_hm(t):
    """服务器时间（UTC+2）一天里的分钟数。"""
    return ((np.asarray(t) + SRV) // MIN) % 1440


def rmin(x, n): return pd.Series(x).rolling(n).min().to_numpy()
def rmax(x, n): return pd.Series(x).rolling(n).max().to_numpy()


TFMS = {"M5": 5 * MIN, "M15": 15 * MIN, "M30": 30 * MIN, "H1": H, "H4": 4 * H, "H6": 6 * H, "H8": 8 * H, "H12": 12 * H}


def tfbars(D, tf):
    """PTS 里有的周期按 eng 的统一切法（UTC 对齐）；H6/H8/H12 按服务器零点对齐。"""
    ms = TFMS[tf]
    return bars(D, ms, SRV) if tf in ("H6", "H8", "H12") else bars(D, ms)


def pts(D, B, tf):
    """1 点的价格。PTS 里有的周期：ATR14/PTS；H6/H8/H12：最近已收盘 H4（服务器零点对齐）的 ATR14 ÷ 25。"""
    if tf in PTS:
        return atr(B, 14) / PTS[tf]
    H4b = bars(D, 4 * H, SRV); a = atr(H4b, 14) / 25.0
    idx = np.searchsorted(H4b["t"] + 4 * H, B["t"] + TFMS[tf], "right") - 1
    return np.where(idx >= 0, a[np.clip(idx, 0, None)], np.nan)


def run_book2(D, B, ent, exl, exs, stops, mode, coin, ea, tf, maxhold=MAXHOLD_MIN, overlap=False, capf=None):
    """同 eng.run_book，但平多 exl / 平空 exs 是两个独立的布尔数组（同一根可能同时平多和平空）。
    capf(s)：额外的强制平仓分钟（例如每天 23:59 平仓），返回 1 分钟下标或 len(o)。"""
    o, h, l = D["o"], D["h"], D["l"]; first = B["first"]; nb = len(first); n = len(o); out = []; free_at = 0
    il = np.flatnonzero(exl); isx = np.flatnonzero(exs)
    for j in np.flatnonzero(ent != 0):
        if j + 1 >= nb: break
        s = first[j + 1]
        if not overlap and s < free_at: continue
        d = int(ent[j]); arr = il if d > 0 else isx; k = np.searchsorted(arr, j + 1)
        cap = first[arr[k] + 1] if (k < len(arr) and arr[k] + 1 < nb) else n
        cap = min(cap, s + maxhold, n)
        if capf is not None: cap = min(cap, capf(s))
        if cap <= s: continue
        sl, tp, trl = stops(j, d, o[s])
        if not (np.isfinite(sl) and np.isfinite(tp) and np.isfinite(trl)): continue
        m, px, why = sim(o, h, l, s, cap, d, o[s], sl, tp, trl, mode, False)
        out.append(rec(D, ea, coin, tf, s, m, d, o[s], px, why)); free_at = m if why == 0 else m + 1
    return out


def exp_book(D, B, bo, so, bc, sc, P, c, ea, tf, warm, slp=100, tpp=200, maxhold=MAXHOLD_MIN, capf=None):
    """Exp_ 系列（TradeAlgorithms 净额单仓）：bo/so 开多/开空标志，bc/sc 平多/平空标志（第 j 根收盘算，j+1 开盘先平后开）。
    StopLoss_/TakeProfit_ 1000/2000（5 位点）→ 100/200 点。买卖同根都有时买优先（源码先开多，开空被持仓挡住）。"""
    bo = np.asarray(bo, bool); so = np.asarray(so, bool)
    ent = np.where(bo, 1, np.where(so, -1, 0)); ent[:warm] = 0
    return run_book2(D, B, ent, np.asarray(bc, bool), np.asarray(sc, bool), stopsP(P, slp, tpp, 0), 0, c, ea, tf,
                     maxhold=maxhold, capf=capf)


def daily_close_capf(D, hm=23 * 60 + 59):
    """TimeTrade 默认 0:00–23:59：服务器 23:59 那一分钟不在交易时段 → 平掉全部持仓（在这一分钟开盘价平）。"""
    idx = np.flatnonzero(srv_hm(D["t"]) == hm); n = len(D["o"])
    def f(s):
        k = np.searchsorted(idx, s)
        return int(idx[k]) if k < len(idx) else n
    return f


def htf_map(B, tfms, Hb, val):
    """低周期第 j 根收盘（= 第 j+1 根开盘时刻）时，高周期「刚收盘那根」（SignalBar=1）的值。"""
    tn = B["t"] + tfms
    k = np.searchsorted(Hb["t"], tn, "right") - 1          # 包含 tn 的高周期 K 线（当前未收盘）
    kk = k - 1
    out = np.full(len(tn), np.nan)
    ok = kk >= 0
    out[ok] = np.asarray(val, float)[kk[ok]]
    return out


def mql_round(x): return np.sign(x) * np.floor(np.abs(x) + 0.5)


def wpr_mt5(B, n):
    hh = rmax(B["h"], n); ll = rmin(B["l"], n)
    with np.errstate(invalid="ignore", divide="ignore"):
        w = np.where(hh != ll, -(hh - B["c"]) * 100 / (hh - ll), np.nan)
    return pd.Series(w).ffill().to_numpy()


def ao_ind(B):
    mp = (B["h"] + B["l"]) / 2; return sma(mp, 5) - sma(mp, 34)


# =====================================================================================
# 指标
# =====================================================================================
def tzpivots_colors(B, P, offset_pts=200, start_h=0):
    """TimeZonePivotsOpenSystem（22479）：服务器时间每天 StartH 那根 K 线的开盘价 Last_open，通道 = Last_open ± Offset 点。
    颜色（缓冲 8）：收盘 > 上轨 → 阳线 0 / 阴线 1；收盘 < 下轨 → 阴线(含平) 4 / 阳线 3；否则 2。
    Offset 是 5 位点（200 → 20 点）；1 点在通道建立那一刻固定（用开盘那根之前已收盘 K 线的 P），当天不变。"""
    srv = B["t"] + SRV; day = srv // DAY; hr = (srv % DAY) // H
    n = len(B["c"]); up = np.full(n, np.nan); dn = np.full(n, np.nan)
    last_day = -1; lo = np.nan; w = np.nan
    for i in range(n):
        if day[i] != last_day and hr[i] == start_h:
            last_day = day[i]; lo = B["o"][i]; w = (offset_pts / 10.0) * (P[i - 1] if i >= 1 else np.nan)
        if last_day >= 0:
            up[i] = lo + w; dn[i] = lo - w
    C, O = B["c"], B["o"]; col = np.full(n, 2.0)
    with np.errstate(invalid="ignore"):
        a = C > up; b = C < dn
    col[a] = np.where(C[a] >= O[a], 0, 1); col[b] = np.where(C[b] <= O[b], 4, 3)
    return col


def ravi_ind(c, fast=7, slow=65):
    """RAVI（21956）：100×(XMA快 − XMA慢)/XMA慢，两条都是 EMA（XMASeries begin=0），收盘价。slow==0 时按 1。"""
    f = SM.xma(1, c, fast, 15, begin=0); s = SM.xma(1, c, slow, 15, begin=0)
    s = np.where(s == 0, 1.0, s)
    return 100 * (f - s) / s


RSTL91 = np.array([
    -0.0074151919, -0.0060698985, -0.0044979052, -0.0027054278, -0.0007031702, 0.0014951741, 0.0038713513, 0.0064043271,
    0.0090702334, 0.0118431116, 0.0146922652, 0.0175884606, 0.0204976517, 0.0233865835, 0.0262218588, 0.0289681736,
    0.0315922931, 0.0340614696, 0.0363444061, 0.0384120882, 0.0402373884, 0.0417969735, 0.0430701377, 0.0440399188,
    0.0446941124, 0.0450230100, 0.0450230100, 0.0446941124, 0.0440399188, 0.0430701377, 0.0417969735, 0.0402373884,
    0.0384120882, 0.0363444061, 0.0340614696, 0.0315922931, 0.0289681736, 0.0262218588, 0.0233865835, 0.0204976517,
    0.0175884606, 0.0146922652, 0.0118431116, 0.0090702334, 0.0064043271, 0.0038713513, 0.0014951741, -0.0007031702,
    -0.0027054278, -0.0044979052, -0.0060698985, -0.0074151919, -0.0085278517, -0.0094111161, -0.0100658241, -0.0104994302,
    -0.0107227904, -0.0107450280, -0.0105824763, -0.0102517019, -0.0097708805, -0.0091581551, -0.0084345004, -0.0076214397,
    -0.0067401718, -0.0058083144, -0.0048528295, -0.0038816271, -0.0029244713, -0.0019911267, -0.0010974211, -0.0002535559,
    0.0005231953, 0.0012297491, 0.0018539149, 0.0023994354, 0.0028490136, 0.0032221429, 0.0034936183, 0.0036818974,
    0.0038037944, 0.0038338964, 0.0037975350, 0.0036986051, 0.0035521320, 0.0033559226, 0.0031224409, 0.0028550092,
    0.0025688349, 0.0022682355, 0.0073925495])


def fir(x, coef, start):
    """out[bar] = Σ coef[k]·x[bar−k]，bar ≥ start 才有值。"""
    v = np.convolve(np.asarray(x, float), coef)[:len(x)]
    v[:start] = np.nan
    return v


def colorstlm(x, jlen=5, jphase=100):
    """ColorSTLM_HISTOGRAM 缓冲 0（16245）：STLM = SATL(65 抽头，同 smooth.SATL_TABLE) − 91 抽头 FIR，从第 90 根起算；
    再 JJMA(Length, Phase)，JJMASeries begin=minbar=90。"""
    stlm = fir(x, SM.SATL_TABLE, 90) - fir(x, RSTL91, 90)
    return SM.jjma(stlm, jlen, jphase, begin=90)


def stlm_candle_colors(B, jlen=5, jphase=100):
    """STLMCandle（16245）缓冲 4：开 = ColorSTLM(开盘价)，收 = ColorSTLM(收盘价)；开 < 收 → 2，开 > 收 → 0，否则 1。"""
    so = colorstlm(B["o"], jlen, jphase); sc = colorstlm(B["c"], jlen, jphase)
    with np.errstate(invalid="ignore"):
        return np.where(so < sc, 2.0, np.where(so > sc, 0.0, 1.0))


def hans_colors(B, P, local_tz=0, dest_tz=4, pips_for_entry=100):
    """Hans_Indicator_Cloud_System（22478）缓冲 13。时间 = 服务器时间 − (LocalTimeZone − DestTimeZone) 小时 = 服务器 + 4 小时。
    按这个「平移后」的日期分天：平移后 04:00–08:00（= 服务器 00:00–04:00）的最高/最低为区间；
    源码只有 j=0、1 两段在循环里（12:00–24:00 那段从不进入），所以只有第一段区间起作用；
    平移后 08:00 以后（进入第二段后）当天剩余的 K 线按 区间高+PipsForEntry 点 / 区间低−PipsForEntry 点 上色：
    收盘 > 上沿 → 0/1，收盘 < 下沿 → 4/3，否则 2；平移后 00:00–08:00 一律 2。
    回画第一段 K 线的颜色只可能是 2（区间内的收盘价不可能高于区间最高），不影响 EA。
    PipsForEntry 100 是 5 位点 → 10 点，按区间最后一根（已收盘）K 线的 P 固定当天宽度。"""
    st = B["t"] + SRV - (local_tz - dest_tz) * H
    day = st // DAY; tod = st % DAY
    n = len(B["c"]); col = np.full(n, 2.0)
    w0 = (tod >= 4 * H) & (tod < 8 * H); after = tod >= 8 * H
    C, O, Hh, L = B["c"], B["o"], B["h"], B["l"]
    cur = -1; hi = -np.inf; lo = np.inf; wlast = -1; seen1 = False
    for i in range(n):
        if day[i] != cur:
            cur = day[i]; hi = -np.inf; lo = np.inf; wlast = -1; seen1 = False
        if w0[i]:
            hi = max(hi, Hh[i]); lo = min(lo, L[i]); wlast = i
        elif after[i] and wlast >= 0:
            if tod[i] < 12 * H: seen1 = True
            if not seen1: continue
            wd = (pips_for_entry / 10.0) * P[wlast]
            if not np.isfinite(wd): continue
            u = hi + wd; d = lo - wd
            if C[i] > u: col[i] = 0 if C[i] >= O[i] else 1
            if C[i] < d: col[i] = 4 if C[i] <= O[i] else 3
    return col


def macd2_ind(c, f=12, s=26, g=9):
    """MACD-2（14400）：缓冲 0 = iMACD 主线（÷Point），缓冲 1 = 信号线（MT5 信号线是 SMA），缓冲 2 = 3×(主−信号)。"""
    m, sg = macd(c, f, s, g); return m, sg, 3 * (m - sg)


def candlesticks_bw_colors(B):
    """CandlesticksBW（20905）缓冲 4：AO 和 AC 都不降（≥前一根）→ 阳 0 / 阴 1；否则都不升（≤）→ 阴(含平) 5 / 阳 4；否则 2/3。"""
    ao = ao_ind(B); ac = ao - sma(ao, 5); O, C = B["o"], B["c"]
    with np.errstate(invalid="ignore"):
        up = (ao >= sh(ao)) & (ac >= sh(ac)); dn = (ao <= sh(ao)) & (ac <= sh(ac))
    col = np.where(O <= C, 2.0, 3.0)
    col = np.where(dn, np.where(O >= C, 5.0, 4.0), col)
    col = np.where(up, np.where(O <= C, 0.0, 1.0), col)
    col[:40] = 2.0
    return col


@njit(cache=False)
def _nrtr(h, l, c, period, start):
    n = len(c); su = np.zeros(n); sd = np.zeros(n); tu = np.zeros(n); td = np.zeros(n)
    trend = 0; trend_prev = 0; price = c[start]; value = c[start]
    for bar in range(start, n):
        ar = 0.0
        for k in range(period): ar += abs(h[bar - k] - l[bar - k])
        dK = (ar / period) / c[bar]                 # 见 rules：EURUSD 字面上 dK = 平均振幅（价格单位≈相对值），这里除以价格
        if trend >= 0:
            price = max(price, h[bar]); value = max(value, price * (1.0 - dK))
            if h[bar] < value:
                price = h[bar]; value = price * (1.0 + dK); trend = -1
        elif trend <= 0:
            price = min(price, l[bar]); value = min(value, price * (1.0 + dK))
            if l[bar] > value:
                price = l[bar]; value = price * (1.0 - dK); trend = 1
        if trend > 0: tu[bar] = value
        if trend < 0: td[bar] = value
        if trend_prev < 0 and trend > 0: su[bar] = tu[bar]
        if trend_prev > 0 and trend < 0: sd[bar] = td[bar]
        trend_prev = trend
    return tu, td, su, sd


def nrtr_extr(B, period=10):
    """NRTR_extr（15248）：缓冲 0 TrendUp、1 TrendDown、2 SignUp、3 SignDown。起点 = 第 period 根，price=value=该根收盘，trend=0。"""
    return _nrtr(B["h"], B["l"], B["c"], int(period), int(period))


@njit(cache=False)
def _pctx(p, plus, minus):
    n = len(p); ind = np.zeros(n); col = np.zeros(n); ind[0] = p[0]
    for b in range(1, n):
        if p[b] * minus > ind[b - 1]: m = p[b] * minus
        elif p[b] * plus < ind[b - 1]: m = p[b] * plus
        else: m = ind[b - 1]
        ind[b] = m; col[b] = col[b - 1]
        if m > ind[b - 1]: col[b] = 0
        if m < ind[b - 1]: col[b] = 1
    return ind, col


def pct_crossover(c, percent=1.0):
    """PercentageCrossover（18323）：价 ×(1−p) 高于上一值 → 取它；价 ×(1+p) 低于上一值 → 取它；否则不变。颜色：升 0、降 1、平保持。"""
    return _pctx(np.asarray(c, float), 1 + percent / 100, 1 - percent / 100)


def bykov_arrows(B, risk=3, ssp=9):
    """BykovTrend（15187）：K = 33 − RISK；WPR(SSP) < −100+K → uptrend=false；> −K → true；
    由假变真 → 买箭头（缓冲 1），由真变假 → 卖箭头（缓冲 0）。起点 = 第 max(SSP,15)+1−1 根。ATR 只用于画箭头位置，不影响信号。"""
    K = 33 - risk; w = wpr_mt5(B, ssp); n = len(w)
    buy = np.zeros(n, bool); sell = np.zeros(n, bool); up = False; old = False
    for i in range(max(ssp, 15), n):
        if w[i] < -100 + K: up = False
        if w[i] > -K: up = True
        if (not old) and up: buy[i] = True
        if old and not up: sell[i] = True
        old = up
    return buy, sell


def xhull_digit(B, grid, xlen=20, hlen=5):
    """XHullTrend_Digit（22117），XMA_Method = LWMA：xma2 = LWMA(价, XLength/2)，xma = LWMA(价, XLength)，hma = 2·xma2 − xma；
    xhma = LWMA(hma, HLength, begin=GetStartBars(LWMA,XLength)=20)；xxhma = LWMA(xhma, ⌊√XLength⌋, begin=20+5)。
    两条线按 PointPow10 = Point×10^Digit（Digit=2 → 100 个 5 位点 = 10 点）四舍五入；舍入后相等但原差≠0 时给较大的那条加一格。"""
    c = B["c"]; x2 = int(xlen // 2); sq = int(np.floor(np.sqrt(xlen)))
    xma2 = SM.xma(3, c, x2, 15, begin=0); xm = SM.xma(3, c, xlen, 15, begin=0); hma = 2 * xma2 - xm
    m1 = SM.get_start_bars(3, xlen, 15); m2 = m1 + SM.get_start_bars(3, hlen, 15)
    xh = SM.xma(3, hma, hlen, 15, begin=m1); xxh = SM.xma(3, xh, sq, 15, begin=m2)
    with np.errstate(invalid="ignore", divide="ignore"):
        A = grid * mql_round(xh / grid); Bv = grid * mql_round(xxh / grid)
        diff = xh - xxh; eq = (diff != 0) & (A - Bv == 0)
        A = np.where(eq & (diff > 0), A + grid, A); Bv = np.where(eq & (diff < 0), Bv + grid, Bv)
    return A, Bv


def stalin_arrows(B, Pconf, fast=14, slow=21, rsi_n=17):
    """Stalin（15234），Confirm=0、Flat=0：源码 _Digits==5 时 Confirm2 = 10·Point（1 点，不管 Confirm 是几），所以是确认模式：
    EMA14 上穿 EMA21（j−1 下、j 上）且 RSI17(j) > 50 → IUP = 最低价、IDN=0；下穿且 RSI<50 → IDN = 最高价、IUP=0；
    同一根接着检查：IUP 且 最高 − IUP ≥ 1 点 → 买箭头（Flat=0 时 BU 一定画），IUP=0；IDN 且 IDN − 最低 ≥ 1 点 且 开 ≥ 收 → 卖箭头，IDN=0。"""
    C, Hh, L, O = B["c"], B["h"], B["l"], B["o"]
    f = ema(C, fast); s = ema(C, slow); r = rsi(C, rsi_n); n = len(C)
    buy = np.zeros(n, bool); sell = np.zeros(n, bool); iup = 0.0; idn = 0.0
    for i in range(max(rsi_n, slow, fast) + 1, n):
        if f[i - 1] < s[i - 1] and f[i] > s[i] and r[i] > 50: iup = L[i]; idn = 0.0
        if f[i - 1] > s[i - 1] and f[i] < s[i] and r[i] < 50: idn = Hh[i]; iup = 0.0
        cf = Pconf[i]
        if iup and Hh[i] - iup >= cf and C[i] <= Hh[i]: buy[i] = True; iup = 0.0
        if idn and idn - L[i] >= cf and O[i] >= C[i]: sell[i] = True; idn = 0.0
    return buy, sell


def ema_cross_signal(c, fast=5, slow=6):
    """EMA-Crossover_Signal（13588），MAType = LWMA：j−2 快<慢、j−1 快>慢、j 快>慢 → 买箭头；反之卖箭头。"""
    f = lwma(c, fast); s = lwma(c, slow)
    with np.errstate(invalid="ignore"):
        buy = (sh(f) > sh(s)) & (sh(f, 2) < sh(s, 2)) & (f > s)
        sell = (sh(f) < sh(s)) & (sh(f, 2) > sh(s, 2)) & (f < s) & ~buy
    return buy, sell


def exchange_price(c, ns=96, nl=288):
    """ExchangePrice（11372）：缓冲 0 = 价 − 价[−96]，缓冲 1 = 价 − 价[−288]（÷Point，比较大小不受影响）。"""
    return c - sh(c, ns), c - sh(c, nl)


def colorx2ma(B, m1=0, l1=12, p1=15, m2=4, l2=5, p2=15):
    """ColorX2MA（21001）：x1 = XMA(SMA,12)(收盘, begin 0)；x2 = XMA(JJMA,5,15)(x1, begin = GetStartBars(SMA,12) = 12)。
    颜色：x2 升 → 1，降 → 2，平 → 0；从 min_rates_total = 12+30+1 根起。"""
    x1 = SM.xma(m1, B["c"], l1, p1, begin=0)
    x2 = SM.xma(m2, x1, l2, p2, begin=SM.get_start_bars(m1, l1, p1))
    with np.errstate(invalid="ignore"):
        col = np.where(sh(x2) < x2, 1.0, np.where(sh(x2) > x2, 2.0, 0.0))
    col[:SM.get_start_bars(m1, l1, p1) + SM.get_start_bars(m2, l2, p2) + 1] = 0.0
    return col


def fpb2nb_up(c, p1=7, p2=21):
    """ForexProfitBoost_2nb（12711）：MA1 = EMA7(收盘) > MA2 = SMA21(收盘) 时上云（缓冲 4 有值），否则下云（缓冲 2 有值）。布林带只影响云的边，不影响有无。"""
    with np.errstate(invalid="ignore"):
        v = ema(c, p1) > sma(c, p2)
    v = v.astype(float); v[np.isnan(sma(c, p2))] = np.nan
    return v


def xderivative_colors(B, slowing=34, xlen=7, xphase=15):
    """ColorXDerivative（21054）：der = 100·(价 − 价[−34])/34，价 = 加权 (H+L+2C)/4；JJMA(7, 15)，begin = 34。
    颜色：>0 且不降 → 0，>0 且降 → 1；<0 且不升 → 4，<0 且升 → 3；=0 → 2。"""
    p = SM.price_series(7, B["o"], B["h"], B["l"], B["c"])
    der = 100.0 * (p - sh(p, slowing)) / slowing
    v = SM.xma(4, der, xlen, xphase, begin=slowing); pv = sh(v)
    with np.errstate(invalid="ignore"):
        col = np.full(len(v), 2.0)
        col = np.where(v > 0, np.where(pv <= v, 0.0, 1.0), col)
        col = np.where(v < 0, np.where(pv >= v, 4.0, 3.0), col)
    col[:slowing + 30 + 1] = 2.0
    return col


@njit(cache=False)
def _fisher(h, l, length):
    n = len(h); F = np.zeros(n); T = np.full(n, np.nan); val = 0.0
    for b in range(length - 1, n):
        pr = (h[b] + l[b]) / 2.0; mx = pr; mn = pr
        for k in range(length):
            p1 = (h[b - k] + l[b - k]) / 2.0
            if p1 > mx: mx = p1
            if p1 < mn: mn = p1
        rg = mx - mn
        if rg != 0: val = 0.5 * 2.0 * ((pr - mn) / rg - 0.5) + 0.5 * val
        else: val = 0.0
        if val > 0.9999: val = 0.9999
        if val < -0.9999: val = -0.9999
        F[b] = 0.25 * np.log((1 + val) / (1 - val)) + 0.5 * F[b - 1]
        T[b] = F[b - 1]
    F[:length - 1] = np.nan
    return F, T


def fisher_transform(B, length=10):
    """FisherTransform（16947）：主线 Fisher、信号线 Trigger = 前一根 Fisher。"""
    return _fisher(B["h"], B["l"], int(length))


def fatlmacd(B, method=7, length=20, phase=100):
    """FatlMacd（13626）：macd = 收盘 − FATL(收盘)（FATLSeries begin 0）；XMA(T3, 20, curvature 100)，begin = 39。"""
    c = B["c"]; m = c - SM.fatl(c, begin=0)
    return SM.xma(method, m, length, phase, begin=39)


# =====================================================================================
# 各 EA
# =====================================================================================
def X22479(D, c):
    """Exp_TimeZonePivotsOpenSystem_Tm_Plus（mt5 22479，H1）。"""
    tf = "H1"; B = tfbars(D, tf); P = pts(D, B, tf)
    col = tzpivots_colors(B, P, 200, 0); pc = sh(col)
    bo = (col < 2) & (pc > 1); so = (col > 2) & (pc < 3)
    return exp_book(D, B, bo, so, col > 2, col < 2, P, c, "mt5_22479_TZPivotsOpenSys_TmPlus", tf, warm=40, maxhold=720)


@njit(cache=False)
def sim_ts(o, h, l, s, cap, d, e, sl, tp, ts, st):
    """barabashkakvn 式移动止损：多单 价−开仓 > TS+Step 且 止损 < 价−(TS+Step) → 止损移到 价−TS；空单对称（止损为 0 也移）。"""
    for m in range(s, cap):
        if d > 0:
            if sl > 0 and l[m] <= sl: return m, (sl if o[m] > sl else o[m]), 1
            if tp > 0 and h[m] >= tp: return m, (tp if o[m] < tp else o[m]), 2
            if h[m] - e > ts + st and sl < h[m] - (ts + st): sl = h[m] - ts
        else:
            if sl > 0 and h[m] >= sl: return m, (sl if o[m] < sl else o[m]), 1
            if tp > 0 and l[m] <= tp: return m, (tp if o[m] > tp else o[m]), 2
            if e - l[m] > ts + st and (sl > l[m] + ts + st or sl == 0): sl = l[m] + ts
    if cap < len(o): return cap, o[cap], 0
    return len(o) - 1, o[len(o) - 1], 0


def X21956(D, c):
    """Ravi AO（mt5 21956，H1）。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; ao = ao_ind(B); rv = ravi_ind(B["c"], 7, 65)
    with np.errstate(invalid="ignore"):
        buy = (sh(ao) < 0) & (sh(rv) < 0) & (ao > 0) & (rv > 0)
        sell = (sh(ao) > 0) & (sh(rv) > 0) & (ao < 0) & (rv < 0)
    ent = np.where(buy, 1, np.where(sell, -1, 0)); ent[:80] = 0
    o, h, l = D["o"], D["h"], D["l"]; first = B["first"]; nb = len(first); n = len(o); out = []; free_at = 0
    for j in np.flatnonzero(ent):
        if j + 1 >= nb: break
        s = first[j + 1]
        if s < free_at: continue
        d = int(ent[j]); p = P[j]
        if not np.isfinite(p): continue
        e = o[s]; cap = min(s + MAXHOLD_MIN, n)
        m, px, why = sim_ts(o, h, l, s, cap, d, e, e - d * 15 * p, e + d * 45 * p, 5 * p, 5 * p)
        out.append(rec(D, "mt5_21956_RaviAO", c, "H1", s, m, d, e, px, why)); free_at = m if why == 0 else m + 1
    return out


def X16245(D, c):
    """Exp_STLMCandle（mt5 16245，H4）。"""
    tf = "H4"; B = tfbars(D, tf); P = pts(D, B, tf)
    col = stlm_candle_colors(B, 5, 100); pc = sh(col)
    return exp_book(D, B, (col == 2) & (pc < 2), (col == 0) & (pc > 0), col == 0, col == 2, P, c,
                    "mt5_16245_STLMCandle", tf, warm=130)


def X22478(D, c):
    """Exp_Hans_Indicator_Cloud_System_Tm_Plus（mt5 22478，M30）。"""
    tf = "M30"; B = tfbars(D, tf); P = pts(D, B, tf)
    col = hans_colors(B, P, 0, 4, 100); pc = sh(col)
    upc = (col == 0) | (col == 1); dnc = (col == 3) | (col == 4)
    bo = upc & ~((pc == 0) | (pc == 1)); so = dnc & ~((pc == 3) | (pc == 4))
    return exp_book(D, B, bo, so, dnc, upc, P, c, "mt5_22478_HansCloud_TmPlus", tf, warm=100, maxhold=1500)


def X14400(D, c):
    """Exp_MACD-2（mt5 14400，H4，TrendMode=CLOUD）。"""
    tf = "H4"; B = tfbars(D, tf); P = pts(D, B, tf)
    up, dn, _ = macd2_ind(B["c"], 12, 26, 9)
    with np.errstate(invalid="ignore"):
        bs = up > dn; ss = up < dn
        bo = bs & (sh(up) < sh(dn)); so = ss & (sh(up) > sh(dn))
    return exp_book(D, B, bo, so, ss, bs, P, c, "mt5_14400_MACD2_cloud", tf, warm=45)


def X20905(D, c):
    """Exp_CandlesticksBW_Tm（mt5 20905，H4），每天服务器 23:59 平仓。"""
    tf = "H4"; B = tfbars(D, tf); P = pts(D, B, tf)
    col = candlesticks_bw_colors(B); pc = sh(col)
    return exp_book(D, B, (col < 2) & (pc > 1), (col > 3) & (pc < 4), col > 3, col < 2, P, c,
                    "mt5_20905_CandlesticksBW_Tm", tf, warm=45, capf=daily_close_capf(D))


def X15248(D, c):
    """Exp_NRTR_extr（mt5 15248，H1）。"""
    tf = "H1"; B = tfbars(D, tf); P = pts(D, B, tf)
    tu, td, su, sd = nrtr_extr(B, 10)
    bo = su != 0; so = sd != 0
    return exp_book(D, B, bo, so, so | (td != 0), bo | (tu != 0), P, c, "mt5_15248_NRTR_extr", tf, warm=15)


def X18323(D, c):
    """Exp_PercentageCrossover（mt5 18323，H4），每天服务器 23:59 平仓。"""
    tf = "H4"; B = tfbars(D, tf); P = pts(D, B, tf)
    _, col = pct_crossover(B["c"], 1.0); pc = sh(col)
    return exp_book(D, B, (col == 0) & (pc == 1), (col == 1) & (pc == 0), col == 1, col == 0, P, c,
                    "mt5_18323_PercentageCrossover", tf, warm=5, capf=daily_close_capf(D))


def last_arrow_state(buy, sell):
    """往前回溯最近一个箭头的方向（含当根）：+1 买、−1 卖、0 还没有。"""
    st = np.where(buy, 1.0, np.where(sell, -1.0, np.nan))
    return pd.Series(st).ffill().fillna(0).to_numpy()


def X15187(D, c):
    """Exp_BykovTrend（mt5 15187，H1）。"""
    tf = "H1"; B = tfbars(D, tf); P = pts(D, B, tf)
    buy, sell = bykov_arrows(B, 3, 9); stt = last_arrow_state(buy, sell)
    return exp_book(D, B, buy, sell, stt < 0, stt > 0, P, c, "mt5_15187_BykovTrend", tf, warm=20)


def X22117(D, c):
    """Exp_XHullTrend_Digit（mt5 22117，H8）。"""
    tf = "H8"; B = tfbars(D, tf); P = pts(D, B, tf)
    A, S = xhull_digit(B, 10 * P, 20, 5)
    with np.errstate(invalid="ignore"):
        bs = A > S; ss = A < S
        bo = bs & (sh(A) <= sh(S)); so = ss & (sh(A) >= sh(S))
    return exp_book(D, B, bo, so, ss, bs, P, c, "mt5_22117_XHullTrend_Digit", tf, warm=40)


def X15234(D, c):
    """Exp_Stalin（mt5 15234，H1）。"""
    tf = "H1"; B = tfbars(D, tf); P = pts(D, B, tf)
    buy, sell = stalin_arrows(B, P, 14, 21, 17); stt = last_arrow_state(buy, sell)
    return exp_book(D, B, buy, sell, stt < 0, stt > 0, P, c, "mt5_15234_Stalin", tf, warm=30)


def X13588(D, c):
    """Exp_EMA-Crossover_Signal（mt5 13588，H4）。"""
    tf = "H4"; B = tfbars(D, tf); P = pts(D, B, tf)
    buy, sell = ema_cross_signal(B["c"], 5, 6); stt = last_arrow_state(buy, sell)
    return exp_book(D, B, buy, sell, stt < 0, stt > 0, P, c, "mt5_13588_EMACrossoverSignal", tf, warm=20)


def X11372(D, c):
    """Exp_ExchangePrice（mt5 11372，H8）。"""
    tf = "H8"; B = tfbars(D, tf); P = pts(D, B, tf)
    I, S = exchange_price(B["c"], 96, 288)
    with np.errstate(invalid="ignore"):
        bs = I > S; ss = I < S
        bo = bs & (sh(I) <= sh(S)); so = ss & (sh(I) >= sh(S))
    return exp_book(D, B, bo, so, ss, bs, P, c, "mt5_11372_ExchangePrice", tf, warm=295)


def X21001(D, c):
    """Exp_ColorX2MA_X2（mt5 21001）：H6 ColorX2MA 定趋势，M30 ColorX2MA 转色进场。"""
    tf = "M30"; B = tfbars(D, tf); P = pts(D, B, tf); Hb = tfbars(D, "H6")
    trc = htf_map(B, TFMS[tf], Hb, colorx2ma(Hb))
    trend = np.where(trc == 2, -1, np.where(trc == 1, 1, 0))
    col = colorx2ma(B); pc = sh(col)
    bo = (trend > 0) & (pc != 1) & (col == 1); so = (trend < 0) & (pc != 2) & (col == 2)
    return exp_book(D, B, bo, so, trend < 0, trend > 0, P, c, "mt5_21001_ColorX2MA_X2", tf, warm=50)


def X12711(D, c):
    """Exp_ForexProfitBoost_2nb（mt5 12711，H6）。"""
    tf = "H6"; B = tfbars(D, tf); P = pts(D, B, tf)
    u = fpb2nb_up(B["c"], 7, 21); pu = sh(u)
    bs = u == 1; ss = u == 0
    return exp_book(D, B, bs & (pu == 0), ss & (pu == 1), ss, bs, P, c, "mt5_12711_ForexProfitBoost2nb", tf, warm=25)


def X21054(D, c):
    """Exp_ColorXDerivative（mt5 21054，H12）。"""
    tf = "H12"; B = tfbars(D, tf); P = pts(D, B, tf)
    col = xderivative_colors(B, 34, 7, 15); pc = sh(col)
    bo = ((col == 0) & (pc != 0)) | ((col == 3) & ((pc == 4) | (pc == 2)))
    so = ((col == 4) & (pc != 4)) | ((col == 1) & ((pc == 0) | (pc == 2)))
    return exp_book(D, B, bo, so, (col == 1) | (col == 4), (col == 0) | (col == 3), P, c,
                    "mt5_21054_ColorXDerivative", tf, warm=70)


def X16947(D, c):
    """Exp_FisherTransform_X2（mt5 16947）：H6 Fisher 主线/信号线定趋势，M30 Fisher 交叉进场。"""
    tf = "M30"; B = tfbars(D, tf); P = pts(D, B, tf); Hb = tfbars(D, "H6")
    Fh, Th = fisher_transform(Hb, 10)
    with np.errstate(invalid="ignore"):
        tr_ = np.where(Fh < Th, -1.0, np.where(Fh > Th, 1.0, 0.0))
    tr_[np.isnan(Th)] = 0.0
    trend = htf_map(B, TFMS[tf], Hb, tr_)
    F, T = fisher_transform(B, 10)
    with np.errstate(invalid="ignore"):
        bo = (trend > 0) & (sh(F) <= sh(T)) & (F > T); so = (trend < 0) & (sh(F) >= sh(T)) & (F < T)
    return exp_book(D, B, bo, so, trend < 0, trend > 0, P, c, "mt5_16947_FisherTransform_X2", tf, warm=20)


def X13626(D, c):
    """Exp_FatlMacd（mt5 13626，H12）。"""
    tf = "H12"; B = tfbars(D, tf); P = pts(D, B, tf)
    v = fatlmacd(B, 7, 20, 100); v1 = sh(v); v2 = sh(v, 2)
    with np.errstate(invalid="ignore"):
        bs = v1 < v; ss = v1 > v
        bo = bs & (v2 > v1); so = ss & (v2 < v1)
    return exp_book(D, B, bo, so, ss, bs, P, c, "mt5_13626_FatlMacd", tf, warm=45)


FUNCS = [X22479, X21956, X16245, X22478, X14400, X20905, X15248, X18323, X15187, X22117, X15234, X13588,
         X11372, X21001, X12711, X21054, X16947, X13626]
