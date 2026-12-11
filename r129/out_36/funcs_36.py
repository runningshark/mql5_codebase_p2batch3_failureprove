# -*- coding: utf-8 -*-
"""第 36 批：list_36.json 里能翻成规则的 EA（全部是 Kositsin 的 Exp_ 系列）。规则见 rules_36.md，全部 25 个的去留见 triage_36.json。
本批的自定义指标都翻在这里：ADXCrossing（MT5 iADX）、JSatl/JSatlCandle、2pbIdeal1MA/2pbIdeal3MA、FrAMACandle（MT5 iFrAMA）、
XFisher_org_v1、Stopreversal、DEMA_Range_Channel（MT5 iDEMA）、Stochastic_Histogram（MT5 iStochastic）、
Stochastic_Chaikins_Volatility、SilverTrend_CrazyChart、Fractal_RSI、ttm-trend、Daniella、ColorX2MA、ColorJFatl、
SlopeDirectionLine、HLRSign、Dots（NonLagMA）、CandleStop_System、ColorRsiMACD、Ang_Zad_C、Trend_Intensity_Index、
Color_QEMA_Envelopes_Digit_System。Kositsin 的平滑库一律用 smooth.py（SM.xxx 显式调用）。"""
from smooth import *          # 先导入 smooth，再导入 eng，让 eng 的 sma/ema 等同名函数生效；smooth 的版本用 SM.xxx 显式调用
from eng import *
import smooth as SM
import numpy as np
import pandas as pd
from numba import njit


# =====================================================================================
# 小工具（照 out_28 / 前几批的写法）
# =====================================================================================
def stopsP(P, slp, tpp, trp):
    def f(j, d, e):
        p = P[j]
        return (e - d * slp * p) if slp else 0.0, (e + d * tpp * p) if tpp else 0.0, (trp * p) if trp else 0.0
    return f


def no_stops(j, d, e): return 0.0, 0.0, 0.0


def at_open(cond):
    """第 j 根开盘时就能判断的条件 → 放到 j−1 位置（在 j 开盘进）。"""
    return np.r_[cond[1:], np.zeros(1, dtype=np.asarray(cond).dtype)]


def srv_hm(t):
    """服务器时间（UTC+2）一天里的分钟数。"""
    return ((np.asarray(t) + SRV) // MIN) % 1440


def rmin(x, n): return pd.Series(x).rolling(n).min().to_numpy()
def rmax(x, n): return pd.Series(x).rolling(n).max().to_numpy()
def nz(x): return np.nan_to_num(np.asarray(x, float), nan=0.0)
def ffill(x): return pd.Series(np.asarray(x, float)).ffill().bfill().to_numpy()


def run_book2(D, B, ent, exl, exs, stops, mode, coin, ea, tf, maxhold=MAXHOLD_MIN, overlap=False, reent=False, tcap=None):
    """同 eng.run_book，但平多 exl / 平空 exs 是两个独立的布尔数组（同一根可能同时平多和平空）。
    reent=True：信号在 j+1 整根内有效，这根里空仓了就在那一分钟再进，每个信号最多 1 笔。（照抄 out_28）
    tcap(s)：进场分钟 s 的单最晚在哪一分钟（开盘价）强制平仓（按持仓时间/每日时刻平仓的 EA 用）。"""
    o, h, l = D["o"], D["h"], D["l"]; first = B["first"]; nb = len(first); n = len(o); out = []; free_at = 0
    il = np.flatnonzero(exl); isx = np.flatnonzero(exs)
    for j in np.flatnonzero(ent != 0):
        if j + 1 >= nb: break
        s = first[j + 1]; bend = first[j + 2] if j + 2 < nb else n
        if not overlap and s < free_at:
            if not reent or free_at >= bend: continue
            s = free_at
        d = int(ent[j]); arr = il if d > 0 else isx; k = np.searchsorted(arr, j + 1)
        cap = first[arr[k] + 1] if (k < len(arr) and arr[k] + 1 < nb) else n
        cap = min(cap, s + maxhold, n)
        if tcap is not None: cap = min(cap, int(tcap(s)))
        if cap <= s: continue
        sl, tp, trl = stops(j, d, o[s])
        if not (np.isfinite(sl) and np.isfinite(tp) and np.isfinite(trl)): continue
        m, px, why = sim(o, h, l, s, cap, d, o[s], sl, tp, trl, mode, False)
        out.append(rec(D, ea, coin, tf, s, m, d, o[s], px, why)); free_at = m if why == 0 else m + 1
    return out


def exp_book(D, B, bo, so, bc, sc, P, c, ea, tf, warm, slp=100, tpp=200, tcap=None):
    """TradeAlgorithms（Exp_ 系列，净额单仓）：第 j 根收盘的开/平标志，第 j+1 根开盘先平后开；
    同向已有仓不开；止损 1000、止盈 2000 个 5 位点 = 100 / 200 点。开多优先（同根两个开仓标志时先开多，空单被持仓挡住）。"""
    bo = np.asarray(bo, bool); so = np.asarray(so, bool)
    ent = np.where(bo, 1, np.where(so, -1, 0)); ent[:warm] = 0
    return run_book2(D, B, ent, np.asarray(bc, bool), np.asarray(sc, bool), stopsP(P, slp, tpp, 0), 0, c, ea, tf, tcap=tcap)


def duplex_book(D, B, bo, bc, so, sc, P, c, ea, tf, warm, slp=100, tpp=200, tcap=None):
    """多空两个魔术号（对冲账户），多单和空单各自单仓独立管理。"""
    e1 = np.where(np.asarray(bo, bool), 1, 0); e1[:warm] = 0
    e2 = np.where(np.asarray(so, bool), -1, 0); e2[:warm] = 0
    z = np.zeros(len(e1), bool)
    a = run_book2(D, B, e1, np.asarray(bc, bool), z, stopsP(P, slp, tpp, 0), 0, c, ea, tf, tcap=tcap)
    b = run_book2(D, B, e2, z, np.asarray(sc, bool), stopsP(P, slp, tpp, 0), 0, c, ea, tf, tcap=tcap)
    return sorted(a + b, key=lambda r: r["s"])


def last_arrow_book(D, B, P, buy, sell, c, ea, tf, warm):
    """箭头型 Exp_（ADXCrossing / Stopreversal / Daniella / HLRSign 模板）：箭头开仓并平反向；
    当根没有箭头时往回找最近一个箭头，买箭头 → 平空、卖箭头 → 平多（= 平掉和最近箭头反向的仓）。"""
    buy = np.asarray(buy, bool); sell = np.asarray(sell, bool)
    n = len(buy); state = np.zeros(n); s = 0
    for i in range(n):
        if buy[i]: s = 1
        elif sell[i]: s = -1
        state[i] = s
    return exp_book(D, B, buy, sell, state == -1, state == 1, P, c, ea, tf, warm)


def turn_book(D, B, x, y, P, c, ea, tf, warm, tcap=None):
    """「x 上穿 y」型：x[j] > y[j] 且 x[j−1] ≤ y[j−1] → 开多；x > y → 平空；对称开空/平多。"""
    xp, yp = sh(x), sh(y)
    with np.errstate(invalid="ignore"):
        up = x > y; dn = x < y
        bo = up & (xp <= yp); so = dn & (xp >= yp)
    return exp_book(D, B, bo, so, dn, up, P, c, ea, tf, warm, tcap=tcap)


def state_book(D, B, up, dn, P, c, ea, tf, warm, tcap=None):
    """颜色/状态型：up[j] 且 not up[j−1] → 开多；up → 平空；dn 对称。"""
    up = np.asarray(up, bool); dn = np.asarray(dn, bool)
    upp = np.r_[False, up[:-1]]; dnp = np.r_[False, dn[:-1]]
    return exp_book(D, B, up & ~upp, dn & ~dnp, dn, up, P, c, ea, tf, warm, tcap=tcap)


def pts_htf(D, B, k_hours):
    """H6/H8/H12 等 PTS 里没有的周期：1 点 = 最近已收盘 H4（服务器零点对齐）的 ATR14 ÷ 25（GUIDE 第 36 批规定）。
    第 j 根（k_hours 小时）收盘时刻 = t[j] + k·H，取收盘时刻 ≤ 它的最后一根 H4。"""
    H4 = bars(D, 4 * H, SRV); a4 = atr(H4, 14) / PTS["H4"]
    te = B["t"] + k_hours * H
    idx = np.searchsorted(H4["t"] + 4 * H, te, "right") - 1
    return np.where(idx >= 0, a4[np.clip(idx, 0, None)], np.nan)


def B4(D): return bars(D, 4 * H, SRV)        # H4 按服务器零点对齐（MT5 服务器 K 线）


# =====================================================================================
# MT5 内置指标（iADX / iFrAMA / iDEMA / iStochastic / iRSI）
# =====================================================================================
@njit(cache=False)
def adx_mt5(h, l, c, n):
    """MT5 ADX.mq5（不是 Wilder 版）：+DM/−DM 取较大者（相等都置 0），除以 TR×100，再用 EMA(α=2/(n+1)) 平滑，第 0 根为 0。
    返回 +DI、−DI。"""
    m = len(c); pdi = np.zeros(m); mdi = np.zeros(m); pr = 2.0 / (n + 1.0)
    for i in range(1, m):
        tp = h[i] - h[i - 1]; tn = l[i - 1] - l[i]
        if tp < 0: tp = 0.0
        if tn < 0: tn = 0.0
        if tp > tn: tn = 0.0
        elif tp < tn: tp = 0.0
        else:
            tp = 0.0; tn = 0.0
        tr = max(abs(h[i] - l[i]), abs(h[i] - c[i - 1]), abs(l[i] - c[i - 1]))
        pd_ = 100.0 * tp / tr if tr != 0 else 0.0
        nd_ = 100.0 * tn / tr if tr != 0 else 0.0
        pdi[i] = pd_ * pr + pdi[i - 1] * (1 - pr)
        mdi[i] = nd_ * pr + mdi[i - 1] * (1 - pr)
    return pdi, mdi


@njit(cache=False)
def frama_mt5(h, l, price, n):
    """MT5 FrAMA.mq5：N1 = (近 n 根最高−最低)/n，N2 = 再前 n 根的同样量，N3 = 近 2n 根 /(2n)；
    D = (ln(N1+N2) − ln N3)/ln2；α = exp(−4.6(D−1))；FrAMA = α·price + (1−α)·前值。前 2n−1 根 = price。
    （高低用 high/low，与 price 的种类无关）。log 出现非有限值时保留前值。"""
    m = len(price); out = price.copy()
    st = 2 * n - 1
    for i in range(st, m):
        hi1 = h[i]; lo1 = l[i]
        for k in range(i - n + 1, i + 1):
            if h[k] > hi1: hi1 = h[k]
            if l[k] < lo1: lo1 = l[k]
        hi2 = h[i - n]; lo2 = l[i - n]
        for k in range(i - 2 * n + 1, i - n + 1):
            if h[k] > hi2: hi2 = h[k]
            if l[k] < lo2: lo2 = l[k]
        hi3 = max(hi1, hi2); lo3 = min(lo1, lo2)
        n1 = (hi1 - lo1) / n; n2 = (hi2 - lo2) / n; n3 = (hi3 - lo3) / (2.0 * n)
        if n1 + n2 > 0 and n3 > 0:
            d = (np.log(n1 + n2) - np.log(n3)) / np.log(2.0)
            a = np.exp(-4.6 * (d - 1.0))
            out[i] = a * price[i] + (1 - a) * out[i - 1]
        else:
            out[i] = out[i - 1]
    return out


def dema_mt5(x, n):
    """MT5 DEMA.mq5：2·EMA − EMA(EMA)，EMA 从第一根起步（第一值 = 价格），EMA(EMA) 从第 n−1 根起步。"""
    e1 = SM.ema(x, n, begin=0); e2 = SM.ema(e1, n, begin=n - 1)
    return 2 * e1 - e2


def stoch_mt5(B, k, d, sl):
    """MT5 iStochastic（SMA，Low/High）：主线 = 100·Σ(C−LL)/Σ(HH−LL)（slowing 根求和，分母 0 时 100），信号 = SMA_d(主线)。"""
    hh = rmax(B["h"], k); ll = rmin(B["l"], k)
    num = pd.Series(B["c"] - ll).rolling(sl).sum().to_numpy(); den = pd.Series(hh - ll).rolling(sl).sum().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        main = np.where(den == 0, 100.0, 100.0 * num / den)
    return main, sma(main, d)


@njit(cache=False)
def rsi_mt5(x, n):
    """MT5 RSI.mq5：前 n 个差值简单平均起步，之后 Wilder 平滑；第 n 根之前为 0（源码就是 0）。（同 out_29/out_35）"""
    m = len(x); out = np.zeros(m); pos = np.zeros(m); neg = np.zeros(m)
    if m <= n: return out
    sp = 0.0; sn = 0.0
    for i in range(1, n + 1):
        d = x[i] - x[i - 1]
        if d > 0: sp += d
        else: sn -= d
    pos[n] = sp / n; neg[n] = sn / n
    out[n] = 100 - 100 / (1 + pos[n] / neg[n]) if neg[n] != 0 else (100.0 if pos[n] != 0 else 50.0)
    for i in range(n + 1, m):
        d = x[i] - x[i - 1]
        pos[i] = (pos[i - 1] * (n - 1) + (d if d > 0 else 0.0)) / n
        neg[i] = (neg[i - 1] * (n - 1) + (-d if d < 0 else 0.0)) / n
        out[i] = 100 - 100 / (1 + pos[i] / neg[i]) if neg[i] != 0 else (100.0 if pos[i] != 0 else 50.0)
    return out


def PS(B, ipc):
    return SM.price_series(ipc, B["o"], B["h"], B["l"], B["c"])


# =====================================================================================
# 自定义指标
# =====================================================================================
def adxcrossing(B, n=50):
    """ADXCrossing（12830）：MT5 iADX 的 +DI 上穿 −DI（前一根 ≤）→ 买箭头；下穿 → 卖箭头。从第 n+1 根起算。"""
    pdi, mdi = adx_mt5(B["h"], B["l"], B["c"], n)
    pp, mp = sh(pdi), sh(mdi)
    with np.errstate(invalid="ignore"):
        buy = (pdi > mdi) & (pp <= mp); sell = (pdi < mdi) & (pp >= mp)
    buy[:n + 1] = False; sell[:n + 1] = False
    return buy, sell


def jsatl(x, length=5, phase=100):
    """JSatl（16427）：SATL（65 抽头 FIR，SATLSeries begin=0）→ JJMA(length, phase, begin=64)。
    指标循环从第 64 根才开始调用 SATLSeries，环形缓冲里更早的格子是 0 —— 等价于把前 64 根价格当 0 输入（照字面）。"""
    xx = np.asarray(x, float).copy(); xx[:64] = 0.0
    s = SM.satl(xx, begin=0)
    return SM.jjma(s, length, phase, begin=64)


def jsatl_candle(B, length=5, phase=100):
    """JSatlCandle：对开/高/低/收各算 JSatl；颜色 = 2（开 < 收）、0（开 > 收）、1（相等）。"""
    jo = jsatl(PS(B, 2), length, phase); jc = jsatl(PS(B, 1), length, phase)
    with np.errstate(invalid="ignore"):
        col = np.where(jo < jc, 2, np.where(jo > jc, 0, 1))
    col[~(np.isfinite(jo) & np.isfinite(jc))] = 1
    return col


@njit(cache=False)
def _ideal(w1, w2, s1, s0, r1, k):
    """GetIdealMASmooth：s1 = 前一根序列、s0 = 当前、r1 = 前一根结果。dSeries 先乘 k 换成 EURUSD 量级的价格单位（见规则）。"""
    ds = (s0 - s1) * k
    ds2 = ds * ds - 1.0
    return (w1 * (s0 - r1) + r1 + w2 * r1 * ds2) / (1.0 + w2 * ds2)


@njit(cache=False)
def ideal1ma(x, k, p1, p2):
    m = len(x); out = np.full(m, np.nan); w1 = 1.0 / p1; w2 = 1.0 / p2
    out[0] = x[0]
    for i in range(1, m):
        out[i] = _ideal(w1, w2, x[i - 1], x[i], out[i - 1], k[i])
    return out


@njit(cache=False)
def ideal3ma(x, k, px1, px2, py1, py2, pz1, pz2):
    m = len(x); out = np.full(m, np.nan)
    m0 = x[0]; m1 = x[0]; m2 = x[0]
    for i in range(1, m):
        a = _ideal(1.0 / px1, 1.0 / px2, x[i - 1], x[i], m0, k[i])
        b = _ideal(1.0 / py1, 1.0 / py2, m0, a, m1, k[i])
        cc = _ideal(1.0 / pz1, 1.0 / pz2, m1, b, m2, k[i])
        m0 = a; m1 = b; m2 = cc
        out[i] = cc
    return out


def frama_candle(B, n=14):
    """FrAMACandle（14103）：iFrAMA(n) 分别作用在开盘价和收盘价；颜色 2（开 < 收）、0（开 > 收）、1。"""
    fo = frama_mt5(B["h"], B["l"], B["o"].astype(float), n); fc = frama_mt5(B["h"], B["l"], B["c"].astype(float), n)
    return np.where(fo < fc, 2, np.where(fo > fc, 0, 1))


@njit(cache=False)
def _xfisher_core(h, l, price, flen):
    m = len(price); fish = np.full(m, np.nan)
    vp = 0.0; fp = 0.0
    for bar in range(flen + 1, m):
        smax = -1e300; smin = 1e300
        for k in range(flen):
            if h[bar - k] > smax: smax = h[bar - k]
            if l[bar - k] < smin: smin = l[bar - k]
        if smax == smin:
            wpr = 0.0                                    # 源码 smax += _Point，price=smin 时 wpr=0
        else:
            wpr = (price[bar] - smin) / (smax - smin)
        v = (wpr - 0.5) + 0.67 * vp
        den = 1.0 - v
        if den == 0.0:
            res2 = 1.0                                   # 源码会除零（得到 inf）；极罕见，这里当 1
        else:
            res2 = (1.0 + v) / den
        if res2 < 0.0000001: res2 = 1.0
        f = 0.5 * np.log(res2) + 0.5 * fp
        fish[bar] = f
        vp = v; fp = f
    return fish


def xfisher(B, flen=7, method=4, length=5, phase=15, ipc=1):
    """XFisher_org_v1（22909）：Fisher（value = (wpr−0.5) + 0.67·前值，不夹到 ±0.999）→ XMA(method, length, phase, begin=flen+1)。
    触发线 = 前一根指标值。"""
    fish = _xfisher_core(B["h"], B["l"], PS(B, ipc), flen)
    ind = SM.xma(method, fish, length, phase, begin=flen + 1)
    return ind, sh(ind)


@njit(cache=False)
def _stopreversal(price, npips, start):
    m = len(price); buy = np.zeros(m, np.bool_); sell = np.zeros(m, np.bool_); prev = 0.0
    for i in range(start, m):
        p = price[i]; pp = price[i - 1]
        if p == prev: ts = prev
        elif pp < prev and p < prev: ts = min(prev, p * (1 + npips))
        elif pp > prev and p > prev: ts = max(prev, p * (1 - npips))
        elif p > prev: ts = p * (1 - npips)
        else: ts = p * (1 + npips)
        if p > ts and pp < prev and prev != 0: buy[i] = True
        if p < ts and pp > prev and prev != 0: sell[i] = True
        prev = ts
    return buy, sell


def stopreversal(B, npips=0.004, ipc=1):
    """Stopreversal（18942）：价格百分比跟踪止损线（0.4%）翻转：价格由线下翻到线上 → 买箭头，反之卖箭头。从第 16 根起算，PREV 初值 0。"""
    return _stopreversal(PS(B, ipc), npips, 16)


def range_channel_color(B, up_line, dn_line):
    """DEMA_Range_Channel / CandleStop_System 的颜色缓冲：默认 4；收 > 上线 → 3（阳/平）或 2（阴）；收 < 下线 → 0（阴/平）或 1（阳）。"""
    o, c = B["o"], B["c"]; col = np.full(len(c), 4)
    with np.errstate(invalid="ignore"):
        u = c > up_line; d = c < dn_line
    col = np.where(u, np.where(c >= o, 3, 2), col)
    col = np.where(d, np.where(c <= o, 0, 1), col)
    return col


def stoch_chaikin_vol(B, P, m1=0, l1=10, ph1=15, stoc=5, m2=4, l2=5, ph2=15):
    """Stochastic_Chaikins_Volatility（18040）：cv = XMA1(高−低)（SMA 10，begin=1）；最近 stoc 根（含当根）cv 的随机值
    (cv − min)/max(max−min, _Point)；再 XMA2（JJMA 5, 相位 15, begin = GetStartBars(SMA,10)+5+1 = 16）×100。触发线 = 前一根。
    _Point 按 0.1 个 4 位点（5 位报价的 1 个 point）。"""
    cv = SM.xma(m1, B["h"] - B["l"], l1, ph1, begin=1)
    hh = rmax(cv, stoc); ll = rmin(cv, stoc)
    with np.errstate(invalid="ignore"):
        v = (cv - ll) / np.maximum(hh - ll, ffill(P) * 0.1)
    b2 = SM.get_start_bars(m1, l1, ph1) + stoc + 1
    v = nz(v)
    ind = 100 * SM.xma(m2, v, l2, ph2, begin=b2)
    return ind, sh(ind)


def silvertrend_crazy(B, ssp=7, kmax=50.6):
    """SilverTrend_CrazyChart（20885）：A = SsMax − (SsMax−SsMin)·Kmax/100（最近 ssp 根含当根）；
    缓冲 1（B）在第 i 根 = 第 i−(ssp+1) 根的 A（源码 ExtBBuffer[bar−SSP−1]=smax，序列下标往新的方向写，等于滞后 ssp+1 根，不偷看）。"""
    hh = rmax(B["h"], ssp); ll = rmin(B["l"], ssp)
    a = hh - (hh - ll) * kmax / 100.0
    return a, sh(a, ssp + 1)


@njit(cache=False)
def fractal_rsi(x, e, ns):
    """Fractal_RSI（16938）：最近 e 根价格归一化后的折线长度 → 分形维数 fdi → Hurst → speed = round(ns·(1/(2−fdi))/2)，
    再算 speed 根的简单 RSI（涨跌各自简单平均）。speed 超过可用根数时为空。"""
    m = len(x); out = np.full(m, np.nan); g = e - 1; LOG2 = np.log(2.0)
    for idx in range(max(e, ns), m):
        pmax = 0.0; pmin = 9999999999.0
        for i in range(idx - e + 1, idx + 1):
            if x[i] > pmax: pmax = x[i]
            if x[i] < pmin: pmin = x[i]
        length = 0.0; prior = 0.0
        for k in range(0, g + 1):
            if pmax - pmin > 0.0:
                diff = (x[idx - k] - pmin) / (pmax - pmin)
                if k > 0:
                    length += np.sqrt((diff - prior) ** 2 + 1.0 / (e * e))
                prior = diff
        if length > 0.0:
            fdi = 1.0 + (np.log(length) + LOG2) / np.log(2.0 * g)
        else:
            fdi = 0.0
        hurst = 2 - fdi
        if hurst == 0.0: continue
        beta = (1.0 / hurst) / 2.0
        sp = int(np.round(ns * beta))
        if sp <= 0 or idx < sp + 1: continue          # 源码：index<period → EMPTY_VALUE；period≤0 会除零，这里当空
        sP = 0.0; sN = 0.0
        for k in range(sp):
            d = x[idx - k] - x[idx - k - 1]
            if d > 0: sP += d
            else: sN -= d
        pos = sP / sp; neg = sN / sp
        if neg != 0: out[idx] = 100.0 - 100.0 / (1.0 + pos / neg)
        elif pos != 0: out[idx] = 100.0
        else: out[idx] = 50.0
    return out


@njit(cache=False)
def ttm_trend(o, h, l, c, comp):
    """ttm-trend（17654）：Heikin-Ashi（haOpen = (前 haOpen + 前 haClose)/2，haClose = OHLC/4，第 2 根起步 haOpen = Open）。
    颜色：HA 阳 → 4（K 线阳/平）或 3（K 线阴）；HA 阴 → 0（K 线阴）或 1（K 线阳/平）；HA 平 → 2。
    再看前 1..comp−1 根：若当根 HA 实体完全落在第 k 根 HA 实体内（含边界），颜色改成第 k 根的颜色（找到第一个就停）。"""
    m = len(c); hao = np.zeros(m); hac = np.zeros(m); col = np.zeros(m)
    st = 2
    hao[st] = o[st]; hac[st] = (o[st] + h[st] + l[st] + c[st]) / 4.0
    for i in range(st + 1, m):
        hao[i] = (hao[i - 1] + hac[i - 1]) / 2.0
        hac[i] = (o[i] + h[i] + l[i] + c[i]) / 4.0
        if i < st + comp: continue
        clr = 2
        if hac[i] > hao[i]:
            clr = 4 if o[i] <= c[i] else 3
        if hac[i] < hao[i]:
            clr = 0 if o[i] > c[i] else 1
        for k in range(1, comp):
            HH = max(hao[i - k], hac[i - k]); LL = min(hao[i - k], hac[i - k])
            if hao[i] <= HH and hao[i] >= LL and hac[i] <= HH and hac[i] >= LL:
                clr = int(col[i - k]); break
        col[i] = clr
    return col


def daniella(B, n=15):
    """Daniella（19501）：ATR(n) 在 j−1 是局部低点（j−1 < j−2 且 j > j−1）时，阳线 → 买箭头、阴线 → 卖箭头。"""
    a = atr(B, n); ap, ap2 = sh(a), sh(a, 2)
    with np.errstate(invalid="ignore"):
        turn = (a > ap) & (ap < ap2)
    return turn & (B["c"] > B["o"]), turn & (B["c"] < B["o"])


def color_x2ma(B, m1=0, l1=12, ph1=15, m2=4, l2=5, ph2=15, ipc=1):
    """ColorX2MA（16665）：x1 = XMA(m1,l1,begin 0)，x2 = XMA(m2,l2, begin=GetStartBars(m1,l1,ph1))；颜色 1 上升、2 下降、0 持平。"""
    x1 = SM.xma(m1, PS(B, ipc), l1, ph1, begin=0)
    x2 = SM.xma(m2, x1, l2, ph2, begin=SM.get_start_bars(m1, l1, ph1))
    p = sh(x2)
    with np.errstate(invalid="ignore"):
        col = np.where(p < x2, 1, np.where(p > x2, 2, 0))
    col[:SM.get_start_bars(m1, l1, ph1) + SM.get_start_bars(m2, l2, ph2) + 1] = 0
    return col


def color_jfatl(B, length=5, phase=100, ipc=1):
    """ColorJFatl（16665）：FATL（39 抽头，从第 38 根）→ JJMA(length, phase, begin=38)；颜色 2 上升、0 下降、1 持平（从第 39 根）。"""
    f = SM.fatl(PS(B, ipc), begin=0)
    j = SM.jjma(f, length, phase, begin=38)
    p = sh(j)
    with np.errstate(invalid="ignore"):
        col = np.where(p < j, 2, np.where(p > j, 0, 1))
    col[:39] = 1
    return col


def slope_direction_line(B, m1=3, l1=12, ph1=15, m2=0, ph2=15, ipc=1):
    """SlopeDirectionLine（11254）：line = 2·XMA(m1, l1/2) − XMA(m1, l1)（Hull 式，LWMA），再 XMA(m2, int(sqrt l1), begin=GetStartBars(m1,l1))。
    颜色 2 上升、0 下降、1 持平。"""
    x = PS(B, ipc); lx = int(l1 / 2); lr = int(max(np.sqrt(l1), 1))
    a = SM.xma(m1, x, l1, ph1, begin=0); b = SM.xma(m1, x, lx, ph1, begin=0)
    line = 2 * b - a
    mr = SM.get_start_bars(m1, l1, ph1)
    xl = SM.xma(m2, line, lr, ph2, begin=mr)
    p = sh(xl)
    with np.errstate(invalid="ignore"):
        col = np.where(p < xl, 2, np.where(p > xl, 0, 1))
    col[:mr + SM.get_start_bars(m2, lr, ph2)] = 1
    return col


def hlrsign(B, rng=40, up=80, dn=20, mode_out=True):
    """HLRSign（12573）：HLR = 100·(中价 − 最近 rng 根最低)/(最高 − 最低)（含当根，区间 0 时 HLR=0）。
    MODE_OUT：HLR 由 ≥ up 跌到 < up → 卖箭头；由 ≤ dn 升到 > dn → 买箭头。从第 100 根（ATR100 的 min_rates）起算。"""
    hh = rmax(B["h"], rng); ll = rmin(B["l"], rng); hl = hh - ll; mp = (B["h"] + B["l"]) / 2
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(hl != 0, 100.0 * (mp - ll) / np.where(hl == 0, 1, hl), 0.0)
    r1 = sh(r)
    st = max(rng + 1, 100)
    r1[st] = 0.0                                          # 源码 HLR1 初值 0
    with np.errstate(invalid="ignore"):
        if mode_out:
            sell = (r < up) & (r1 >= up); buy = (r > dn) & (r1 <= dn)
        else:
            buy = (r > up) & (r1 <= up); sell = (r < dn) & (r1 >= dn)
    buy[:st] = False; sell[:st] = False
    return buy, sell


def dots_weights(length=10):
    Coeff = 3 * np.pi; Phase = length - 1; Cycle = 4; Len = int(length * Cycle + Phase)
    Res1 = 1.0 / (Phase - 1); Res2 = (2.0 * Cycle - 1.0) / (Cycle * length - 1.0)
    w = np.zeros(Len); t = 0.0
    for i in range(Len):
        g = 1.0 / (Coeff * t + 1)
        if t <= 0.5: g = 1.0
        w[i] = g * np.cos(np.pi * t)
        if t < 1: t += Res1
        elif t < Len - 1: t += Res2
    return w, Len


@njit(cache=False)
def _dots_color(ma, start, c_init):
    m = len(ma); col = np.zeros(m); prev = c_init; clr = 0
    for i in range(start, m):
        cur = ma[i]
        if cur - prev > 0: clr = 0
        elif prev - cur > 0: clr = 1
        col[i] = clr                                      # 相等时沿用上一次的颜色（源码 clr 未初始化、跨循环保留）
        prev = cur
    return col


def dots(B, length=10, ipc=1):
    """Dots（14270，NonLagMA）：固定权重 FIR（权重 = g·cos(πt)，Len = 4·length + length−1 = 49），MA = Σw·p / |Σw|；
    颜色 0 上升、1 下降（Filter=0）。第 Len 根的前值 = 收盘价。"""
    w, Len = dots_weights(length)
    x = PS(B, ipc)
    W = np.lib.stride_tricks.sliding_window_view(x, Len)[:, ::-1]      # 每行：x[i], x[i−1], ..., x[i−Len+1]
    ma = np.full(len(x), np.nan); ma[Len - 1:] = W @ w / abs(w.sum())
    st = Len + 1
    col = _dots_color(ma, st, B["c"][st - 1])
    return col


def candlestop(B, up_per=5, up_sh=5, dn_per=5, dn_sh=5):
    """CandleStop_System（21541）：上线 = 第 j−up_sh … j−up_sh−up_per+1 根的最高，下线同理用最低。"""
    hh = sh(rmax(B["h"], up_per), up_sh); ll = sh(rmin(B["l"], dn_per), dn_sh)
    return hh, ll


def color_rsi_macd(B, rsi_n=14, meth=7, fast=12, slow=26, xph=100, smeth=4, sig=9, sph=100):
    """ColorRsiMACD（15753）：r = MT5 RSI(14)；fast = XMA(T3,12,100)(r)；slow = XMA(T3,26,100)(fast)（源码对 fast 再平滑，不是对 r，照抄）；
    MACD = fast − slow；信号线 = XMA(JJMA,9,100)(MACD)。begin 依次 14、14+GetStartBars(T3)=14、14。"""
    r = rsi_mt5(B["c"].astype(float), rsi_n)
    b1 = rsi_n; b2 = b1 + SM.get_start_bars(meth, fast, xph); b3 = b2 + SM.get_start_bars(meth, slow, xph)
    f = SM.xma(meth, r, fast, xph, begin=b1)
    s = SM.xma(meth, f, slow, xph, begin=b2)
    macd_ = f - s
    sg = SM.xma(smeth, macd_, sig, sph, begin=b3)
    return macd_, sg


@njit(cache=False)
def ang_zad_c(price, ki):
    """Ang_Zad_C（21439）：z 只在「价 > z 且上涨」或「价 < z 且下跌」时向价格靠近 1/ki；z2 在「价 > z2 且下跌」或「价 < z2 且上涨」时靠近。
    初值都 = 第 2 根价格（源码 z_prev=price[first]，first=2），从第 2 根起算。"""
    m = len(price); z = np.full(m, np.nan); z2 = np.full(m, np.nan)
    if m < 3: return z, z2
    zz = price[2]; zz2 = price[2]
    for i in range(2, m):
        p = price[i]; pp = price[i - 1]
        if p > zz and p > pp: zz = zz + (p - zz) / ki
        if p < zz and p < pp: zz = zz + (p - zz) / ki
        if p > zz2 and p < pp: zz2 = zz2 + (p - zz2) / ki
        if p < zz2 and p > pp: zz2 = zz2 + (p - zz2) / ki
        z[i] = zz; z2[i] = zz2
    return z, z2


def tii(B, m1=0, l1=60, ph1=15, m2=0, l2=30, ph2=100, ipc=1, hi=80, lo=20):
    """Trend_Intensity_Index（21828）：偏离 = 价 − SMA60；Up/Dn 分别取正/负部分；pos/neg = SMA30（begin=GetStartBars(SMA,60)=60）；
    TII = 100·pos/(pos+neg)（和为 0 时 100），夹到 0..100。颜色 0（> hi）、2（< lo）、1。"""
    x = PS(B, ipc); xm = SM.xma(m1, x, l1, ph1, begin=0)
    with np.errstate(invalid="ignore"):
        up = nz(np.where(x > xm, x - xm, 0.0)); dn = nz(np.where(x < xm, xm - x, 0.0))
    b = SM.get_start_bars(m1, l1, ph1)
    ps = SM.xma(m2, up, l2, ph2, begin=b); ng = SM.xma(m2, dn, l2, ph2, begin=b)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(ps + ng != 0, 100.0 * ps / np.where(ps + ng == 0, 1, ps + ng), 100.0)
    v = np.clip(v, 0, 100)
    with np.errstate(invalid="ignore"):
        col = np.where(v > hi, 0, np.where(v < lo, 2, 1))
    col[:b + SM.get_start_bars(m2, l2, ph2)] = 1
    col[~np.isfinite(ps + ng)] = 1
    return col


def qema_env_color(B, P, ema_len=50.01, dev=0.1, shift=1, digit=2, ipc=1):
    """Color_QEMA_Envelopes_Digit_System（18746）：五级 EMA(50.01)（begin 0..4）合成 QEMA = 5e1−10e2+10e3−5e4+e5；
    按 _Point·10^Digit（5 位报价 100 point = 10 个 4 位点）取整；上/下轨 = QEMA·(1 ± dev%)。
    颜色：收 > 上轨[j−shift] → 4（阳/平）或 3（阴）；收 < 下轨[j−shift] → 0（阴）或 1（阳/平）；否则 2。"""
    x = PS(B, ipc); r = [x]
    for k in range(5):
        r.append(SM.ema(r[-1], ema_len, begin=k))
    q = 5 * r[1] - 10 * r[2] + 10 * r[3] - 5 * r[4] + r[5]
    g = 10.0 * ffill(P)                                   # 10 个 4 位点
    q = g * np.round(q / g)
    up = (1 + dev / 100.0) * q; dn = (1 - dev / 100.0) * q
    upp, dnp = sh(up, shift), sh(dn, shift)
    o, c = B["o"], B["c"]; col = np.full(len(c), 2)
    with np.errstate(invalid="ignore"):
        u = c - upp > 0; d = c - dnp < 0
    col = np.where(u, np.where(o - c <= 0, 4, 3), col)
    col = np.where(d, np.where(o - c > 0, 0, 1), col)
    return col


# =====================================================================================
# 各 EA
# =====================================================================================
def X12830(D, c):
    """Exp_ADXCrossing（mt5 12830，H1）：ADXCrossing(50) 箭头，最近箭头反向平仓。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; buy, sell = adxcrossing(B, 50)
    return last_arrow_book(D, B, P, buy, sell, c, "mt5_12830_Exp_ADXCrossing", "H1", 60)


def X16427(D, c):
    """Exp_JSatlCandle（mt5 16427，H4）：JSatlCandle(5,100) 颜色变 2 开多、变 0 开空；颜色 2 平空、0 平多。"""
    B = B4(D); P = atr(B, 14) / PTS["H4"]; col = jsatl_candle(B, 5, 100)
    return state_book(D, B, col == 2, col == 0, P, c, "mt5_16427_Exp_JSatlCandle", "H4", 200)


def X16958(D, c):
    """Exp_2pbIdealMA_ReOpen（mt5 16958，H4）：2pbIdeal1MA(10,10) 上穿 2pbIdeal3MA(10×6) 开多（前一根严格 <），在上方平空；对称。加仓部分省略。"""
    B = B4(D); P = atr(B, 14) / PTS["H4"]; x = B["c"].astype(float)
    k = 0.0001 / ffill(P)                                  # 价格差换成 EURUSD 量级（1 个 4 位点 = 0.0001）
    m1 = ideal1ma(x, k, 10.0, 10.0); m3 = ideal3ma(x, k, 10.0, 10.0, 10.0, 10.0, 10.0, 10.0)
    p1, p3 = sh(m1), sh(m3)
    with np.errstate(invalid="ignore"):
        up = m1 > m3; dn = m1 < m3
        bo = up & (p1 < p3); so = dn & (p1 > p3)
    return exp_book(D, B, bo, so, dn, up, P, c, "mt5_16958_Exp_2pbIdealMA_ReOpen", "H4", 30)


def X14103(D, c):
    """Exp_FrAMACandle（mt5 14103，H4）：FrAMA(14) 开盘价版 vs 收盘价版的颜色，同 JSatlCandle 规则。"""
    B = B4(D); P = atr(B, 14) / PTS["H4"]; col = frama_candle(B, 14)
    return state_book(D, B, col == 2, col == 0, P, c, "mt5_14103_Exp_FrAMACandle", "H4", 40)


def X22909(D, c):
    """Exp_XFisher_org_v1（mt5 22909，H4）：XFisher(7, JJMA 5, 15) 由降转升开多（指标 > 前值 且 前值 ≤ 再前值），升 → 平空；对称。"""
    B = B4(D); P = atr(B, 14) / PTS["H4"]; ind, trg = xfisher(B, 7, 4, 5, 15, 1)
    return turn_book(D, B, ind, trg, P, c, "mt5_22909_Exp_XFisher_org_v1", "H4", 50)


def X18942(D, c):
    """Exp_Stopreversal（mt5 18942，H4）：Stopreversal(0.4%) 箭头，最近箭头反向平仓。"""
    B = B4(D); P = atr(B, 14) / PTS["H4"]; buy, sell = stopreversal(B, 0.004, 1)
    return last_arrow_book(D, B, P, buy, sell, c, "mt5_18942_Exp_Stopreversal", "H4", 25)


def X21558(D, c):
    """Exp_DEMA_Range_Channel_Tm_Plus（mt5 21558，H8）：收盘突破 DEMA(高,14) 上方的颜色出现 → 开多；跌破 DEMA(低,14) → 开空；持仓最多 1920 分钟。"""
    B = bars(D, 8 * H, SRV); P = pts_htf(D, B, 8)
    col = range_channel_color(B, dema_mt5(B["h"].astype(float), 14), dema_mt5(B["l"].astype(float), 14))
    col[:31] = 4
    return state_book(D, B, (col == 2) | (col == 3), (col == 0) | (col == 1), P, c,
                      "mt5_21558_Exp_DEMA_Range_Channel_Tm_Plus", "H8", 32, tcap=lambda s: s + 1920)


def X14981(D, c):
    """Exp_Stochastic_Histogram（mt5 14981，H4，TMode=Cross）：Stoch(5,3,3) 主线上穿信号线开多、主线在上平空；对称。"""
    B = B4(D); P = atr(B, 14) / PTS["H4"]; m, s = stoch_mt5(B, 5, 3, 3)
    return turn_book(D, B, m, s, P, c, "mt5_14981_Exp_Stochastic_Histogram", "H4", 20)


def X18040(D, c):
    """Exp_Stochastic_Chaikins_Volatility（mt5 18040，H4）：指标由降转升开多、升 → 平空；对称。"""
    B = B4(D); P = atr(B, 14) / PTS["H4"]; ind, trg = stoch_chaikin_vol(B, P)
    return turn_book(D, B, ind, trg, P, c, "mt5_18040_Exp_Stochastic_Chaikins_Volatility", "H4", 60)


def X20885(D, c):
    """Exp_SilverTrend_CrazyChart（mt5 20885，H1）：A 上穿它自己滞后 8 根的值开多、A > B 平空；对称。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; a, b = silvertrend_crazy(B, 7, 50.6)
    return turn_book(D, B, a, b, P, c, "mt5_20885_Exp_SilverTrend_CrazyChart", "H1", 25)


def X16938(D, c):
    """Exp_Fractal_RSI（mt5 16938，H4，DIRECT）：Fractal_RSI 上穿 40 → 开多并平空；下穿 60 → 开空并平多（只在穿越那根平）。"""
    B = B4(D); P = atr(B, 14) / PTS["H4"]; r = fractal_rsi(B["c"].astype(float), 30, 30); rp = sh(r)
    with np.errstate(invalid="ignore"):
        bo = (r > 40) & (rp <= 40); so = (r < 60) & (rp >= 60)
    return exp_book(D, B, bo, so, so, bo, P, c, "mt5_16938_Exp_Fractal_RSI", "H4", 40)


def X17654(D, c):
    """Exp_ttm-trend_ReOpen（mt5 17654，H4）：ttm-trend(6) 颜色进入 {1,4} 开多、{1,4} 平空；进入 {0,3} 开空、{0,3} 平多。加仓省略。"""
    B = B4(D); P = atr(B, 14) / PTS["H4"]; col = ttm_trend(B["o"], B["h"], B["l"], B["c"], 6)
    return state_book(D, B, (col == 1) | (col == 4), (col == 0) | (col == 3), P, c, "mt5_17654_Exp_ttm-trend_ReOpen", "H4", 20)


def X19501(D, c):
    """Exp_Daniella（mt5 19501，H1）：Daniella(ATR 15) 箭头，最近箭头反向平仓。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; buy, sell = daniella(B, 15)
    return last_arrow_book(D, B, P, buy, sell, c, "mt5_19501_Exp_Daniella", "H1", 25)


def X16665(D, c):
    """Exp_X2MA_JFatl（mt5 16665，趋势 H4 ColorX2MA，进场 M30 ColorJFatl）：趋势升 且 JFatl 颜色刚变 2 → 开多；趋势降 → 平多；对称。"""
    BH = B4(D); colT = color_x2ma(BH, 0, 12, 15, 4, 5, 15, 1)
    trend = np.where(colT == 1, 1, np.where(colT == 2, -1, 0))
    B = bars(D, 30 * MIN); P = atr(B, 14) / PTS["M30"]
    k = np.searchsorted(BH["t"] + 4 * H, B["t"] + 30 * MIN, "right") - 1
    tr_ = np.where(k >= 0, trend[np.clip(k, 0, None)], 0); tr_[k < 60] = 0
    col = color_jfatl(B, 5, 100, 1); cp = sh(col.astype(float))
    bo = (tr_ > 0) & (col == 2) & (cp < 2); so = (tr_ < 0) & (col == 0) & (cp > 0)
    return exp_book(D, B, bo, so, tr_ < 0, tr_ > 0, P, c, "mt5_16665_Exp_X2MA_JFatl", "M30", 80)


def X11254(D, c):
    """Exp_SlopeDirectionLine（mt5 11254，H4）：SlopeDirectionLine(LWMA 12, SMA 3) 颜色刚变 2 开多、2 平空；刚变 0 开空、0 平多。"""
    B = B4(D); P = atr(B, 14) / PTS["H4"]; col = slope_direction_line(B, 3, 12, 15, 0, 15, 1)
    return state_book(D, B, col == 2, col == 0, P, c, "mt5_11254_Exp_SlopeDirectionLine", "H4", 20)


def X12573(D, c):
    """Exp_HLRSign（mt5 12573，H1，MODE_OUT）：HLR(40) 离开超买/超卖区的箭头，最近箭头反向平仓。"""
    B = bars(D, H); P = atr(B, 14) / PTS["H1"]; buy, sell = hlrsign(B, 40, 80, 20, True)
    return last_arrow_book(D, B, P, buy, sell, c, "mt5_12573_Exp_HLRSign", "H1", 105)


def X14270(D, c):
    """Exp_Dots（mt5 14270，H4）：Dots(10) 颜色由 1 变 0 开多、0 平空；由 0 变 1 开空、1 平多。"""
    B = B4(D); P = atr(B, 14) / PTS["H4"]; col = dots(B, 10, 1); cp = sh(col)
    bo = (col == 0) & (cp == 1); so = (col == 1) & (cp == 0)
    return exp_book(D, B, bo, so, col == 1, col == 0, P, c, "mt5_14270_Exp_Dots", "H4", 55)


def X21541(D, c):
    """Exp_CandleStop_System_Tm_Plus（mt5 21541，H8）：收盘突破前 5..9 根最高 → 开多；跌破前 5..9 根最低 → 开空；持仓最多 1920 分钟。"""
    B = bars(D, 8 * H, SRV); P = pts_htf(D, B, 8); hh, ll = candlestop(B, 5, 5, 5, 5)
    col = range_channel_color(B, hh, ll); col[:11] = 4
    return state_book(D, B, (col == 2) | (col == 3), (col == 0) | (col == 1), P, c,
                      "mt5_21541_Exp_CandleStop_System_Tm_Plus", "H8", 15, tcap=lambda s: s + 1920)


def X15753(D, c):
    """Exp_ColorRsiMACD（mt5 15753，H4，MACDdisposition）：RSI-MACD 上穿信号线开多、在上平空；对称。"""
    B = B4(D); P = atr(B, 14) / PTS["H4"]; m, s = color_rsi_macd(B)
    return turn_book(D, B, m, s, P, c, "mt5_15753_Exp_ColorRsiMACD", "H4", 80)


def X21439(D, c):
    """Exp_Ang_Zad_C_Tm_MMRec（mt5 21439，H12）：Ang_Zad_C(4.000001) z 上穿 z2 开多、z < z2 平多；对称；
    交易时段 0:00–23:59 → 每天服务器 23:59 那分钟平掉所有持仓。多空两个魔术号。"""
    B = bars(D, 12 * H, SRV); P = pts_htf(D, B, 12); z, z2 = ang_zad_c(PS(B, 1), 4.000001)
    hm = srv_hm(D["t"]); e59 = np.flatnonzero(hm == 1439); n = len(D["t"])
    def tcap(s):
        k = np.searchsorted(e59, s)
        return e59[k] if k < len(e59) else n
    zp, z2p = sh(z), sh(z2)
    with np.errstate(invalid="ignore"):
        up = z > z2; dn = z < z2
        bo = up & (zp <= z2p); so = dn & (zp >= z2p)
    return duplex_book(D, B, bo, dn, so, up, P, c, "mt5_21439_Exp_Ang_Zad_C_Tm_MMRec", "H12", 5, tcap=tcap)


def X21828(D, c):
    """Exp_Trend_Intensity_Index（mt5 21828，H4）：TII(60,30) 进入 > 80 开多、> 80 平空；进入 < 20 开空、< 20 平多。"""
    B = B4(D); P = atr(B, 14) / PTS["H4"]; col = tii(B)
    return state_book(D, B, col == 0, col == 2, P, c, "mt5_21828_Exp_Trend_Intensity_Index", "H4", 95)


def X18746(D, c):
    """Exp_Color_QEMA_Envelopes_Digit_System（mt5 18746，H4）：收盘突破上一根 QEMA 包络上轨（0.1%）开多、在上方平空；对称。"""
    B = B4(D); P = atr(B, 14) / PTS["H4"]; col = qema_env_color(B, P)
    col[:30] = 2
    return state_book(D, B, col > 2, col < 2, P, c, "mt5_18746_Exp_Color_QEMA_Envelopes_Digit_System", "H4", 30)


FUNCS = [X12830, X16427, X16958, X14103, X22909, X18942, X21558, X14981, X18040, X20885, X16938, X17654,
         X19501, X16665, X11254, X12573, X14270, X21541, X15753, X21439, X21828, X18746]
