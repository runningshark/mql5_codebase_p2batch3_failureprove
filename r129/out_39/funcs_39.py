# -*- coding: utf-8 -*-
"""第 39 批：list_39.json 里能翻成规则的 EA（含它们用到的自定义指标）。规则见 rules_39.md，25 个的去留见 triage_39.json。
本批全部是 Kositsin 的 Exp_ 系列（TradeAlgorithms.mqh，净额账户；Duplex / 多 magic 的按多空独立两本账）。
自定义指标每个翻成一个 ind_* 函数；Kositsin 平滑库用 smooth.py（SM.xma / SM.fatl / SM.sma / SM.lwma），不自己重写。
BykovTrend_V2、ColorX2MA、BrainTrend2_V2、AbsolutelyNoLagLwma 四个指标与第 32/33 批（21216、21363）同源同文，
照抄那两批的翻译以保持一致。"""
from smooth import *          # 先导入 smooth，再导入 eng，让 eng 的 sma/ema 等同名函数生效；smooth 的平滑用 SM.xxx 调
import smooth as SM
from eng import *
import numpy as np
import pandas as pd
from numba import njit


# =====================================================================================
# 小工具
# =====================================================================================
def stopsP(P, slp, tpp, trp):
    def f(j, d, e):
        p = P[j]
        return (e - d * slp * p) if slp else 0.0, (e + d * tpp * p) if tpp else 0.0, (trp * p) if trp else 0.0
    return f


def at_open(cond):
    """第 j 根开盘时就能判断的条件 → 放到 j−1 位置（在 j 开盘进）。"""
    return np.r_[cond[1:], False]


def nz(x): return np.nan_to_num(np.asarray(x, float), nan=0.0)
def rmax(x, n): return pd.Series(x).rolling(n).max().to_numpy()
def rmin(x, n): return pd.Series(x).rolling(n).min().to_numpy()


def prev(x, k=1):
    """x 的前 k 根（第 j 根位置放 x[j−k]）；布尔数组前面补 False。"""
    x = np.asarray(x)
    if x.dtype == bool:
        return np.r_[np.zeros(k, bool), x[:-k]]
    return sh(x.astype(float), k)


def run_book2(D, B, ent, exl, exs, stops, mode, coin, ea, tf, maxhold=MAXHOLD_MIN, overlap=False):
    """同 eng.run_book，但平多 exl / 平空 exs 是两个独立的布尔数组（同一根可能同时平多和平空）。
    第 j 根收盘出信号，第 j+1 根开盘先平后开（平仓那一分钟可以进新单）。"""
    o, h, l = D["o"], D["h"], D["l"]; first = B["first"]; nb = len(first); n = len(o); out = []; free_at = 0
    il = np.flatnonzero(exl); isx = np.flatnonzero(exs)
    for j in np.flatnonzero(ent != 0):
        if j + 1 >= nb: break
        s = first[j + 1]
        if not overlap and s < free_at: continue
        d = int(ent[j]); arr = il if d > 0 else isx; k = np.searchsorted(arr, j + 1)
        cap = first[arr[k] + 1] if (k < len(arr) and arr[k] + 1 < nb) else n
        cap = min(cap, s + maxhold, n)
        if cap <= s: continue
        sl, tp, trl = stops(j, d, o[s])
        if not (np.isfinite(sl) and np.isfinite(tp) and np.isfinite(trl)): continue
        m, px, why = sim(o, h, l, s, cap, d, o[s], sl, tp, trl, mode, False)
        out.append(rec(D, ea, coin, tf, s, m, d, o[s], px, why)); free_at = m if why == 0 else m + 1
    return out


TFMS = {"M30": 30 * MIN, "H1": H, "H2": 2 * H, "H4": 4 * H, "H6": 6 * H, "H8": 8 * H, "H12": 12 * H}


def tf_bars(D, tf):
    """M30/H1/H4 照统一做法；H2/H6/H8/H12（MT5 按服务器零点对齐）用 bars(D, k·H, SRV)。"""
    if tf in ("H2", "H6", "H8", "H12"):
        return bars(D, TFMS[tf], SRV)
    return bars(D, TFMS[tf])


def tf_points(D, B, tf):
    """1 点（4 位点）在周期 tf 上的价格：M30/H1/H4 = ATR14/PTS；H2/H6/H8/H12 没有 PTS，
    用该 K 线收盘时刻之前最后一根已收盘 H4 的 ATR14/25（第 36 批起的统一做法）。"""
    if tf in PTS:
        return atr(B, 14) / PTS[tf]
    B4 = bars(D, 4 * H); P4 = atr(B4, 14) / PTS["H4"]
    idx = np.searchsorted(B4["t"] + 4 * H, B["t"] + TFMS[tf], "right") - 1
    return np.where(idx >= 0, P4[np.clip(idx, 0, None)], np.nan)


def exp_net(D, B, bo, bc, so, sc, P, slp, tpp, c, ea, tf, warm, maxhold=MAXHOLD_MIN):
    """Exp_ 系列净额账户：bo 开多、bc 平多、so 开空、sc 平空（第 j 根收盘的标志，j+1 开盘先平后开）。
    同向已有持仓不再开；反向持仓没被平掉时不开。止损止盈 = slp/tpp 个 4 位点（StopLoss_/TakeProfit_ ÷10）。"""
    bo = np.asarray(bo, bool).copy(); so = np.asarray(so, bool).copy()
    bc = np.asarray(bc, bool).copy(); sc = np.asarray(sc, bool).copy()
    for a in (bo, so, bc, sc): a[:warm] = False
    ent = np.where(bo, 1, np.where(so, -1, 0))
    return run_book2(D, B, ent, bc, sc, stopsP(P, slp, tpp, 0), 0, c, ea, tf, maxhold=maxhold)


def exp_duplex(D, B, bo, bc, so, sc, P, slp, tpp, c, ea, tf, warm):
    """Duplex / 按 magic 分开的两套：多单和空单各自独立（可以同时一多一空）。"""
    n = len(B["c"]); z = np.zeros(n, bool)
    eL = np.where(np.asarray(bo, bool), 1, 0); eL[:warm] = 0
    eS = np.where(np.asarray(so, bool), -1, 0); eS[:warm] = 0
    st = stopsP(P, slp, tpp, 0)
    return (run_book2(D, B, eL, np.asarray(bc, bool), z, st, 0, c, ea, tf) +
            run_book2(D, B, eS, z, np.asarray(sc, bool), st, 0, c, ea, tf))


def arrow_close(up, dn):
    """Exp_ 箭头类 EA 的平仓标志：本根有买箭头 → 平空，有卖箭头 → 平多；本根没箭头时往前找最近一根有箭头的
    （同一根两种箭头时先看买箭头），按它的方向平反向仓。返回 (平多, 平空)。"""
    up = np.asarray(up, bool); dn = np.asarray(dn, bool)
    cur = np.where(up, 1, np.where(dn, -1, 0)).astype(float)
    s = pd.Series(np.where(cur != 0, cur, np.nan)).ffill().shift(1).to_numpy()
    none = ~up & ~dn
    exl = dn | (none & (s == -1)); exs = up | (none & (s == 1))
    return exl, exs


def arrows_net(D, B, up, dn, P, c, ea, tf, warm):
    """箭头型 Exp_：买箭头 → 开多并平空，卖箭头 → 开空并平多；本根没箭头按最近一个箭头平反向。"""
    exl, exs = arrow_close(up, dn)
    return exp_net(D, B, up, exl, dn, exs, P, 100, 200, c, ea, tf, warm)


def slope_net(D, B, v, P, c, ea, tf, warm, strict_prev=True, slp=100, tpp=200):
    """X2MA 型（CopyBuffer 3 根）：v[j] > v[j−1] → 平空，且 v[j−1] 比 v[j−2] 低（strict_prev=True：<；否则 ≤）→ 开多；
    v[j] < v[j−1] → 平多，且 v[j−1] 比 v[j−2] 高 → 开空。"""
    v0, v1, v2 = sh(v, 2), sh(v, 1), v
    with np.errstate(invalid="ignore"):
        rise = v1 < v2; fall = v1 > v2
        if strict_prev:
            bo = rise & (v0 > v1); so = fall & (v0 < v1)
        else:
            bo = rise & (v0 >= v1); so = fall & (v0 <= v1)
    return exp_net(D, B, bo, fall, so, rise, P, slp, tpp, c, ea, tf, warm)


def cross_net(D, B, ind, sig, P, c, ea, tf, warm):
    """主线/信号线型：ind[j] > sig[j] → 平空，且 ind[j−1] ≤ sig[j−1] → 开多；反之对称。"""
    with np.errstate(invalid="ignore"):
        up = ind > sig; dn = ind < sig
        bo = up & (sh(ind) <= sh(sig)); so = dn & (sh(ind) >= sh(sig))
    return exp_net(D, B, bo, dn, so, up, P, 100, 200, c, ea, tf, warm)


def htf_map(Bs, tfs, Bb, tfb):
    """小周期第 j 根收盘时刻，大周期最后一根已收盘 K 线的下标（没有为 −1）。"""
    return np.searchsorted(Bb["t"] + TFMS[tfb], Bs["t"] + TFMS[tfs], "right") - 1


def x2_net(D, Bs, trend, bo_raw, so_raw, P, c, ea, tf, warm):
    """*_X2 EA：大周期趋势 Trend（+1/−1/0）+ 小周期信号。Trend<0 → 平多，且小周期刚转空 → 开空；
    Trend>0 → 平空，且小周期刚转多 → 开多；Trend=0 什么都不做。BuyPosClose_/SellPosClose_ 默认 false（小周期信号不平仓）。"""
    with np.errstate(invalid="ignore"):
        bo = (trend > 0) & bo_raw; so = (trend < 0) & so_raw
    return exp_net(D, Bs, bo, trend < 0, so, trend > 0, P, 100, 200, c, ea, tf, warm)


# =====================================================================================
# MT5 口径的内置指标（照第 32 批）
# =====================================================================================
@njit(cache=False)
def rsi_mt5(x, n):
    """MT5 RSI.mq5：前 n 个差值简单平均起步，之后 Wilder 平滑；第 n 根之前为 0。"""
    m = len(x); out = np.zeros(m); pos = 0.0; neg = 0.0
    if m <= n: return out
    sp = 0.0; sn = 0.0
    for i in range(1, n + 1):
        d = x[i] - x[i - 1]
        if d > 0: sp += d
        else: sn -= d
    pos = sp / n; neg = sn / n
    out[n] = 100 - 100 / (1 + pos / neg) if neg != 0 else (100.0 if pos != 0 else 50.0)
    for i in range(n + 1, m):
        d = x[i] - x[i - 1]
        pos = (pos * (n - 1) + (d if d > 0 else 0.0)) / n
        neg = (neg * (n - 1) + (-d if d < 0 else 0.0)) / n
        out[i] = 100 - 100 / (1 + pos / neg) if neg != 0 else (100.0 if pos != 0 else 50.0)
    return out


@njit(cache=False)
def wpr_mt5(h, l, c, n):
    """MT5 WPR.mq5：−(最高−收)/(最高−最低)×100，最高最低含本根共 n 根；区间为 0 时沿用上一个值。"""
    m = len(c); out = np.full(m, np.nan); pv = -50.0
    for i in range(n - 1, m):
        hh = h[i]; ll = l[i]
        for k in range(1, n):
            if h[i - k] > hh: hh = h[i - k]
            if l[i - k] < ll: ll = l[i - k]
        if hh != ll: pv = -(hh - c[i]) * 100.0 / (hh - ll)
        out[i] = pv
    return out


def atr_mt5(B, n):
    """MT5 iATR = TR 的 n 期简单平均（与 eng.atr 同）。"""
    return atr(B, n)


# =====================================================================================
# 指标 1：i-AnyRangeCldTail_System（21861），按每根新 K 线开盘时重算的结果取 shift 1、2 的颜色
# =====================================================================================
@njit(cache=False)
def _anyrange_k(ts, o, h, l, c, t1, t2):
    """ts：服务器时间（毫秒）的开盘时间。对每个决策时刻 k（第 k 根刚开盘 = bar 0），按源码算出 shift1（k−1）
    和 shift2（k−2）的颜色。返回 cur[k−1]、prv[k−1]。颜色：3/2 收盘在区间上方，0/1 在下方，4 无。"""
    n = len(c); cur = np.full(n, 4.0); prv = np.full(n, 4.0)
    DAYMS = 86400000
    for k in range(2, n):
        d0 = (ts[k] // DAYMS) * DAYMS
        x1 = d0 + t1; x2 = d0 + t2
        if x1 >= ts[k]: nb1 = 0
        else: nb1 = k - np.searchsorted(ts, x1)
        if x2 >= ts[k]: nb2 = 0
        else: nb2 = k - np.searchsorted(ts, x2)
        valid = False; a = -1; b = -1; up = 0.0; dn = 0.0
        if nb1 > nb2 + 1:
            a = k - nb1; b = k - nb2 - 1; valid = True
        elif nb2 > nb1 + 1:
            a = k - nb2; b = k - nb1 - 1; valid = True
        if valid:
            up = h[a]; dn = l[a]
            for q in range(a, b + 1):
                if h[q] > up: up = h[q]
                if l[q] < dn: dn = l[q]
            if up == 0.0: valid = False
        for s_ in range(1, 3):
            i = k - s_
            if (not valid) or i < a:
                # Up2 = Dn2 = EMPTY_VALUE：close < DBL_MAX 恒真 → 卖方颜色（源码缺陷，照字面）
                col = 0.0 if c[i] <= o[i] else 1.0
            elif i < b:
                col = 4.0
            else:
                col = 4.0
                if c[i] > up: col = 3.0 if c[i] >= o[i] else 2.0
                if c[i] < dn: col = 0.0 if c[i] <= o[i] else 1.0
            if s_ == 1: cur[k - 1] = col
            else: prv[k - 1] = col
    return cur, prv


def ind_anyrange(B, t1="02:00", t2="07:00"):
    """i-AnyRangeCldTail_System（nDays=1）：当天服务器时间 Time1–Time2 之间已收盘 K 线的最高/最低为区间；
    返回 (cur, prv)：第 j 根位置 = 第 j+1 根开盘时重算出的 shift1（= j）和 shift2（= j−1）的颜色。"""
    def mins(s): hh, mm = s.split(":"); return (int(hh) * 60 + int(mm)) * MIN
    ts = (B["t"] + SRV).astype(np.int64)
    return _anyrange_k(ts, B["o"].astype(float), B["h"].astype(float), B["l"].astype(float), B["c"].astype(float),
                       mins(t1), mins(t2))


# =====================================================================================
# 指标 2：Trigger_Line（16615）
# =====================================================================================
def ind_trigger_line(B, R=24, L=6):
    """WT = 6/(R(R+1)) Σ_{i=1..R} (i − (R+1)/3)·C[t−R+i]（线性回归终点）；LSMA[t] = WT[t−1] + (WT[t]−WT[t−1])·2/(L+1)
    （源码用的是 WT[t−1] 而不是 LSMA[t−1]，照字面）。"""
    c = B["c"].astype(float); n = len(c)
    w = (np.arange(1, R + 1) - (R + 1) / 3.0) * (6.0 / (R * (R + 1.0)))
    wt = np.full(n, np.nan)
    if n > R:
        win = np.lib.stride_tricks.sliding_window_view(c, R)          # 第 m 个窗口 = c[m..m+R−1]，末元素是 t=m+R−1
        wt[R - 1:] = win @ w
    wt[:R + 1] = np.nan                                               # 源码从 bar = R+1 开始算
    ls = sh(wt) + (wt - sh(wt)) * 2.0 / (L + 1.0)
    return wt, ls


# =====================================================================================
# 指标 3：XPeriodCandle（21119 / 21144）
# =====================================================================================
def ind_xperiod_candle(B, period=5, method=4, length=3, phase=100):
    """O/H/L/C 各用 XMA（默认 JJMA 3, 相位 100）平滑；蜡烛开盘 = period−1 根之前的平滑开盘价，收盘 = 本根平滑收盘价。
    颜色 0：开 ≤ 收（多），2：开 > 收（空）。"""
    xo = SM.xma(method, B["o"].astype(float), length, phase, begin=0)
    xc = SM.xma(method, B["c"].astype(float), length, phase, begin=0)
    op = sh(xo, period - 1)
    with np.errstate(invalid="ignore"):
        col = np.where(op <= xc, 0.0, 2.0)
    col[~(np.isfinite(op) & np.isfinite(xc))] = np.nan
    return col


# =====================================================================================
# 指标 4：Iin_MA_Signal（21886）
# =====================================================================================
def ind_iin_ma(B, fast=10, slow=22):
    """EMA10(收) 上穿 SMA22(收) → 买箭头，下穿 → 卖箭头；trend 变量禁止同向连续箭头。"""
    f = ema(B["c"].astype(float), fast); s = sma(B["c"].astype(float), slow); n = len(f)
    up = np.zeros(n, bool); dn = np.zeros(n, bool); tr_ = 0
    for i in range(max(fast, slow) + 3, n):
        if not (np.isfinite(f[i - 1]) and np.isfinite(s[i - 1])): continue
        if tr_ <= 0 and f[i] > s[i] and f[i - 1] < s[i - 1]:
            up[i] = True; tr_ = 1
        if tr_ >= 0 and f[i] < s[i] and f[i - 1] > s[i - 1]:
            dn[i] = True; tr_ = -1
    return up, dn


# =====================================================================================
# 指标 5：FractalAMA_MBK（13644）
# =====================================================================================
@njit(cache=False)
def _frama_k(h, l, c, N, mult, smult):
    n = len(c); fr = np.full(n, np.nan); tg = np.full(n, np.nan); n2 = N // 2
    st = N - 1
    if n <= st + 1: return fr, tg
    fr[st] = c[st]; tg[st] = c[st]
    for i in range(st + 1, n):
        hh = h[i]; ll = l[i]
        for k in range(1, n2):
            if h[i - k] > hh: hh = h[i - k]
            if l[i - k] < ll: ll = l[i - k]
        r1 = (hh - ll) / n2
        hh2 = h[i - n2]; ll2 = l[i - n2]
        for k in range(n2 + 1, N):
            if h[i - k] > hh2: hh2 = h[i - k]
            if l[i - k] < ll2: ll2 = l[i - k]
        r2 = (hh2 - ll2) / n2
        r3 = (max(hh, hh2) - min(ll, ll2)) / N
        if r1 + r2 > 0 and r3 > 0:
            dim = (np.log(r1 + r2) - np.log(r3)) * 1.442695
        else:
            dim = np.nan
        if np.isfinite(dim):
            al = np.exp(-mult * (dim - 1.0)); als = np.exp(-smult * (dim - 1.0))
            al = min(al, 1.0); al = max(al, 0.01)
        else:
            al = 0.01; als = 0.0                                   # 区间为 0（源码 log(0)）时近似为几乎不动
        fr[i] = al * c[i] + (1.0 - al) * fr[i - 1]
        tg[i] = als * fr[i] + (1.0 - als) * tg[i - 1]
    return fr, tg


def ind_frama_mbk(B, RPeriod=16, mult=4.6, smult=2.5):
    """FRAMA：N = 16，分形维数 D = (ln(R1+R2) − ln(R3))·log2(e)，α = exp(−4.6(D−1)) 夹到 [0.01, 1]；
    触发线 = exp(−2.5(D−1)) 对 FRAMA 再做一次指数平滑（不夹）。"""
    N = int(RPeriod // 2 * 2)
    return _frama_k(B["h"].astype(float), B["l"].astype(float), B["c"].astype(float), N, float(mult), float(smult))


# =====================================================================================
# 指标 6：UltraFatl（22516）
# =====================================================================================
def ind_ultrafatl(B, start=3, step=5, steps=10, wph=100, slen=3, sph=100):
    """FATL(收盘) 再用 11 条 JJMA（周期 3、8、…、53，相位 100，begin 40）平滑；每根数一数 11 条里比上一根高的条数 upsch、
    其余为 dnsch（从第 71 根起）；Bulls = JJMA3(upsch)，Bears = JJMA3(dnsch)（begin 71）。"""
    c = B["c"].astype(float); n = len(c)
    f = SM.fatl(c, begin=0)
    m_fatl = 40; m_xma = m_fatl + SM.get_start_bars(4, start + step * steps, wph) + 1
    ups = np.zeros(n)
    for sm_ in range(steps + 1):
        v = SM.xma(4, np.where(np.isfinite(f), f, 0.0), start + sm_ * step, wph, begin=m_fatl)
        with np.errstate(invalid="ignore"):
            ups += (v > sh(v)).astype(float)
    ups[:m_xma] = 0.0
    dns = (steps + 1) - ups; dns[:m_xma] = 0.0
    bulls = SM.xma(4, ups, slen, sph, begin=m_xma)
    bears = SM.xma(4, dns, slen, sph, begin=m_xma)
    return bulls, bears


# =====================================================================================
# 指标 7：simple_trading_system（12581）
# =====================================================================================
def ind_simple_ts(B, MAShift=4, MAPeriod=2):
    """ma0 = EMA2(收)，ma1 = 4 根前的 EMA2。买箭头：ma0 ≤ ma1、C ≥ C[−4]、C ≤ C[−6]、阴线；卖箭头：ma0 ≥ ma1、C ≤ C[−4]、
    C ≥ C[−6]、阳线；sign 变量让买卖箭头交替。"""
    o = B["o"].astype(float); c = B["c"].astype(float); ma_ = ema(c, MAPeriod); n = len(c)
    S = MAPeriod + MAShift
    up = np.zeros(n, bool); dn = np.zeros(n, bool); sg = 0
    for i in range(max(15, S) + 1, n):
        m0 = ma_[i]; m1 = ma_[i - MAShift]
        if sg < 1 and m0 <= m1 and c[i] >= c[i - MAShift] and c[i] <= c[i - S] and c[i] < o[i]:
            up[i] = True; sg = 1
        if sg > -1 and m0 >= m1 and c[i] <= c[i - MAShift] and c[i] >= c[i - S] and c[i] > o[i]:
            dn[i] = True; sg = -1
    return up, dn


# =====================================================================================
# 指标 8：CyclePeriod + Sinewave2（20953，Ehlers），环形数组按源码逐行模拟
# =====================================================================================
@njit(cache=False)
def _recount(cnt, size, Co):
    cnt -= 1
    if cnt < 0: cnt = size - 1
    for i in range(size):
        v = i + cnt
        if v > size - 1: v -= size
        Co[i] = v
    return cnt


@njit(cache=False)
def _cycle_period_k(h, l, alpha):
    n = len(h)
    K0 = (1.0 - 0.5 * alpha) ** 2; K1 = 2.0; K2 = K1 * (1.0 - alpha); K3 = (1.0 - alpha) ** 2
    F0 = 0.0962; F1 = 0.5769; F2 = 0.5; F3 = 0.08
    C1 = np.zeros(7, np.int64); C2 = np.zeros(5, np.int64); c1 = 1; c2 = 1
    Sm = np.zeros(7); Cy = np.zeros(7); Q1 = np.zeros(7); I1 = np.zeros(7); Pr = np.zeros(7); DP = np.zeros(5)
    inst = 1.0; cp = 1.0; out = np.zeros(n)
    for bar in range(n):
        b0 = C1[0]; b1 = C1[1]; b2 = C1[2]; b3 = C1[3]; b4 = C1[4]; b6 = C1[6]
        Pr[b0] = (h[bar] + l[bar]) / 2.0
        Sm[b0] = (Pr[b0] + 2.0 * Pr[b1] + 2.0 * Pr[b2] + Pr[b3]) / 6.0
        if bar < 6: Cy[b0] = (Pr[b0] - 2.0 * Pr[b1] + Pr[b2]) / 4.0
        else: Cy[b0] = K0 * (Sm[b0] - K1 * Sm[b1] + Sm[b2]) + K2 * Cy[b1] - K3 * Cy[b2]
        Q1[b0] = (F0 * Cy[b0] + F1 * Cy[b2] - F1 * Cy[b4] - F0 * Cy[b6]) * (F2 + F3 * inst)
        I1[b0] = Cy[C1[3]]
        if Q1[b0] != 0 and Q1[b1] != 0:
            DP[C2[0]] = (I1[b0] / Q1[b0] - I1[b1] / Q1[b1]) / (1.0 + I1[b0] * I1[b1] / (Q1[b0] * Q1[b1]))
        z = C2[0]
        DP[z] = max(0.1, DP[z]); DP[z] = min(1.1, DP[z])
        M = np.sort(DP.copy())
        md = M[2]
        DC = 15.0 if md == 0 else 6.28318 / md + 0.5
        inst = 0.67 * inst + 0.33 * DC
        cp = 0.85 * cp + 0.15 * inst
        out[bar] = cp
        if bar < n - 1:
            c1 = _recount(c1, 7, C1); c2 = _recount(c2, 5, C2)
    return out


@njit(cache=False)
def _sinewave2_k(h, l, cp, alpha, thr):
    n = len(h)
    K0 = (1.0 - 0.5 * alpha) ** 2; K1 = 2.0; K2 = K1 * (1.0 - alpha); K3 = (1.0 - alpha) ** 2
    rad2deg = 45.0 / np.arctan(1.0); deg2rad = 1.0 / rad2deg
    Co = np.zeros(100, np.int64); cnt = 1
    Pr = np.zeros(100); Sm = np.zeros(100); Cy = np.zeros(100)
    sine = np.full(n, np.nan); lead = np.full(n, np.nan)
    for bar in range(3, n):
        b0 = Co[0]; b1 = Co[1]; b2 = Co[2]
        Pr[b0] = (h[bar] + l[bar]) / 2.0
        Sm[b0] = (Pr[Co[0]] + 2 * Pr[Co[1]] + 2 * Pr[Co[2]] + Pr[Co[3]]) / 6.0
        if bar > 7: Cy[b0] = K0 * (Sm[b0] - K1 * Sm[b1] + Sm[b2]) + K2 * Cy[b1] - K3 * Cy[b2]
        else: Cy[b0] = (Pr[b0] - 2.0 * Pr[b1] + Pr[b2]) / 4.0
        dcp = int(np.floor(cp[bar])); dcp = min(dcp, bar); dcp = min(dcp, 100)
        re = 0.0; im = 0.0
        for i in range(dcp):
            arg = deg2rad * 360.0 * i / dcp
            re += np.sin(arg) * Cy[Co[i]]; im += np.cos(arg) * Cy[Co[i]]
        th = thr[bar] if np.isfinite(thr[bar]) else 0.001
        if abs(im) > th: ph = rad2deg * np.arctan(re / im)
        else: ph = 90.0 if re >= 0.0 else -90.0
        ph += 90.0
        if im < 0: ph += 180.0
        if ph > 315.0: ph -= 360.0
        sine[bar] = np.sin(ph * deg2rad); lead[bar] = np.sin((ph + 45.0) * deg2rad)
        if ph == 180 and lead[bar - 1] > 0: lead[bar] = np.sin(45 * deg2rad)
        if ph == 0 and lead[bar - 1] < 0: lead[bar] = np.sin(225 * deg2rad)
        if bar < n - 1: cnt = _recount(cnt, 100, Co)
    return sine, lead


def ind_sinewave2(B, P, alpha=0.07):
    """Ehlers Sinewave：CyclePeriod（同 alpha）给主导周期，Sinewave2 在主导周期上做 DFT 得相位；返回 (Sine, LeadSine)。
    源码 |ImagPart| > 0.001 的阈值是按外汇价格写死的（≈ 10 个 4 位点），这里换成 10 点（10·P）。"""
    h = B["h"].astype(float); l = B["l"].astype(float)
    cp = _cycle_period_k(h, l, float(alpha))
    return _sinewave2_k(h, l, cp, float(alpha), np.asarray(10.0 * P, float))


# =====================================================================================
# 指标 9：BykovTrend_V2 / ColorX2MA（21359，照第 32 批 21216）
# =====================================================================================
def ind_bykov(B, RISK=3, SSP=9):
    """BykovTrend_V2.mq5：K = 33 − RISK = 30；WPR9 < −70 → 趋势 −1，> −30 → +1（否则保持）；
    颜色：趋势 + → 0（阳）/1（阴），趋势 − → 4（阴）/3（阳），趋势 0 → 2。"""
    K = 33 - RISK; w = wpr_mt5(B["h"].astype(float), B["l"].astype(float), B["c"].astype(float), SSP); n = len(w)
    tr_ = np.zeros(n); t = 0
    for i in range(SSP, n):
        if w[i] < -100 + K: t = -1
        if w[i] > -K: t = 1
        tr_[i] = t
    O, C = B["o"], B["c"]
    return np.where(tr_ > 0, np.where(O <= C, 0, 1), np.where(tr_ < 0, np.where(O >= C, 4, 3), 2))


def ind_color_x2ma(B, L1=12, P1=15, L2=5, P2=15):
    """ColorX2MA.mq5：SMA12(收) 再 JJMA(5, 相位 15)（第二级 begin = 12）；颜色 1 = 上升、2 = 下降、0 = 持平。"""
    pr = B["c"].astype(float); x1 = SM.xma(0, pr, L1, P1, begin=0)
    b = SM.get_start_bars(0, L1, P1); x1f = np.where(np.isfinite(x1), x1, 0.0)
    x2 = SM.xma(4, x1f, L2, P2, begin=b)
    with np.errstate(invalid="ignore"):
        col = np.where(sh(x2) < x2, 1, np.where(sh(x2) > x2, 2, 0))
    col[:b + SM.get_start_bars(4, L2, P2) + 1] = 0
    return x2, col


# =====================================================================================
# 指标 10：BrainTrend2_V2 / AbsolutelyNoLagLwma（21210、20976，照第 33 批 21363）
# =====================================================================================
@njit(cache=False)
def _braintrend2_k(Hh, L, O, C, per):
    n = len(C); col = np.full(n, np.nan)
    vals = np.zeros(per); glava = 0
    emax = 0.0; river = False
    for b in range(1, n):
        trv = Hh[b] - L[b]
        if abs(Hh[b] - C[b - 1]) > trv: trv = abs(Hh[b] - C[b - 1])
        if abs(L[b] - C[b - 1]) > trv: trv = abs(L[b] - C[b - 1])
        vals[glava] = trv
        a = 0.0; w = float(per); cur = glava
        for J in range(per):
            a += vals[cur] * w; w -= 1.0; cur -= 1
            if cur == -1: cur = per - 1
        a = 2.0 * a / (7.0 * 8.0)
        glava += 1
        if glava == per: glava = 0
        wid = 0.7 * a
        if river and L[b] < emax - wid:
            river = False; emax = Hh[b]
        if (not river) and Hh[b] > emax + wid:
            river = True; emax = L[b]
        if river and L[b] > emax: emax = L[b]
        if (not river) and Hh[b] < emax: emax = Hh[b]
        if river:
            col[b] = 0.0 if O[b] <= C[b] else 1.0
        else:
            col[b] = 4.0 if O[b] >= C[b] else 3.0
    return col


def ind_braintrend2(B, per=7):
    """BrainTrend2_V2：ATR = LWMA7(TR)（2Σ/(7·8)），宽度 0.7·ATR；river（多/空）状态机。颜色：多 0/1，空 3/4。"""
    c = _braintrend2_k(B["h"].astype(float), B["l"].astype(float), B["o"].astype(float), B["c"].astype(float), int(per))
    c[:per + 2] = np.nan
    return c


def ind_nolag_lwma(B, n=7):
    """AbsolutelyNoLagLwma：LWMA7(LWMA7(收盘))。颜色：比前一根高 → 2，低 → 0，相等 → 1。"""
    x = lwma(lwma(B["c"].astype(float), n), n)
    with np.errstate(invalid="ignore"):
        col = np.where(sh(x) < x, 2.0, np.where(sh(x) > x, 0.0, 1.0))
    col[:2 * n + 1] = np.nan
    return col


# =====================================================================================
# 指标 11：Skyscraper_Fix（22298、22346）
# =====================================================================================
@njit(cache=False)
def _skyscraper_k(h, l, c, A, Length, Kv, start):
    n = len(c); up = np.zeros(n); dn = np.zeros(n); colr = np.full(n, np.nan)
    if n <= start: return up, dn, colr
    smin1 = c[start]; smax1 = c[start]; tr1 = 0
    for i in range(start, n):
        tr0 = tr1
        amax = A[i]; amin = A[i]
        for k in range(1, Length):
            if A[i - k] > amax: amax = A[i - k]
            if A[i - k] < amin: amin = A[i - k]
        stp = 0.5 * Kv * (amax + amin); x2 = 2.0 * stp
        smax0 = l[i] + x2; smin0 = h[i] - x2
        if c[i] > smax1: tr0 = 1
        if c[i] < smin1: tr0 = -1
        if tr0 > 0:
            smin0 = max(smin0, smin1); up[i] = smin0; colr[i] = 0.0
        else:
            smax0 = min(smax0, smax1); dn[i] = smax0; colr[i] = 1.0
        smin1 = smin0; smax1 = smax0; tr1 = tr0
    return up, dn, colr


def ind_skyscraper(B, Length=10, Kv=0.9):
    """Skyscraper_Fix（HighLow 模式）：Step = 0.5·Kv·(10 根 ATR15 的最大+最小)，上轨 = Low+2Step、下轨 = High−2Step；
    收盘破前一根上轨 → 趋势多、破下轨 → 趋势空。多头：Up = max(High−2Step, 前值)；空头：Dn = min(Low+2Step, 前值)。
    Buy 箭头 = 前一根有 Dn、本根有 Up；Sell 箭头 = 前一根有 Up、本根有 Dn。颜色线 0 = 多、1 = 空。
    源码 Step 按 _Point 取整，这里不取整。"""
    A = nz(atr_mt5(B, 15)); start = 15 + Length + 1
    up, dn, colr = _skyscraper_k(B["h"].astype(float), B["l"].astype(float), B["c"].astype(float), A, int(Length), float(Kv), start)
    buy = (prev(dn) != 0) & (up != 0); sell = (prev(up) != 0) & (dn != 0)
    buy[:start + 1] = False; sell[:start + 1] = False
    return up, dn, buy, sell, colr


# =====================================================================================
# 指标 12：ColorAML（22346）
# =====================================================================================
@njit(cache=False)
def _aml_k(h, l, o, c, Fr, Lag, thr):
    n = len(c); pr = (h + l + 2 * o + 2 * c) / 6.0
    sm = pr.copy(); aml = np.full(n, np.nan); col = np.full(n, np.nan)
    s = Fr + Lag
    if n <= s + 1: return aml, col
    aml[s - 1] = sm[s - 1]; cl = 1.0
    for i in range(s, n):
        hh = h[i]; ll = l[i]
        for k in range(1, Fr):
            if h[i - k] > hh: hh = h[i - k]
            if l[i - k] < ll: ll = l[i - k]
        hh2 = h[i - Fr]; ll2 = l[i - Fr]
        for k in range(Fr + 1, 2 * Fr):
            if h[i - k] > hh2: hh2 = h[i - k]
            if l[i - k] < ll2: ll2 = l[i - k]
        r1 = (hh - ll) / Fr; r2 = (hh2 - ll2) / Fr; r3 = (max(hh, hh2) - min(ll, ll2)) / (2 * Fr)
        dim = 0.0
        if r1 + r2 > 0 and r3 > 0: dim = (np.log(r1 + r2) - np.log(r3)) * 1.44269504088896
        al = np.exp(-Lag * (dim - 1.0)); al = min(al, 1.0); al = max(al, 0.01)
        sm[i] = al * pr[i] + (1.0 - al) * sm[i - 1]
        if abs(sm[i] - sm[i - Lag]) >= thr[i]: aml[i] = sm[i]
        else: aml[i] = aml[i - 1]
        if aml[i] > aml[i - 1]: cl = 2.0
        if aml[i] < aml[i - 1]: cl = 0.0
        col[i] = cl
    return aml, col


def ind_color_aml(B, P, Fractal=6, Lag=7):
    """ColorAML（自适应均线）：分形维数算 α = exp(−Lag·(D−1)) 夹到 [0.01, 1]，价格 (H+L+2O+2C)/6 做指数平滑；
    平滑值比 Lag 根前变动 ≥ Lag² 个 _Point（49 points = 4.9 个 4 位点）才更新 AML，否则保持。颜色 2 升、0 降、相等保持。
    源码平滑从 0 起步（要几百根才收敛），这里从价格起步（MT5 里历史很长，已收敛）。"""
    thr = np.asarray(Lag * Lag * P / 10.0, float); thr = np.where(np.isfinite(thr), thr, np.inf)
    return _aml_k(B["h"].astype(float), B["l"].astype(float), B["o"].astype(float), B["c"].astype(float),
                  int(Fractal), int(Lag), thr)


# =====================================================================================
# 指标 13：Rj_SlidingRangeRj_Digit_System（21557）
# =====================================================================================
def ind_rj_sliding(B, P, rng=5, digit=2):
    """上线 = 5 个「5 根最高价」（以本根、前 1…4 根为终点）的平均，按 _Point·10^Digit（= 10 个 4 位点）取整；下线用最低价。
    颜色：收盘 > 上线 → 3（阳）/2（阴）；收盘 < 下线 → 0（阴）/1（阳）；否则 4。"""
    h = B["h"].astype(float); l = B["l"].astype(float); c = B["c"].astype(float); o = B["o"].astype(float)
    hm = rmax(h, rng); lm = rmin(l, rng)
    u = sum(sh(hm, k) if k else hm for k in range(rng)) / rng
    d = sum(sh(lm, k) if k else lm for k in range(rng)) / rng
    g = 10.0 ** digit / 10.0 * P                 # 100 points（5 位）= 10 个 4 位点
    with np.errstate(invalid="ignore"):
        U = np.round(u / g) * g; Dd = np.round(d / g) * g
        col = np.full(len(c), 4.0)
        col = np.where(c > U, np.where(c >= o, 3.0, 2.0), col)
        col = np.where(c < Dd, np.where(c <= o, 0.0, 1.0), col)
    col[~(np.isfinite(U) & np.isfinite(Dd))] = np.nan
    return col


# =====================================================================================
# 指标 14：WPRSIsignal（15240）
# =====================================================================================
def ind_wprsi(B, n=27, fup=10, fdn=10):
    """买：WPR27 上穿 −20、RSI27 > 50，且前 2…12 根 WPR 都不 > −20；卖：WPR 下穿 −80、RSI < 50，且前 2…12 根都不 < −80。"""
    w = wpr_mt5(B["h"].astype(float), B["l"].astype(float), B["c"].astype(float), n)
    r = rsi_mt5(B["c"].astype(float), n)
    with np.errstate(invalid="ignore"):
        hiU = np.zeros(len(w), bool); loD = np.zeros(len(w), bool)
        for k in range(2, fup + 3): hiU |= (sh(w, k) > -20)
        for k in range(2, fdn + 3): loD |= (sh(w, k) < -80)
        up = (w > -20) & (sh(w) < -20) & (r > 50) & ~hiU
        dn = (sh(w) > -80) & (w < -80) & (r < 50) & ~loD
    st = n + 2 + max(fup, fdn) + 1
    up[:st] = False; dn[:st] = False
    return up, dn


# =====================================================================================
# 指标 15：BalanceOfPower_Histogram（16214）
# =====================================================================================
def ind_bop_hist(B, P, method=7, length=15, phase=15):
    """BOP = (C−O)/(H−L)（H=L 时分母用 1 个 _Point = 0.1 个 4 位点），再 XMA（默认 T3 15，曲率 15）×100。"""
    rg = B["h"] - B["l"]
    rg = np.where(rg == 0, np.where(np.isfinite(P), P / 10.0, np.nan), rg)
    bop = (B["c"] - B["o"]) / rg
    bop = np.where(np.isfinite(bop), bop, 0.0)
    return 100.0 * SM.xma(method, bop, length, phase, begin=0)


# =====================================================================================
# 指标 16：RVIDiff（16222）
# =====================================================================================
def rvi_mt5(B, n=10):
    """MT5 RVI.mq5：RVI = Σ_n[(C−O)+2(C1−O1)+2(C2−O2)+(C3−O3)] / Σ_n[(H−L)+2(…)+…]，信号 = (R+2R1+2R2+R3)/6。"""
    co = B["c"] - B["o"]; hl = B["h"] - B["l"]
    v1 = co + 2 * sh(co) + 2 * sh(co, 2) + sh(co, 3); v2 = hl + 2 * sh(hl) + 2 * sh(hl, 2) + sh(hl, 3)
    s1 = pd.Series(v1).rolling(n).sum().to_numpy(); s2 = pd.Series(v2).rolling(n).sum().to_numpy()
    with np.errstate(invalid="ignore", divide="ignore"):
        r = np.where(s2 != 0, s1 / s2, s1)
    sg = (r + 2 * sh(r) + 2 * sh(r, 2) + sh(r, 3)) / 6.0
    return r, sg


def ind_rvidiff(B, n=12, method=7, length=13, phase=15):
    """RVIDiff：(RVI12 − 信号线) 再 XMA（默认 T3 13，曲率 15），begin = RVIPeriod+1+3+1 = 17。"""
    r, sg = rvi_mt5(B, n); df = r - sg; b = n + 1 + 3 + 1
    df = np.where(np.isfinite(df), df, 0.0)
    return SM.xma(method, df, length, phase, begin=b)


# =====================================================================================
# 指标 17：iRSISign（15764）
# =====================================================================================
def ind_irsisign(B, n=14, up_=70, dn_=30):
    """RSI14 上穿 30（本根 > 30、前根 ≤ 30）→ 买箭头；下穿 70 → 卖箭头。"""
    r = rsi_mt5(B["c"].astype(float), n)
    up = (r > dn_) & (sh(r) <= dn_); dn = (r < up_) & (sh(r) >= up_)
    up[:n + 3] = False; dn[:n + 3] = False
    return up, dn


# =====================================================================================
# 指标 18：Ichimoku_Osc（13788，用 Ichimoku_Calc）
# =====================================================================================
def ind_ichimoku_osc(B, tenkan=9, kijun=26, senkou=52, method=4, length=7, phase=100):
    """Ichimoku_Calc 的各线不做平移（第 i 根只用 i 及以前）：Osc = (收盘 − SpanB) − (Tenkan − Kijun)，
    再 JJMA(7, 相位 100)，begin = 52 + 30 = 82。（源码除以 _Point，JJMA 对比例缩放不变，这里不除。）"""
    h = B["h"].astype(float); l = B["l"].astype(float); c = B["c"].astype(float)
    def mid(k):
        return (pd.Series(h).rolling(k, min_periods=1).max().to_numpy() + pd.Series(l).rolling(k, min_periods=1).min().to_numpy()) / 2.0
    ts_, ks_, sb_ = mid(tenkan), mid(kijun), mid(senkou)
    osc = (c - sb_) - (ts_ - ks_)
    m_ = max(tenkan, kijun, senkou); osc[:m_] = 0.0
    return SM.xma(method, osc, length, phase, begin=m_ + SM.get_start_bars(method, length, phase))


# =====================================================================================
# 指标 19：CenterOfGravityCandle（16786）
# =====================================================================================
def ind_cog_candle(B, per=10, sper=3):
    """每个价格（O、C）：SMA10 × LWMA10，再 SMA3（begin = 11）。颜色：O < C → 2，O > C → 0，相等 → 1。"""
    def one(x):
        x = x.astype(float)
        p = SM.sma(x, per, begin=0) * SM.lwma(x, per, begin=0)
        return SM.sma(np.where(np.isfinite(p), p, 0.0), sper, begin=per + 1)
    O = one(B["o"]); C = one(B["c"])
    with np.errstate(invalid="ignore"):
        col = np.where(O < C, 2.0, np.where(O > C, 0.0, 1.0))
    col[~(np.isfinite(O) & np.isfinite(C))] = np.nan
    return col


# =====================================================================================
# 指标 20：Donchian_Channels_System（15900）
# =====================================================================================
def ind_donchian_sys(B, per=20, margins=-2, shift=2):
    """唐奇安 20（HIGH_LOW），Margins=−2：上轨 = 最高 + 2%·宽度、下轨 = 最低 − 2%·宽度；
    收盘 > 2 根前的上轨 → 4（阳）/3（阴）；收盘 < 2 根前的下轨 → 0（阴）/1（阳）；否则 2。"""
    h = B["h"].astype(float); l = B["l"].astype(float); c = B["c"].astype(float); o = B["o"].astype(float)
    mx = rmax(h, per); mn = rmin(l, per); w = mx - mn
    smin = mn + w * margins / 100.0; smax = mx - w * margins / 100.0
    U = sh(smax, shift); Dn = sh(smin, shift)
    with np.errstate(invalid="ignore"):
        col = np.full(len(c), 2.0)
        col = np.where(c > U, np.where(o <= c, 4.0, 3.0), col)
        col = np.where(c < Dn, np.where(o > c, 0.0, 1.0), col)
    col[~(np.isfinite(U) & np.isfinite(Dn))] = np.nan
    return col


# =====================================================================================
# 指标 21：ASCtrend（15186）
# =====================================================================================
@njit(cache=False)
def _asctrend_k(o, h, l, c, w4, w11, x1, x2, start):
    n = len(c); up = np.zeros(n, np.bool_); dn = np.zeros(n, np.bool_); vel = 0.0
    for i in range(start, n):
        rg = 0.0
        for k in range(10): rg += abs(h[i - k] - l[i - k])
        rg /= 10.0
        mro2 = False
        for k in range(6):
            if abs(c[i - k - 3] - c[i - k]) >= rg * 4.6:
                mro2 = True; break
        w = w4 if mro2 else w11
        v2 = 100.0 - abs(w[i])
        if v2 < x2:
            q = 1
            while i - q >= 0:
                vel = 100.0 - abs(w[i - q])
                if vel >= x2 and vel <= x1: q += 1
                else: break
            if vel > x1: dn[i] = True
        if v2 > x1:
            q = 1
            while i - q >= 0:
                vel = 100.0 - abs(w[i - q])
                if vel >= x2 and vel <= x1: q += 1
                else: break
            if vel < x2: up[i] = True
    return up, dn


def ind_asctrend(B, RISK=4):
    """ASCtrend：value2 = 100 − |WPR|；WPR 周期平时 3+2·RISK = 11，近 6 根内有 |C[−3]−C| ≥ 4.6×平均振幅 时用 4
    （MRO1 那段会被下一行覆盖，不起作用）。value2 跌破 33−RISK=29 且往前跳过 [29,71] 后上一个值 > 71 → 卖箭头；
    升破 71 且之前上一个值 < 29 → 买箭头。"""
    h = B["h"].astype(float); l = B["l"].astype(float); c = B["c"].astype(float); o = B["o"].astype(float)
    w4 = np.nan_to_num(wpr_mt5(h, l, c, 4), nan=-50.0); w11 = np.nan_to_num(wpr_mt5(h, l, c, 3 + RISK * 2), nan=-50.0)
    start = max(3 + RISK * 2, 4) + 1 + 10
    return _asctrend_k(o, h, l, c, w4, w11, 67.0 + RISK, 33.0 - RISK, start)


# =====================================================================================
# 各 EA
# =====================================================================================
def X21861(D, c):
    """Exp_i-AnyRangeCldTail_System_Tm_Plus（M30）：2:00–7:00 区间突破；颜色刚进多方 → 开多，多方 → 平空；空方对称；
    持仓满 1500 分钟平仓。止损 100、止盈 200 点。"""
    tf = "M30"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    cur, prv = ind_anyrange(B)
    bull = (cur == 2) | (cur == 3); bear = (cur == 0) | (cur == 1)
    pbull = (prv == 2) | (prv == 3); pbear = (prv == 0) | (prv == 1)
    return exp_net(D, B, bull & ~pbull, bear, bear & ~pbear, bull, P, 100, 200, c,
                   "mt5_21861_AnyRangeCldTail_Tm", tf, 60, maxhold=1500)


def X16615(D, c):
    """Exp_Trigger_Line（H4）：WT（线性回归终点 24）上穿/下穿 LSMA 触发线。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    wt, ls = ind_trigger_line(B)
    return cross_net(D, B, wt, ls, P, c, "mt5_16615_Trigger_Line", tf, 30)


def X21119(D, c):
    """Exp_XPeriodCandle（H4）：平滑蜡烛颜色由空变多 → 开多，多 → 平空；反之对称。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_xperiod_candle(B); pc = sh(col)
    with np.errstate(invalid="ignore"):
        up = col < 1; dn = col > 1
        bo = up & (pc > 0); so = dn & (pc < 2)
    return exp_net(D, B, bo, dn, so, up, P, 100, 200, c, "mt5_21119_XPeriodCandle", tf, 45)


def X21886(D, c):
    """Exp_Iin_MA_Signal（H1）：EMA10/SMA22 交叉箭头开仓并平反向。"""
    tf = "H1"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    up, dn = ind_iin_ma(B)
    return arrows_net(D, B, up, dn, P, c, "mt5_21886_Iin_MA_Signal", tf, 30)


def X13644(D, c):
    """Exp_FractalAMA_MBK（H4）：FRAMA 上穿/下穿其触发线。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    fr, tg = ind_frama_mbk(B)
    return cross_net(D, B, fr, tg, P, c, "mt5_13644_FractalAMA_MBK", tf, 40)


def X22516(D, c):
    """Exp_UltraFatl_Duplex（H12）：Bulls 上穿 Bears → 开多（多单本子），Bears > Bulls → 平多；空单本子对称。"""
    tf = "H12"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    bu, be = ind_ultrafatl(B)
    with np.errstate(invalid="ignore"):
        bo = (bu > be) & (sh(bu) <= sh(be)); bc = be > bu
        so = (bu < be) & (sh(bu) >= sh(be)); sc = be < bu
    return exp_duplex(D, B, bo, bc, so, sc, P, 100, 200, c, "mt5_22516_UltraFatl_Duplex", tf, 110)


def X12581(D, c):
    """Exp_Simple_Trading_System（H6）：EMA2 与 4 根前比较 + 收盘位置 + 阴阳线的反转箭头，开仓并平反向。"""
    tf = "H6"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    up, dn = ind_simple_ts(B)
    return arrows_net(D, B, up, dn, P, c, "mt5_12581_Simple_Trading_System", tf, 25)


def X20953(D, c):
    """Exp_Sinewave2_X2：H6 的 LeadSine 与 Sine 比较定趋势，M30 的 LeadSine 上穿/下穿 Sine 顺势开仓；逆趋势平仓。"""
    Bb = tf_bars(D, "H6"); Pb = tf_points(D, Bb, "H6")
    sb, lb = ind_sinewave2(Bb, Pb)
    with np.errstate(invalid="ignore"):
        tb = np.where(lb < sb, -1, np.where(lb > sb, 1, 0)).astype(float)
    tb[:110] = 0
    tf = "M30"; Bs = tf_bars(D, tf); P = tf_points(D, Bs, tf)
    k = htf_map(Bs, tf, Bb, "H6"); trend = np.where(k >= 0, tb[np.clip(k, 0, None)], 0.0)
    ss, ls_ = ind_sinewave2(Bs, P)
    with np.errstate(invalid="ignore"):
        bo = (sh(ls_) <= sh(ss)) & (ls_ > ss); so = (sh(ls_) >= sh(ss)) & (ls_ < ss)
    return x2_net(D, Bs, trend, bo, so, P, c, "mt5_20953_Sinewave2_X2", tf, 110)


def X21210(D, c):
    """Exp_BrainTrend2_AbsolutelyNoLagLwma（H4）：A = BrainTrend2 颜色转多/转空，B = LWMA(LWMA) 转升/转降；
    A、B 各有独立的多单和空单（4 个 magic），止损 100 点、止盈 200 点。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    ca = ind_braintrend2(B); a1 = sh(ca)
    with np.errstate(invalid="ignore"):
        A_up = ca < 2; A_dn = ca > 2
        A_bo = A_up & (a1 > 1); A_so = A_dn & (a1 < 3)
    cb = ind_nolag_lwma(B); b1 = sh(cb)
    with np.errstate(invalid="ignore"):
        B_bo = (cb == 2) & (b1 != 2); B_so = (cb == 0) & (b1 != 0)
        B_bc = cb == 0; B_sc = cb == 2
    ea = "mt5_21210_BrainTrend2_NoLagLwma"
    return (exp_duplex(D, B, A_bo, A_dn, A_so, A_up, P, 100, 200, c, ea, tf, 15) +
            exp_duplex(D, B, B_bo, B_bc, B_so, B_sc, P, 100, 200, c, ea, tf, 20))


def X20976(D, c):
    """Exp_AbsolutelyNoLagLwma_X2：H6 的 LWMA(LWMA7) 颜色定趋势（升 +1、降 −1、平 0），M30 颜色刚变升/降顺势开仓；逆趋势平仓。"""
    Bb = tf_bars(D, "H6"); cb = ind_nolag_lwma(Bb)
    tb = np.where(cb == 0, -1.0, np.where(cb == 2, 1.0, 0.0)); tb[:20] = 0
    tf = "M30"; Bs = tf_bars(D, tf); P = tf_points(D, Bs, tf)
    k = htf_map(Bs, tf, Bb, "H6"); trend = np.where(k >= 0, tb[np.clip(k, 0, None)], 0.0)
    cs = ind_nolag_lwma(Bs); ps = sh(cs)
    with np.errstate(invalid="ignore"):
        bo = (cs == 2) & (ps < 2); so = (cs == 0) & (ps > 0)
    return x2_net(D, Bs, trend, bo, so, P, c, "mt5_20976_NoLagLwma_X2", tf, 20)


def X22298(D, c):
    """Exp_Skyscraper_Fix_Duplex（H4）：多单本子：Buy 箭头开多、出现 Dn 线（空头趋势）平多；空单本子：Sell 箭头开空、出现 Up 线平空。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    up, dn, buy, sell, _ = ind_skyscraper(B)
    return exp_duplex(D, B, buy, dn != 0, sell, up != 0, P, 100, 200, c, "mt5_22298_Skyscraper_Fix_Duplex", tf, 30)


def X21557(D, c):
    """Exp_Rj_SlidingRangeRj_Digit_System_Tm_Plus（H8）：收盘突破滑动区间（取整到 10 点）的颜色刚变多/空开仓，反色平仓；
    持仓满 1920 分钟平仓。"""
    tf = "H8"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_rj_sliding(B, P); pc = sh(col)
    with np.errstate(invalid="ignore"):
        bull = (col == 2) | (col == 3); bear = (col == 0) | (col == 1)
        pbull = (pc == 2) | (pc == 3); pbear = (pc == 0) | (pc == 1)
    return exp_net(D, B, bull & ~pbull, bear, bear & ~pbear, bull, P, 100, 200, c,
                   "mt5_21557_Rj_SlidingRange_Tm", tf, 15, maxhold=1920)


def X15240(D, c):
    """Exp_WPRSIsignal（H1）：WPR27 穿 −20/−80 + RSI27 过滤的箭头开仓并平反向。"""
    tf = "H1"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    up, dn = ind_wprsi(B)
    return arrows_net(D, B, up, dn, P, c, "mt5_15240_WPRSIsignal", tf, 45)


def X16214(D, c):
    """Exp_BalanceOfPower_Histogram（H4）：T3 平滑 BOP 由降转升 → 开多、升 → 平空；反之对称。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    v = ind_bop_hist(B, P)
    return slope_net(D, B, v, P, c, "mt5_16214_BalanceOfPower_Hist", tf, 25, strict_prev=True)


def X16222(D, c):
    """Exp_RVIDiff（H6）：T3 平滑 (RVI − 信号) 由降转升 → 开多、升 → 平空；反之对称（前一根比较含相等）。"""
    tf = "H6"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    v = ind_rvidiff(B)
    return slope_net(D, B, v, P, c, "mt5_16222_RVIDiff", tf, 25, strict_prev=False)


def X15764(D, c):
    """Exp_iRSISign（H1）：RSI14 上穿 30 / 下穿 70 箭头开仓并平反向。"""
    tf = "H1"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    up, dn = ind_irsisign(B)
    return arrows_net(D, B, up, dn, P, c, "mt5_15764_iRSISign", tf, 20)


def X13788(D, c):
    """Exp_Ichimoku_Osc（H8）：JJMA 平滑一目振荡器由降转升 → 开多、升 → 平空；反之对称（前一根比较含相等）。"""
    tf = "H8"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    v = ind_ichimoku_osc(B)
    return slope_net(D, B, v, P, c, "mt5_13788_Ichimoku_Osc", tf, 90, strict_prev=False)


def X22346(D, c):
    """Exp_Skyscraper_Fix_ColorAML（H4）：A = Skyscraper 颜色线转多/转空，B = ColorAML 颜色转升/转降；
    A、B 各有独立的多单和空单（4 个 magic），止损 100、止盈 200 点。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    _, _, _, _, ca = ind_skyscraper(B); pa = sh(ca)
    with np.errstate(invalid="ignore"):
        A_bo = (ca == 0) & (pa != 0); A_so = (ca == 1) & (pa != 1)
        A_bc = ca == 1; A_sc = ca == 0
    _, cb = ind_color_aml(B, P); pb = sh(cb)
    with np.errstate(invalid="ignore"):
        B_bo = (cb == 2) & (pb != 2); B_so = (cb == 0) & (pb != 0)
        B_bc = cb == 0; B_sc = cb == 2
    ea = "mt5_22346_Skyscraper_ColorAML"
    return (exp_duplex(D, B, A_bo, A_bc, A_so, A_sc, P, 100, 200, c, ea, tf, 30) +
            exp_duplex(D, B, B_bo, B_bc, B_so, B_sc, P, 100, 200, c, ea, tf, 30))


def X21359(D, c):
    """Exp_BykovTrend_ColorX2MA_MMRec（H2）：同 21216 的两套系统（BykovTrend_V2 颜色、ColorX2MA 颜色，4 个 magic），
    周期 H2、止损 100、止盈 250 点；MMRec（亏损后减手数）忽略。"""
    tf = "H2"; B = tf_bars(D, tf); P = tf_points(D, B, tf); ea = "mt5_21359_BykovTrend_ColorX2MA_MMRec"
    ca = ind_bykov(B).astype(float); pa = sh(ca)
    with np.errstate(invalid="ignore"):
        A = exp_duplex(D, B, (ca < 2) & (pa > 1), ca > 2, (ca > 2) & (pa < 3), ca < 2, P, 100, 250, c, ea, tf, 14)
    _, cb = ind_color_x2ma(B); cb = cb.astype(float); pb = sh(cb)
    with np.errstate(invalid="ignore"):
        Bk = exp_duplex(D, B, (cb == 1) & (pb != 1), cb == 2, (cb == 2) & (pb != 2), cb == 1, P, 100, 250, c, ea, tf, 46)
    return sorted(A + Bk, key=lambda x: x["s"])


def X16786(D, c):
    """Exp_CenterOfGravityCandle（H6）：重心蜡烛颜色刚变 2（O<C）→ 开多，2 → 平空；刚变 0 → 开空，0 → 平多。"""
    tf = "H6"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_cog_candle(B); pc = sh(col)
    with np.errstate(invalid="ignore"):
        up = col == 2; dn = col == 0
        bo = up & (pc != 2); so = dn & (pc != 0)
    return exp_net(D, B, bo, dn, so, up, P, 100, 200, c, "mt5_16786_CenterOfGravityCandle", tf, 20)


def X15900(D, c):
    """Exp_Donchian_Channels_System（H4）：收盘突破 2 根前的唐奇安（±2%）上轨颜色刚出现 → 开多，上轨外 → 平空；下轨对称。"""
    tf = "H4"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    col = ind_donchian_sys(B); pc = sh(col)
    with np.errstate(invalid="ignore"):
        up = col > 2; dn = col < 2
        bo = up & (pc < 3); so = dn & (pc > 1)
    return exp_net(D, B, bo, dn, so, up, P, 100, 200, c, "mt5_15900_Donchian_Channels_System", tf, 25)


def X15186(D, c):
    """Exp_ASCtrend（H1）：ASCtrend 箭头开仓并平反向。"""
    tf = "H1"; B = tf_bars(D, tf); P = tf_points(D, B, tf)
    up, dn = ind_asctrend(B)
    return arrows_net(D, B, up, dn, P, c, "mt5_15186_ASCtrend", tf, 20)


def X21144(D, c):
    """Exp_XPeriodCandle_X2：H6 的 XPeriodCandle 颜色定趋势（0 → +1、2 → −1），M30 颜色刚变多/空顺势开仓；逆趋势平仓。"""
    Bb = tf_bars(D, "H6"); cb = ind_xperiod_candle(Bb)
    tb = np.where(cb == 2, -1.0, np.where(cb == 0, 1.0, 0.0)); tb[:45] = 0
    tf = "M30"; Bs = tf_bars(D, tf); P = tf_points(D, Bs, tf)
    k = htf_map(Bs, tf, Bb, "H6"); trend = np.where(k >= 0, tb[np.clip(k, 0, None)], 0.0)
    cs = ind_xperiod_candle(Bs); ps = sh(cs)
    with np.errstate(invalid="ignore"):
        bo = (cs == 0) & (ps > 0); so = (cs == 2) & (ps < 2)
    return x2_net(D, Bs, trend, bo, so, P, c, "mt5_21144_XPeriodCandle_X2", tf, 45)


FUNCS = [X21861, X16615, X21119, X21886, X13644, X22516, X12581, X20953, X21210, X20976, X22298, X21557,
         X15240, X16214, X16222, X15764, X13788, X22346, X21359, X16786, X15900, X15186, X21144]
