# -*- coding: utf-8 -*-
"""第 38 批：list_38.json 里能翻成规则的 Exp_ 系列 EA（Nikolay Kositsin，MQL5）。规则见 rules_38.md，25 个的去留见 triage_38.json。
本批的自定义指标都翻在这里（每个指标一个函数）：CMO、FiboCandles、BrainTrend2_V2、AbsolutelyNoLagLwma、X2MACandle、
Karacatica、ForceTrend、SilverTrend_Signal、ColorX2MA_Digit、ColorDM_361、TDI-2、AroonOscillator(+SignAlert)、CGOscillator、
Instantaneous_TrendFilter、XFatlXSatlCloud、ColorZeroLAG_MA、ColorHMA、XAng_Zad_C、WAMI、PChannel_System、PA_Oscillator、Sidus。
TradeAlgorithms.mqh 的统一处理见 TRADEALGO.md：信号在指标周期新 K 线时按刚收盘那根（SignalBar=1 = 我们的第 j 根）算，
第 j+1 根开盘先平后开；每品种（或每个 magic）一个仓位；止损止盈 1000/2000 points（5 位报价）÷10 = 100/200 点。"""
import sys
from smooth import *          # 先导入 smooth，再导入 eng，让 eng 的 sma/ema/lwma 等同名函数生效；smooth 的方法一律写 SM.xxx
import smooth as SM
from eng import *
import numpy as np
import pandas as pd
from numba import njit


# ---------------- 小工具 ----------------
TFMS = {"M30": 30 * MIN, "H1": H, "H4": 4 * H, "H6": 6 * H, "H8": 8 * H}


def bars_tf(D, tf):
    """M30/H1/H4 照 eng 的写法（按 UTC 整点切）；H6/H8 按服务器零点对齐（GUIDE 第 36 批补充）。"""
    if tf in ("H6", "H8"):
        return bars(D, TFMS[tf], SRV)
    return bars(D, TFMS[tf])


def htf_map(Bl, Bh, ms_l, ms_h, arr, fill=np.nan):
    """把高周期 Bh 上的数组映射到低周期 Bl：低周期第 j 根收盘时刻，取「收盘时刻 ≤ 它」的最近一根已收盘高周期 K 线的值。"""
    idx = np.searchsorted(Bh["t"] + ms_h, Bl["t"] + ms_l, side="right") - 1
    a = np.asarray(arr, float)
    return np.where(idx >= 0, a[np.maximum(idx, 0)], fill)


def pts(D, B, tf):
    """1 点 = ATR14 ÷ PTS[周期]；H6/H8 用最近已收盘 H4（服务器零点对齐）的 ATR14 ÷ 25。"""
    if tf in PTS:
        return atr(B, 14) / PTS[tf]
    B4 = bars(D, 4 * H, SRV)
    return htf_map(B, B4, TFMS[tf], 4 * H, atr(B4, 14) / PTS["H4"])


def stopsP(P, slp, tpp, trp):
    def f(j, d, e):
        p = P[j]
        return (e - d * slp * p) if slp else 0.0, (e + d * tpp * p) if tpp else 0.0, (trp * p) if trp else 0.0
    return f


def run_book2(D, B, ent, exl, exs, stops, mode, coin, ea, tf, maxhold=MAXHOLD_MIN, overlap=False, force=None):
    """同 eng.run_book，但平多 exl / 平空 exs 是两个独立的布尔数组（同一根可能同时平多和平空）。
    force：排好序的 1 分钟下标数组，持仓碰到其中任何一分钟就在该分钟开盘价强平（21654 的 23:59 平仓）。"""
    o, h, l = D["o"], D["h"], D["l"]; first = B["first"]; nb = len(first); n = len(o); out = []; free_at = 0
    il = np.flatnonzero(exl); isx = np.flatnonzero(exs)
    for j in np.flatnonzero(ent != 0):
        if j + 1 >= nb: break
        s = first[j + 1]
        if not overlap and s < free_at: continue
        d = int(ent[j]); arr = il if d > 0 else isx; k = np.searchsorted(arr, j + 1)
        cap = first[arr[k] + 1] if (k < len(arr) and arr[k] + 1 < nb) else n
        cap = min(cap, s + maxhold, n)
        if force is not None:
            q = np.searchsorted(force, s)
            if q < len(force): cap = min(cap, int(force[q]))
        if cap <= s: continue
        sl, tp, trl = stops(j, d, o[s])
        if not (np.isfinite(sl) and np.isfinite(tp) and np.isfinite(trl)): continue
        m, px, why = sim(o, h, l, s, cap, d, o[s], sl, tp, trl, mode, False)
        out.append(rec(D, ea, coin, tf, s, m, d, o[s], px, why)); free_at = m if why == 0 else m + 1
    return out


def _clean(a, warm):
    a = np.asarray(a, bool).copy(); a[:warm] = False; return a


def exp_net(D, B, bo, bc, so, sc, P, c, ea, tf, slp=100, tpp=200, warm=50, force=None):
    """净额账户、一个仓位（TradeAlgorithms 点数版 Buy/SellPositionOpen + Close）：
    第 j 根收盘置标志，j+1 开盘先平（bc 平多 / sc 平空）后开（bo 开多优先于 so 开空；有仓就不开）。"""
    bo, bc, so, sc = (_clean(x, warm) for x in (bo, bc, so, sc))
    ent = np.where(bo, 1, np.where(so, -1, 0))
    return run_book2(D, B, ent, bc, sc, stopsP(P, slp, tpp, 0), 0, c, ea, tf, force=force)


def exp_hedge(D, B, bo, bc, so, sc, P, c, ea, tf, slp=100, tpp=200, warm=50, force=None):
    """多空两个 magic 各自一个仓位（*_M / *_M1 函数，对冲账户）：多单簿和空单簿互不影响。"""
    bo, bc, so, sc = (_clean(x, warm) for x in (bo, bc, so, sc))
    z = np.zeros(len(bo), bool); st = stopsP(P, slp, tpp, 0)
    tl = run_book2(D, B, np.where(bo, 1, 0), bc, z, st, 0, c, ea, tf, force=force)
    ts = run_book2(D, B, np.where(so, -1, 0), z, sc, st, 0, c, ea, tf, force=force)
    return sorted(tl + ts, key=lambda r: (r["s"], r["d"]))


def arrow_close(up, dn):
    """箭头型 Exp_ EA 的平仓标志：本根有上箭头 → 平空、有下箭头 → 平多；本根两种箭头都没有时，
    往前找最近一根有箭头的 K 线（同一根先看上箭头）：上箭头 → 平空，下箭头 → 平多。返回 (平多 bc, 平空 sc)。"""
    up = np.asarray(up, bool); dn = np.asarray(dn, bool); n = len(up)
    lb = np.zeros(n, int); ld = 0
    for i in range(n):
        lb[i] = ld
        if up[i]: ld = 1
        elif dn[i]: ld = -1
    none = ~up & ~dn
    return dn | (none & (lb == -1)), up | (none & (lb == 1))


def shf(x, k=1):
    return sh(np.asarray(x, float), k)



# ColorDM_361（16681）的两组 FIR 系数，照源码抄（Res1 65 个、Res2 61 个；下标 k 对应 bar-k）
DM361_R1 = np.array([-0.057943686277445900, -0.043658266634319700, +0.016893339337967300, +0.110448213843891000, +0.205220247113110000, +0.264664029548369000, +0.264664029548369000, +0.205220247113110000, +0.110448213843891000, +0.016893339337967300, -0.043658266634319700, -0.057943686277445900, -0.034834636631794200, +0.002212354734218340, +0.028933121721909400, +0.032424401776343200, +0.015569833996195800, -0.007660554868813180, -0.022138347829420900, -0.020552990368271800, -0.006433347602730440, +0.009627481503821010, +0.017394469333231100, +0.013176086997509700, +0.001209424586624090, -0.010002709133594700, -0.013505578777899800, -0.008035831519405070, +0.001903891095510710, +0.009480467257466930, +0.010166090979082400, +0.004303104789688430, -0.003659787203963280, -0.008411956859246820, -0.007282846005800100, -0.001620704470705190, +0.004466014467332310, +0.007048985722291220, +0.004847799927165300, -0.000217319809293247, -0.004603538852047050, -0.005574817063020290, -0.002877047191674200, +0.001371504969476030, +0.004280506570424680, +0.004136269885199370, +0.001361513374633290, -0.001973820228459360, -0.003675699277522370, -0.002836788589562860, -0.000284631689719810, +0.002153387731732640, +0.002934855205103340, +0.001758962821343280, -0.000389897847025107, -0.002031006983868290, -0.002197277408694140, -0.000975033303736501, +0.000693883112457725, +0.001751056105124850, +0.001683817123497210, +0.000645916394658871, -0.001229513645906610, -0.005497165615453070, +0.001719892732445040])
DM361_R2 = np.array([+0.210642090317950000, +0.271656355551084000, +0.271656355551084000, +0.210642090317950000, +0.113366214899538000, +0.017339655129830400, -0.044811701929405100, -0.059474537088348700, -0.035754954878029800, +0.002270804329963180, +0.029697524121816400, +0.033281042507046500, +0.015981183265287400, -0.007862943901791450, -0.022723234810281000, -0.021095992789986800, -0.006603314272564040, +0.009881836012723110, +0.017854024794657900, +0.013524194354160800, +0.001241377137939080, -0.010266977018020800, -0.013862391185810200, -0.008248135223019260, +0.001954191195740410, +0.009730937704226890, +0.010434675351580300, +0.004416791230436310, -0.003756477431473020, -0.008634197655553740, -0.007475256109987750, -0.001663522884800100, +0.004584004921651760, +0.007235217324080300, +0.004975877012459140, -0.000223061318466289, -0.004725162649865770, -0.005722101672782540, -0.002953057716881230, +0.001407739624700190, +0.004393595974558090, +0.004245548609330800, +0.001397484055608480, -0.002025967830578520, -0.003772809896144160, -0.002911735497357070, -0.000292151553936419, +0.002210279441029960, +0.003012392996694690, +0.001805433970046320, -0.000400198804275733, -0.002084665438964100, -0.002255328667062000, -0.001000793323845250, +0.000712215248254048, +0.001797318361302890, +0.001728302950591050, +0.000662981267470111, -0.001261996942755200, -0.005642398702623070, +0.001765331663815800])

# =====================================================================================
# 指标
# =====================================================================================
def cmo_ind(B, n=14):
    """19502 CMO.mq5：MA = iMA(n, SMA, 收盘)；dP = MA[t]−MA[t−1]；最近 n 个 dP 的上涨和 Su、下跌和 Sd；
    CMO = (Su−Sd)/(Su+Sd)×100（和为 0 时 0）。第二条线恒为 0。"""
    ma = sma(B["c"], n); d = np.r_[np.nan, np.diff(ma)]
    su = pd.Series(np.maximum(d, 0)).rolling(n).sum().to_numpy()
    sd = pd.Series(np.maximum(-d, 0)).rolling(n).sum().to_numpy()
    s = su + sd
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(s != 0, (su - sd) / s * 100, np.where(np.isfinite(s), 0.0, np.nan))


@njit(cache=False)
def _fibocandles(o, h, l, c, period, level):
    n = len(c); col = np.full(n, np.nan); trend = 0
    for i in range(period, n):
        mh = h[i - period + 1]; ml = l[i - period + 1]
        for k in range(i - period + 2, i + 1):
            if h[k] > mh: mh = h[k]
            if l[k] < ml: ml = l[k]
        rng = mh - ml
        if o[i] > c[i]:
            if not (trend < 0 and rng * level < c[i] - ml): trend = 1
            else: trend = -1
        else:
            if not (trend > 0 and rng * level < mh - c[i]): trend = -1
            else: trend = 1
        if trend == 1:
            eo = max(o[i], c[i]); ec = min(o[i], c[i])
        else:
            eo = min(o[i], c[i]); ec = max(o[i], c[i])
        col[i] = 1.0 if eo > ec else 0.0
    return col


def fibocandles(B, period=10, level=0.236):
    """15189 FiboCandles：近 period 根（含本根）最高 mh、最低 ml；阴线(O>C)：除非(trend<0 且 range×level < C−ml)否则 trend=+1；
    其它：除非(trend>0 且 range×level < mh−C)否则 trend=−1。颜色缓冲(4)：trend=+1 且 O≠C 时为 1，否则 0。"""
    return _fibocandles(B["o"], B["h"], B["l"], B["c"], period, level)


@njit(cache=False)
def _braintrend2(o, h, l, c, P):
    n = len(c); col = np.full(n, np.nan); vals = np.zeros(P); glava = 0; river = False; em = 0.0
    dartp = 7.0; cecf = 0.7
    for i in range(P + 1, n):
        s1 = c[i - 1]; tr = h[i] - l[i]
        if abs(h[i] - s1) > tr: tr = abs(h[i] - s1)
        if abs(l[i] - s1) > tr: tr = abs(l[i] - s1)
        vals[glava] = tr; a = 0.0; w = float(P); cur = glava
        for J in range(P):
            a += vals[cur] * w; w -= 1.0; cur -= 1
            if cur == -1: cur = P - 1
        a = 2.0 * a / (dartp * (dartp + 1.0))
        glava += 1
        if glava == P: glava = 0
        wid = cecf * a
        if river and l[i] < em - wid:
            river = False; em = h[i]
        if (not river) and h[i] > em + wid:
            river = True; em = l[i]
        if river and l[i] > em: em = l[i]
        if (not river) and h[i] < em: em = h[i]
        if river: col[i] = 0.0 if o[i] <= c[i] else 1.0
        else: col[i] = 4.0 if o[i] >= c[i] else 3.0
    return col


def braintrend2(B, atr_period=7):
    """22392 BrainTrend2_V2：TR 的加权均值（权重 7..1 ÷ 28）× 0.7 = widcha；river 状态翻转规则照源码（点差按 0）。
    颜色：river 为真 0（阳）/1（阴），否则 4（阴）/3（阳）。初始状态：源码 OnCalculate 第一次就用全局 river_=false、Emaxtra_=0、
    Values_=0 覆盖了初始化值，这里照此。"""
    return _braintrend2(B["o"], B["h"], B["l"], B["c"], atr_period)


def color_slope(x, start=0):
    """颜色 2 上升 / 0 下降 / 1 持平（AbsolutelyNoLagLwma、ColorDM_361 等）。"""
    x = np.asarray(x, float); p = shf(x)
    col = np.where(p < x, 2.0, np.where(p > x, 0.0, 1.0))
    col[~(np.isfinite(x) & np.isfinite(p))] = np.nan; col[:start] = np.nan
    return col


def abs_nolag_lwma(B, length=7):
    """22392 AbsolutelyNoLagLwma：LWMA(收盘, 7) 再做一次 LWMA(7)；颜色缓冲(1) 2 升 0 降 1 平。"""
    l2 = lwma(lwma(B["c"], length), length)
    return color_slope(l2, 2 * length + 1)


def x2macandle(B, m1=0, l1=12, p1=15, m2=4, l2=5, p2=15):
    """22392 X2MACandle：开/收各做 XMA(SMA12) → XMA(JJMA5, phase 15, begin=GetStartBars(SMA,12)=12)。
    Gap=10 在源码里直接和 |open−close| 的价格差比较（没乘 _Point），外汇上恒成立 ⇒ 烛体开盘 = 上一根的平滑收盘，
    颜色 = 平滑收盘相对上一根：2 升 / 0 降 / 1 平。"""
    sb = SM.get_start_bars(m1, l1, p1)
    C = SM.xma(m2, SM.xma(m1, B["c"], l1, p1, begin=0), l2, p2, begin=sb)
    return color_slope(C, sb + SM.get_start_bars(m2, l2, p2) + 1)


@njit(cache=False)
def _mt5_di(h, l, c, n):
    """MT5 ADX.mq5 的 +DI/−DI：每根 100×DM/TR，再做 EMA(2/(n+1))，从 0 起算。"""
    N = len(h); pdi = np.zeros(N); ndi = np.zeros(N); pr = 2.0 / (n + 1.0)
    for i in range(1, N):
        tp = h[i] - h[i - 1]; tn = l[i - 1] - l[i]
        if tp < 0: tp = 0.0
        if tn < 0: tn = 0.0
        if tp > tn: tn = 0.0
        elif tp < tn: tp = 0.0
        else:
            tp = 0.0; tn = 0.0
        tr = max(max(abs(h[i] - l[i]), abs(h[i] - c[i - 1])), abs(l[i] - c[i - 1]))
        a = 100.0 * tp / tr if tr != 0 else 0.0
        b = 100.0 * tn / tr if tr != 0 else 0.0
        pdi[i] = a * pr + pdi[i - 1] * (1 - pr); ndi[i] = b * pr + ndi[i - 1] * (1 - pr)
    return pdi, ndi


@njit(cache=False)
def _karacatica(c, pdi, ndi, n):
    N = len(c); buy = np.zeros(N, np.bool_); sell = np.zeros(N, np.bool_); ltr = 0
    for i in range(n, N):
        if buy[i - 1]: ltr = 1
        if sell[i - 1]: ltr = 2
        if c[i] > c[i - n] and pdi[i] > ndi[i] and ltr != 1: buy[i] = True
        if c[i] < c[i - n] and pdi[i] < ndi[i] and ltr != 2: sell[i] = True
    return buy, sell


def karacatica(B, period=70):
    """15215 Karacatica：买箭头 = C > C[−70] 且 +DI(70) > −DI(70) 且上一个箭头不是买；卖箭头对称（ltr 记最近箭头）。"""
    pdi, ndi = _mt5_di(B["h"], B["l"], B["c"], period)
    return _karacatica(B["c"], pdi, ndi, period)


@njit(cache=False)
def _forcetrend(h, l, n):
    N = len(h); col = np.full(N, np.nan); Ip = 0.0; Fp = 0.0; last = np.nan
    for i in range(n + 1, N):
        hh = h[i]; ll = l[i]
        for k in range(i - n + 1, i):
            if h[k] > hh: hh = h[k]
            if l[k] < ll: ll = l[k]
        avg = (h[i] + l[i]) / 2.0; res = hh - ll
        if res != 0: F = 0.66 * ((avg - ll) / res - 0.5) + 0.67 * Fp
        else: F = 0.67 * Fp - 0.33
        F = min(max(F, -0.999), 0.999)
        r = 1 - F
        if r != 0: I = np.log((F + 1.0) / r) / 2.0 + Ip / 2.0
        else: I = Ip / 2.0 + 0.5
        if I < 0: last = 1.0
        elif I > 0: last = 0.0
        col[i] = last
        Fp = F; Ip = I
    return col


def forcetrend(B, n=13):
    """18817 ForceTrend：Fisher 变换式递推（0.66/0.67 系数），Ind>0 颜色 0、<0 颜色 1、=0 沿用上一根。"""
    return _forcetrend(B["h"], B["l"], n)


@njit(cache=False)
def _silvertrend(h, l, c, ssp, risk):
    N = len(c); K = 33 - risk; buy = np.zeros(N, np.bool_); sell = np.zeros(N, np.bool_); up = False; old = False
    for i in range(ssp, N):
        smx = l[i]; smn = c[i]
        for k in range(i - ssp + 1, i + 1):
            if smx < h[k]: smx = h[k]
            if smn >= l[k]: smn = l[k]
        lo = smn + (smx - smn) * K / 100.0; hi = smx - (smx - smn) * K / 100.0
        if c[i] < lo: up = False
        if c[i] > hi: up = True
        if up != old and up: buy[i] = True
        if up != old and not up: sell[i] = True
        old = up
    return buy, sell


def silvertrend_signal(B, ssp=9, risk=3):
    """15228 SilverTrend_Signal：近 9 根最高 SsMax（初值 L[0]）、最低 SsMin（初值 C[0]），K = 33−RISK = 30；
    C < SsMin + 30%×区间 → 下行；C > SsMax − 30%×区间 → 上行；状态翻转的那根出箭头。"""
    return _silvertrend(B["h"], B["l"], B["c"], ssp, risk)


@njit(cache=False)
def _round_color(x, u, start):
    n = len(x); col = np.full(n, np.nan); last = 1.0
    for i in range(start, n):
        if not (np.isfinite(x[i]) and np.isfinite(x[i - 1]) and np.isfinite(u[i]) and u[i] > 0):
            continue
        tr = np.floor(x[i] / u[i] + 0.5) - np.floor(x[i - 1] / u[i] + 0.5)
        if tr > 0: last = 0.0
        elif tr < 0: last = 2.0
        col[i] = last
    return col


def colorx2ma_digit(B, P, digit=2):
    """16681 ColorX2MA_Digit：XMA(SMA12) → XMA(JJMA5, phase 15, begin 12)，再按 _Point×10^Digit 取整
    （5 位报价 100 points = 10 点；这里用 10×P[t]，同一根里前后两值用同一个单位取整）；
    颜色：取整后上升 0、下降 2、不变沿用上一根。"""
    sb = SM.get_start_bars(0, 12, 15)
    x2 = SM.xma(4, SM.xma(0, B["c"], 12, 15, begin=0), 5, 15, begin=sb)
    u = 10 ** (digit - 1) * np.asarray(P, float)
    return _round_color(x2, u, sb + 30 + 2)


def colordm361(B):
    """16681 ColorDM_361：In = Σ R2[k]·C[t−k] − Σ R1[k]·C[t−k]（两组 FIR，系数照抄）；颜色 2 升 / 0 降 / 1 平（从第 66 根起）。"""
    c = B["c"]; n = len(c)
    r1 = np.convolve(c, DM361_R1)[:n]; r2 = np.convolve(c, DM361_R2)[:n]
    x = r2 - r1; x[:65] = np.nan
    return color_slope(x, 66)


def tdi2(B, period=20, method=0, phase=15):
    """17455 TDI-2：Mom = C − C[−20]；Direct = 20×XMA(Mom, 20)；TDI = |Direct| − (40×XMA(|Mom|, 40) − |Mom|)。
    begin 照源码：XMA1 begin 20，XMA2/XMA3 begin 20+GetStartBars。返回 (Direct=缓冲1, TDI=缓冲0)。"""
    c = B["c"]; n = len(c); mom = np.full(n, np.nan); mom[period:] = c[period:] - c[:-period]
    m1 = period; m2 = m1 + SM.get_start_bars(method, period, phase)
    ms = period * SM.xma(method, mom, period, phase, begin=m1)
    ma = np.abs(mom)
    mas2 = 2 * period * SM.xma(method, ma, 2 * period, phase, begin=m2)
    return ms, np.abs(ms) - (mas2 - ma)


@njit(cache=False)
def _aroon_osc(h, l, n):
    N = len(h); out = np.full(N, np.nan)
    for bar in range(n - 1, N):
        ih = bar; mx = h[bar]; il = bar; mn = l[bar]
        for i in range(bar, bar - n, -1):
            if h[i] > mx:
                ih = i; mx = h[i]
            if l[i] < mn:
                il = i; mn = l[i]
        out[bar] = 100.0 * (ih - il) / n
    return out


def aroon_sign(B, period=9, up=50, dn=-50):
    """15950 AroonOscillator(9) = 100×(最高点下标 − 最低点下标)/9（9 根含本根，同值取最新）；
    AroonOscillatorSignAlert：上穿 −50（本根 > −50、上一根 ≤ −50）买箭头；下穿 +50 卖箭头。"""
    x = _aroon_osc(B["h"], B["l"], period); p = shf(x)
    with np.errstate(invalid="ignore"):
        return (x > dn) & (p <= dn), (x < up) & (p >= up)


@njit(cache=False)
def _cg(h, l, L):
    N = len(h); cg = np.full(N, np.nan)
    for bar in range(L, N):
        num = 0.0; den = 0.0
        for k in range(L):
            p = (h[bar - k] + l[bar - k]) / 2.0
            num += (1.0 + k) * p; den += p
        cg[bar] = -num / den + (L + 1.0) / 2.0 if den != 0 else 0.0
    return cg


def cg_oscillator(B, L=10):
    """17666 CGOscillator：CG = −Σ(1+k)·中价[t−k] / Σ中价 + (L+1)/2（k=0..L−1）；信号线 = 上一根 CG。返回 (主线, 信号线)。"""
    cg = _cg(B["h"], B["l"], L)
    return cg, shf(cg)


@njit(cache=False)
def _itrend(p, a):
    N = len(p); it = np.zeros(N); trg = np.full(N, np.nan)
    A2 = a * a; K0 = a - A2 / 4.0; K1 = 0.5 * A2; K2 = a - 0.75 * A2; K3 = 2.0 * (1.0 - a); K4 = (1.0 - a) ** 2
    for b in range(min(4, N)): it[b] = p[b]
    for b in range(4, N):
        it[b] = K0 * p[b] + K1 * p[b - 1] - K2 * p[b - 2] + K3 * it[b - 1] - K4 * it[b - 2]
        trg[b] = 2.0 * it[b] - it[b - 2]
    return it, trg


def inst_trendfilter(B, alpha=0.07):
    """13823 Instantaneous_TrendFilter（Ehlers）：前 4 根 = 价格，之后二阶递推；Trigger = 2·IT − IT[−2]。收盘价。返回 (IT, Trigger)。"""
    return _itrend(B["c"], alpha)


def xfatl_xsatl(B):
    """18134 XFatlXSatlCloud：XFATL = JJMA(3, phase 15, begin 39)(FATL(收盘))，XSATL = JJMA(5, 15, begin 69)(SATL(收盘))。
    指标循环从第 39 根开始，FATL/SATL 的环形缓冲只喂第 39 根以后的价格（之前是 0）——这里把前 39 根价格置 0 再算 FIR，与源码一致。"""
    x = B["c"].astype(float).copy(); x[:39] = 0.0
    f = SM.fatl(x, begin=0); s = SM.satl(x, begin=0)
    xf = SM.xma(4, f, 3, 15, begin=39); xs = SM.xma(4, s, 5, 15, begin=39 + 30)
    return xf, xs


def zerolag_ma(B):
    """13194 ColorZeroLAG_MA（EA 参数：SMA12 / JJMA5 phase 15）：x1 = SMA12(收盘)，x2 = JJMA5(x1, begin 12)；ZL = 2·x1 − x2。"""
    x1 = SM.xma(0, B["c"], 12, 15, begin=0)
    x2 = SM.xma(4, x1, 5, 15, begin=SM.get_start_bars(0, 12, 15))
    return 2 * x1 - x2


def color_hma(B, n=13):
    """13715 ColorHMA：LWMA(n/2=6) 和 LWMA(13) 用 Kositsin CMoving_Average::LWMASeries；dma = 2·LWMA6 − LWMA13；HMA = LWMA(3)(dma, begin 13)。"""
    c = B["c"]; h2 = n // 2; sq = int(np.floor(np.sqrt(n)))
    dma = 2 * SM.lwma(c, h2, begin=0) - SM.lwma(c, n, begin=0)
    return SM.lwma(dma, sq, begin=n)


@njit(cache=False)
def _angzad(p, ki):
    N = len(p); Z = np.full(N, np.nan); Z2 = np.full(N, np.nan)
    if N < 3: return Z, Z2
    zp = p[2]; z2p = p[2]; z = zp; z2 = z2p
    for b in range(2, N):
        pr = p[b]; pp = p[b - 1]
        if pr > z and pr > pp: z = zp + (pr - zp) / ki
        if pr < z and pr < pp: z = zp + (pr - zp) / ki
        if pr > z2 and pr < pp: z2 = z2p + (pr - z2p) / ki
        if pr < z2 and pr > pp: z2 = z2p + (pr - z2p) / ki
        Z[b] = z; Z2[b] = z2; zp = z; z2p = z2
    return Z, Z2


def xang_zad_c(B, ki=4.000001, length=7, phase=15):
    """21654 XAng_Zad_C：z 只在价格高于 z 且上涨、或低于 z 且下跌时向价格靠 1/ki；z2 在反向时靠近；
    两条线各做 JJMA(7, phase 15, begin 2)。返回 (Up=缓冲0, Dn=缓冲1)。"""
    Z, Z2 = _angzad(B["c"].astype(float), ki)
    return SM.xma(4, Z, length, phase, begin=2), SM.xma(4, Z2, length, phase, begin=2)


def wami(B, p1=4, p2=13, p3=13, ps=4):
    """21092 WAMI：diff = C − C[−1]；SMA4 → SMA13 → SMA13 = WAMI，信号线 = SMA4(WAMI)（除以 _Point 只是缩放，不影响比较）。"""
    d = np.r_[0.0, np.diff(B["c"])]
    w = sma(sma(sma(d, p1), p2), p3)
    return w, sma(w, ps)


def pchannel_color(B, period=20, shift=2):
    """15906 PChannel_System：HH/LL = 近 20 根（含本根）最高/最低；C > HH[−2] → 颜色 4（阳）/3（阴）；C < LL[−2] → 0（阴）/1（阳）；否则 2。"""
    hh = pd.Series(B["h"]).rolling(period).max().to_numpy(); ll = pd.Series(B["l"]).rolling(period).min().to_numpy()
    o, c = B["o"], B["c"]; uh = shf(hh, shift); dl = shf(ll, shift)
    with np.errstate(invalid="ignore"):
        col = np.full(len(c), 2.0)
        col = np.where(c > uh, np.where(o <= c, 4.0, 3.0), col)
        col = np.where(c < dl, np.where(o > c, 0.0, 1.0), col)
    col[~np.isfinite(dl)] = np.nan
    return col


def pa_oscillator(B):
    """14344 PA_Oscillator：macd = EMA12 − EMA26（Kositsin EMA，begin 0）；Ind = macd − 上一根 macd；颜色 0（>0）/2（<0）/1。"""
    m = SM.xma(1, B["c"], 12, 15, begin=0) - SM.xma(1, B["c"], 26, 15, begin=0)
    ind = m - shf(m)
    col = np.where(ind > 0, 0.0, np.where(ind < 0, 2.0, 1.0)); col[~np.isfinite(ind)] = np.nan; col[:27] = np.nan
    return col


def sidus(B):
    """15227 Sidus：买箭头 = LWMA5 上穿 LWMA8（本根 >、上一根 ≤），或 LWMA8 > EMA28 且 上一根 LWMA8 ≤ 本根 EMA28（源码比较用了本根 EMA，照字面）；
    卖箭头对称。FastEMA(18) 没被用到。Digit=0。"""
    c = B["c"]; f = lwma(c, 5); s = lwma(c, 8); e = ema(c, 28); fp, sp = shf(f), shf(s)
    with np.errstate(invalid="ignore"):
        up = ((f > s) & (fp <= sp)) | ((s > e) & (sp <= e))
        dn = ((f < s) & (fp >= sp)) | ((s < e) & (sp >= e))
    return up, dn


# =====================================================================================
# 各 EA
# =====================================================================================
def X19502(D, c):   # Exp_CMO_Duplex（H4，多空两个 magic 独立）
    B = bars_tf(D, "H4"); P = pts(D, B, "H4"); x = cmo_ind(B, 14); p = shf(x)
    with np.errstate(invalid="ignore"):
        bo = (x > 0) & (p <= 0); bc = x < 0; so = (x < 0) & (p >= 0); sc = x > 0
    return exp_hedge(D, B, bo, bc, so, sc, P, c, "mt5_19502_CMO_Duplex", "H4", warm=20)


def X15189(D, c):   # Exp_FiboCandles（H1）
    B = bars_tf(D, "H1"); P = pts(D, B, "H1"); col = fibocandles(B, 10, 0.236); p = shf(col)
    bo = (p == 1) & (col == 0); so = (p == 0) & (col == 1)
    return exp_net(D, B, bo, col == 1, so, col == 0, P, c, "mt5_15189_FiboCandles", "H1", warm=15)


def X22392(D, c):   # Exp_BrainTrend2_AbsolutelyNoLagLwma_X2MACandle_MMRec（H6，三套系统 × 多空各一个 magic）
    B = bars_tf(D, "H6"); P = pts(D, B, "H6"); ea = "mt5_22392_BT2_NoLagLwma_X2MACandle"; out = []
    a = braintrend2(B, 7); ap = shf(a)
    with np.errstate(invalid="ignore"):
        out += exp_hedge(D, B, (a < 2) & (ap > 1), a > 2, (a > 2) & (ap < 3), a < 2, P, c, ea, "H6", 200, 500, warm=15)
    for col, slp, tpp in ((abs_nolag_lwma(B, 7), 200, 500), (x2macandle(B), 100, 200)):
        cp = shf(col)
        out += exp_hedge(D, B, (col == 2) & (cp != 2), col == 0, (col == 0) & (cp != 0), col == 2, P, c, ea, "H6", slp, tpp, warm=50)
    return sorted(out, key=lambda r: (r["s"], r["d"]))


def X15215(D, c):   # Exp_Karacatica（H1）
    B = bars_tf(D, "H1"); P = pts(D, B, "H1"); up, dn = karacatica(B, 70); bc, sc = arrow_close(up, dn)
    return exp_net(D, B, up, bc, dn, sc, P, c, "mt5_15215_Karacatica", "H1", warm=80)


def X18817(D, c):   # Exp_ForceTrend（H4）
    B = bars_tf(D, "H4"); P = pts(D, B, "H4"); col = forcetrend(B, 13); p = shf(col)
    return exp_net(D, B, (col == 0) & (p != 0), col == 1, (col == 1) & (p != 1), col == 0, P, c, "mt5_18817_ForceTrend", "H4", warm=20)


def X15228(D, c):   # Exp_SilverTrend（H1）
    B = bars_tf(D, "H1"); P = pts(D, B, "H1"); up, dn = silvertrend_signal(B, 9, 3); bc, sc = arrow_close(up, dn)
    return exp_net(D, B, up, bc, dn, sc, P, c, "mt5_15228_SilverTrend", "H1", warm=15)


def X16681(D, c):   # Exp_X2MA_Digit_DM_361（H4 趋势 + M30 进场）
    B4 = bars_tf(D, "H4"); P4 = pts(D, B4, "H4"); col4 = colorx2ma_digit(B4, P4, 2)
    tr4 = np.where(col4 == 0, 1.0, np.where(col4 == 2, -1.0, 0.0))
    B = bars_tf(D, "M30"); P = pts(D, B, "M30"); T = htf_map(B, B4, TFMS["M30"], TFMS["H4"], tr4, 0.0)
    cd = colordm361(B); cp = shf(cd)
    with np.errstate(invalid="ignore"):
        bo = (T > 0) & (cd == 2) & (cp < 2); so = (T < 0) & (cd == 0) & (cp > 0)
    return exp_net(D, B, bo, T < 0, so, T > 0, P, c, "mt5_16681_X2MA_Digit_DM_361", "M30", warm=80)


def X17455(D, c):   # Exp_TDI-2_ReOpen（H4；加仓部分不做）
    B = bars_tf(D, "H4"); P = pts(D, B, "H4"); up, dn = tdi2(B, 20); upp, dnp = shf(up), shf(dn)
    with np.errstate(invalid="ignore"):
        bo = (up > dn) & (upp <= dnp); so = (up < dn) & (upp >= dnp)
        return exp_net(D, B, bo, up < dn, so, up > dn, P, c, "mt5_17455_TDI2_ReOpen", "H4", warm=60)


def X15950(D, c):   # Exp_AroonOscillatorSignAlert（H4）
    B = bars_tf(D, "H4"); P = pts(D, B, "H4"); up, dn = aroon_sign(B, 9, 50, -50); bc, sc = arrow_close(up, dn)
    return exp_net(D, B, up, bc, dn, sc, P, c, "mt5_15950_AroonOscSign", "H4", warm=17)


def X17666(D, c):   # Exp_CGOscillator_X2（H6 趋势 + M30 进场）
    B6 = bars_tf(D, "H6"); g6, t6 = cg_oscillator(B6, 10)
    with np.errstate(invalid="ignore"):
        tr6 = np.where(g6 < t6, -1.0, np.where(g6 > t6, 1.0, 0.0))
    B = bars_tf(D, "M30"); P = pts(D, B, "M30"); T = htf_map(B, B6, TFMS["M30"], TFMS["H6"], tr6, 0.0)
    g, t = cg_oscillator(B, 10); gp, tp = shf(g), shf(t)
    with np.errstate(invalid="ignore"):
        bo = (T > 0) & (gp <= tp) & (g > t); so = (T < 0) & (gp >= tp) & (g < t)
    return exp_net(D, B, bo, T < 0, so, T > 0, P, c, "mt5_17666_CGOscillator_X2", "M30", warm=20)


def X13823(D, c):   # Exp_Instantaneous_TrendFilter（H4）
    B = bars_tf(D, "H4"); P = pts(D, B, "H4"); it, tg = inst_trendfilter(B, 0.07); itp, tgp = shf(it), shf(tg)
    with np.errstate(invalid="ignore"):
        bo = (tg > it) & (tgp < itp); so = (tg < it) & (tgp > itp)
        return exp_net(D, B, bo, tg < it, so, tg > it, P, c, "mt5_13823_InstTrendFilter", "H4", warm=20)


def X18134(D, c):   # Exp_XFatlXSatlCloud（H8）
    B = bars_tf(D, "H8"); P = pts(D, B, "H8"); xf, xs = xfatl_xsatl(B); fp, sp = shf(xf), shf(xs)
    with np.errstate(invalid="ignore"):
        bo = (xf > xs) & (fp <= sp); so = (xf < xs) & (fp >= sp)
        return exp_net(D, B, bo, xf < xs, so, xf > xs, P, c, "mt5_18134_XFatlXSatlCloud", "H8", warm=110)


def _slope_turn(x):
    p1, p2 = shf(x), shf(x, 2)
    with np.errstate(invalid="ignore"):
        up = p1 < x; dn = p1 > x
        return up & (p2 > p1), up, dn & (p2 < p1), dn


def X13194(D, c):   # Exp_ColorZeroLAG_MA（H4）
    B = bars_tf(D, "H4"); P = pts(D, B, "H4"); bo, upst, so, dnst = _slope_turn(zerolag_ma(B))
    return exp_net(D, B, bo, dnst, so, upst, P, c, "mt5_13194_ColorZeroLAG_MA", "H4", warm=50)


def X13715(D, c):   # Exp_ColorHMA（H8）
    B = bars_tf(D, "H8"); P = pts(D, B, "H8"); bo, upst, so, dnst = _slope_turn(color_hma(B, 13))
    return exp_net(D, B, bo, dnst, so, upst, P, c, "mt5_13715_ColorHMA", "H8", warm=22)


def X21654(D, c):   # Exp_XAng_Zad_C_Tm_MMRec（H4，多空两个 magic；服务器 23:59 强平）
    B = bars_tf(D, "H4"); P = pts(D, B, "H4"); up, dn = xang_zad_c(B); upp, dnp = shf(up), shf(dn)
    with np.errstate(invalid="ignore"):
        bo = (up > dn) & (upp <= dnp); so = (up < dn) & (upp >= dnp); bc = up < dn; sc = up > dn
    force = np.flatnonzero(((D["t"] + SRV) // MIN) % 1440 == 1439)
    return exp_hedge(D, B, bo, bc, so, sc, P, c, "mt5_21654_XAng_Zad_C_Tm", "H4", warm=40, force=force)


def X21092(D, c):   # Exp_WAMI_Cloud_X2（H6 趋势 + M30 进场）
    B6 = bars_tf(D, "H6"); w6, s6 = wami(B6)
    with np.errstate(invalid="ignore"):
        tr6 = np.where(w6 < s6, -1.0, np.where(w6 > s6, 1.0, 0.0))
    B = bars_tf(D, "M30"); P = pts(D, B, "M30"); T = htf_map(B, B6, TFMS["M30"], TFMS["H6"], tr6, 0.0)
    w, s = wami(B); wp, sp = shf(w), shf(s)
    with np.errstate(invalid="ignore"):
        bo = (T > 0) & (wp <= sp) & (w > s); so = (T < 0) & (wp >= sp) & (w < s)
    return exp_net(D, B, bo, T < 0, so, T > 0, P, c, "mt5_21092_WAMI_Cloud_X2", "M30", warm=40)


def X15906(D, c):   # Exp_PChannel_System（H4）
    B = bars_tf(D, "H4"); P = pts(D, B, "H4"); col = pchannel_color(B, 20, 2); p = shf(col)
    with np.errstate(invalid="ignore"):
        bo = (col > 2) & (p < 3); so = (col < 2) & (p > 1)
        return exp_net(D, B, bo, col < 2, so, col > 2, P, c, "mt5_15906_PChannel_System", "H4", warm=25)


def X14344(D, c):   # Exp_PA_Oscillator（H8）
    B = bars_tf(D, "H8"); P = pts(D, B, "H8"); col = pa_oscillator(B); p = shf(col)
    with np.errstate(invalid="ignore"):
        bo = (col == 0) & (p > 0); so = (col == 2) & (p < 2)
    return exp_net(D, B, bo, col == 2, so, col == 0, P, c, "mt5_14344_PA_Oscillator", "H8", warm=30)


def X15227(D, c):   # Exp_Sidus（H1）
    B = bars_tf(D, "H1"); P = pts(D, B, "H1"); up, dn = sidus(B); bc, sc = arrow_close(up, dn)
    return exp_net(D, B, up, bc, dn, sc, P, c, "mt5_15227_Sidus", "H1", warm=35)


FUNCS = [X19502, X15189, X22392, X15215, X18817, X15228, X16681, X17455, X15950, X17666,
         X13823, X18134, X13194, X13715, X21654, X21092, X15906, X14344, X15227]
