# 第 38 批规则（list_38.json，25 个：19 个测 / 6 个不测）

全部是 Nikolay Kositsin 的 MQL5 Exp_ 系列（TradeAlgorithms.mqh），统一做法照 GUIDE.md 和 TRADEALGO.md：
- 指标周期用 EA 默认输入（InpInd_Timeframe / TimeFrame）。M30、H1、H4 按 eng 的 bars 切；H6、H8 按服务器零点对齐（bars(D, k·H, SRV)），1 点 = 最近已收盘 H4（服务器零点对齐）ATR14 ÷ 25。其余周期 1 点 = 该周期 ATR14 ÷ PTS（M30 6、H1 12、H4 25），ATR 取信号那根。
- SignalBar=1：在指标周期新 K 线的第一个 tick 用刚收盘那根（我们的第 j 根）和之前的值判断，第 j+1 根开盘先平后开。
- StopLoss_/TakeProfit_ 1000/2000 points 是 5 位报价，÷10 = 100/200 点。换成 ATR 倍数：M30 16.7/33.3 倍 M30 ATR；H1 8.3/16.7 倍 H1 ATR；H4、H6、H8 都是 4/8 倍 H4 ATR。无移动止损。
- 仓位：点数版 Buy/SellPositionOpen 是净额账户、每品种一个仓位（有任何仓就不开；先平后开，所以「平反向 + 开新向」同一根开盘反手）；带 _M/_M1 后缀的（Duplex、MMRec 版本）多单和空单各用自己的 magic，按对冲账户两个独立的单仓簿（多空可以同时持有）。
- 平仓标志通常比开仓宽：开仓要「转折/穿越」那一根，平仓只要「当前状态是反向」。
- 箭头型 EA（15215、15228、15950、15227）：本根有上箭头 → 开多 + 平空；下箭头 → 开空 + 平多；本根没有箭头时往前找最近一个箭头，按它的方向置平仓标志（上箭头 → 平空，下箭头 → 平多）。
- 忽略：MM / MMRec 亏损后减手数、TradeTimeLevel（同方向一根 K 线内只开一次）、标志在整根 K 线内保留导致的「止损后同一根内补开」、ReOpen 的同向加仓。最长持有 30 天。
- 和源码的共同差异：没有点差（BrainTrend2 的 Spread 按 0）；所有指标一次性全量计算，收盘 K 线值和 MT5 一致（个别指标开头几十根预热的瞬态不同，见各条）。

## 各 EA

- **X19502 Exp_CMO_Duplex（mt5 19502，H4，多空两个 magic）**：指标 CMO(14, SMA, 收盘)：MA = SMA14(收盘)，dP = MA − 上一根 MA，最近 14 个 dP 的上涨和 Su、下跌和 Sd，CMO = (Su−Sd)/(Su+Sd)×100（第二条线恒为 0）。多单簿：CMO(j) > 0 且 CMO(j−1) ≤ 0 开多；CMO(j) < 0 平多。空单簿：CMO(j) < 0 且 CMO(j−1) ≥ 0 开空；CMO(j) > 0 平空。止损 100 点、止盈 200 点（4/8 倍 H4 ATR）。和已测 1141（exp_cmo）不是同一份：本 EA 多空分 magic 独立管理。
- **X15189 Exp_FiboCandles（mt5 15189，H1）**：指标 FiboCandles(period 10, 0.236)：近 10 根（含本根）最高 mh、最低 ml、range；阴线（O>C）：除非（trend<0 且 range×0.236 < C−ml）否则 trend=+1，否则 −1；其它 K 线：除非（trend>0 且 range×0.236 < mh−C）否则 trend=−1，否则 +1（照源码，阴线反而倾向 +1）。颜色缓冲 = 1 当 trend=+1 且 O≠C，否则 0。开多：颜色 j−1 = 1 且 j = 0；开空：0 → 1。平空：颜色(j)=0；平多：颜色(j)=1。止损 100、止盈 200 点（8.3/16.7 倍 H1 ATR）。
- **X22392 Exp_BrainTrend2_AbsolutelyNoLagLwma_X2MACandle_MMRec（mt5 22392，H6，三套独立系统，每套多空各一个 magic，共 6 个单仓簿，交易合在一个列表里）**：
  - A BrainTrend2_V2(ATR 7)：TR（点差 0）的 7..1 加权均值 ÷28 × 0.7 = widcha；river 为真时 L < Emaxtra−widcha 翻成假（Emaxtra=H），为假时 H > Emaxtra+widcha 翻成真（Emaxtra=L），再按 L/H 推 Emaxtra。颜色：river 真 0/1，假 4/3。颜色(j) < 2：平空，且颜色(j−1) > 1 开多；颜色(j) > 2：平多，且颜色(j−1) < 3 开空。止损 2000/止盈 5000 points → 200/500 点（8/20 倍 H4 ATR）。初始状态按源码实际效果（river=false、Emaxtra=0）。
  - B AbsolutelyNoLagLwma(7, 收盘)：LWMA7 的 LWMA7；颜色 2 升 / 0 降。颜色(j)=2：平空，且颜色(j−1)≠2 开多；颜色(j)=0：平多，且(j−1)≠0 开空。止损 200、止盈 500 点（8/20 倍 H4 ATR）。
  - C X2MACandle(SMA12 → JJMA5 phase 15)：开高低收各自双重平滑；Gap=10 源码直接和价格差比较（没乘 _Point），外汇上恒成立，所以烛体开盘 = 上一根平滑收盘，颜色 = 平滑收盘相对上一根 2 升 / 0 降 / 1 平（加密货币价格上照字面会变，这里按外汇上的实际效果）。信号同 B。止损 100、止盈 200 点（4/8 倍 H4 ATR）。
  - 和已测 21363（Exp_BrainTrend2_AbsolutelyNoLagLwma_MMRec）的区别：本 EA 多了 X2MACandle 系统，且每套系统的多空分别用两个 magic（可同时持有多空）。MMRec 减手数忽略。
- **X15215 Exp_Karacatica（mt5 15215，H1）**：指标 Karacatica(70)：买箭头 = C(j) > C(j−70) 且 +DI(70) > −DI(70) 且最近一个箭头不是买（ltr≠1）；卖箭头对称（ltr≠2）。+DI/−DI 按 MT5 ADX.mq5：每根 100×DM/TR 再 EMA(2/71)。交易按「箭头型」规则（见开头）。止损 100、止盈 200 点（8.3/16.7 倍 H1 ATR）。
- **X18817 Exp_ForceTrend（mt5 18817，H4）**：指标 ForceTrend(13)：近 13 根最高 hh、最低 ll，Force = 0.66×((中价−ll)/(hh−ll) − 0.5) + 0.67×上一根 Force，夹到 ±0.999；Ind = ½ln((1+F)/(1−F)) + ½上一根 Ind；Ind>0 颜色 0，<0 颜色 1，=0 沿用。颜色(j)=0：平空，且(j−1)≠0 开多；颜色(j)=1：平多，且(j−1)≠1 开空。止损 100、止盈 200 点（4/8 倍 H4 ATR）。
- **X15228 Exp_SilverTrend（mt5 15228，H1）**：指标 SilverTrend_Signal(SSP 9, RISK 3)：近 9 根最高 SsMax（初值 L(j)）、最低 SsMin（初值 C(j)），K = 30：C < SsMin + 30%×(SsMax−SsMin) → 下行，C > SsMax − 30%×区间 → 上行；状态翻转那根出箭头。交易按「箭头型」规则。止损 100、止盈 200 点（8.3/16.7 倍 H1 ATR）。和已测 20943（SilverTrend_Duplex，另一个 SilverTrend 颜色指标、H4、分 magic）、17065（ReOpen 版）不同。
- **X16681 Exp_X2MA_Digit_DM_361（mt5 16681，H4 定趋势 + M30 进场）**：H4 ColorX2MA_Digit：XMA(SMA12) → XMA(JJMA5, phase 15, begin 12)，按 Digit=2 取整（_Point×100 = 10 点，这里 = 10×P(H4)，同一根前后两值用同一个单位取整；源码用固定价格单位，见核对）；取整后上升颜色 0、下降 2、不变沿用；最近已收盘 H4 颜色 0 → 趋势 +1，2 → −1。M30 ColorDM_361：两组 FIR（65 和 61 个系数照抄）之差，颜色 2 升 / 0 降 / 1 平。每根 M30 收盘：趋势 −1 → 平多，且 DM 颜色(j)=0、(j−1)>0 开空；趋势 +1 → 平空，且 DM 颜色(j)=2、(j−1)<2 开多（BuyPosClose_/SellPosClose_ 默认关）。止损 100、止盈 200 点按 M30 换算（16.7/33.3 倍 M30 ATR）。
- **X17455 Exp_TDI-2_ReOpen（mt5 17455，H4）**：指标 TDI-2(SMA, 20)：Mom = C − C(−20)；Direct = 20×SMA20(Mom)；TDI = |Direct| − (40×SMA40(|Mom|) − |Mom|)。Direct > TDI：平空，且上一根 Direct ≤ TDI 开多；Direct < TDI：平多，且上一根 ≥ 开空。止损 100、止盈 200 点（4/8 倍 H4 ATR）。源码在浮盈超过 PriceStep=300 points 时同向加仓（最多 10 次），按 GUIDE 只测信号、单仓。
- **X15950 Exp_AroonOscillatorSignAlert（mt5 15950，H4）**：AroonOscillator(9) = 100×(9 根内最高价位置 − 最低价位置)/9（同值取最新）；上穿 −50（本根 > −50、上一根 ≤ −50）买箭头，下穿 +50 卖箭头。交易按「箭头型」规则。止损 100、止盈 200 点（4/8 倍 H4 ATR）。
- **X17666 Exp_CGOscillator_X2（mt5 17666，H6 定趋势 + M30 进场）**：CGOscillator(10)：CG = −Σ(1+k)·中价(t−k)/Σ中价 + 5.5，信号线 = 上一根 CG。最近已收盘 H6：CG > 信号 → 趋势 +1，< → −1。M30：趋势 −1 → 平多，且 CG 下穿信号线（上一根 ≥、本根 <）开空；趋势 +1 → 平空，且上穿开多。止损 100、止盈 200 点（16.7/33.3 倍 M30 ATR）。
- **X13823 Exp_Instantaneous_TrendFilter（mt5 13823，H4）**：Ehlers 瞬时趋势线（alpha 0.07，收盘，前 4 根 = 价格）：IT = K0·P + K1·P(−1) − K2·P(−2) + K3·IT(−1) − K4·IT(−2)；Trigger = 2·IT − IT(−2)。Trigger > IT：平空，且上一根 Trigger < IT（严格）开多；Trigger < IT：平多，且上一根 > 开空。止损 100、止盈 200 点（4/8 倍 H4 ATR）。
- **X18134 Exp_XFatlXSatlCloud（mt5 18134，H8）**：XFATL = JJMA(3, phase 15)(FATL(收盘))，XSATL = JJMA(5, 15)(SATL(收盘))（FIR 系数用 smooth.py；源码从第 39 根才开始喂 FIR，前 39 根当 0，这里照做）。XFATL > XSATL：平空，且上一根 ≤ 开多；< ：平多，且上一根 ≥ 开空。止损 100、止盈 200 点（4/8 倍 H4 ATR）。
- **X13194 Exp_ColorZeroLAG_MA（mt5 13194，H4）**：EA 参数 SMA12 / JJMA5 phase 15（覆盖指标默认 EMA21）：x1 = SMA12(收盘)，x2 = JJMA5(x1)，ZL = 2·x1 − x2。斜率转折型：ZL(j) > ZL(j−1)：平空，且 ZL(j−1) < ZL(j−2) 开多；ZL(j) < ZL(j−1)：平多，且 ZL(j−1) > ZL(j−2) 开空。止损 100、止盈 200 点（4/8 倍 H4 ATR）。
- **X13715 Exp_ColorHMA（mt5 13715，H8）**：HMA(13) = LWMA3(2·LWMA6 − LWMA13)（Kositsin LWMASeries）。斜率转折型同上。止损 100、止盈 200 点（4/8 倍 H4 ATR）。
- **X21654 Exp_XAng_Zad_C_Tm_MMRec（mt5 21654，H4，多空两个 magic）**：EA 用 iCustom("Ang_Zad_C", ...)，文件里给的是 XAng_Zad_C.mq5，参数完全对得上，按它翻。z：价格 > z 且上涨，或 < z 且下跌时，z += (价格 − z)/4.000001；z2 在价格 > z2 且下跌、或 < z2 且上涨时同样靠近；Up = JJMA7(z)，Dn = JJMA7(z2)（phase 15）。多单簿：Up 上穿 Dn（本根 >、上一根 ≤）开多，Up < Dn 平多；空单簿对称。止损 100、止盈 200 点（4/8 倍 H4 ATR）。时间过滤默认 00:00–23:59（服务器时间）：在 23:59 那一分钟不在交易时段，持仓全部在该分钟开盘平掉（每天一次，UTC 21:59）；开仓不受时间限制。MMRec 减手数忽略。
- **X21092 Exp_WAMI_Cloud_X2（mt5 21092，H6 定趋势 + M30 进场）**：WAMI：diff = C − C(−1)，SMA4 → SMA13 → SMA13 = 主线，信号线 = SMA4(主线)。最近已收盘 H6 主线 > 信号 → 趋势 +1，< → −1。M30 同 17666 的规则（主线上穿/下穿信号线）。止损 100、止盈 200 点（16.7/33.3 倍 M30 ATR）。源码里 MovingAverages.mqh 用在 as-series 缓冲上，按标准库会临时取消 series 标志处理（正常的时间顺序 SMA），见核对。
- **X15906 Exp_PChannel_System（mt5 15906，H4）**：近 20 根（含本根）最高 HH、最低 LL；C(j) > HH(j−2) → 颜色 3/4（突破上轨），C(j) < LL(j−2) → 0/1，否则 2。颜色(j) > 2：平空，且颜色(j−1) < 3 开多；颜色(j) < 2：平多，且(j−1) > 1 开空。止损 100、止盈 200 点（4/8 倍 H4 ATR）。
- **X14344 Exp_PA_Oscillator（mt5 14344，H8）**：macd = EMA12 − EMA26（收盘），Ind = macd − 上一根 macd；Ind > 0 颜色 0，< 0 颜色 2。颜色(j)=0：平空，且(j−1) > 0 开多；颜色(j)=2：平多，且(j−1) < 2 开空。止损 100、止盈 200 点（4/8 倍 H4 ATR）。
- **X15227 Exp_Sidus（mt5 15227，H1）**：买箭头 = LWMA5 上穿 LWMA8（本根 >、上一根 ≤），或 LWMA8(j) > EMA28(j) 且 LWMA8(j−1) ≤ EMA28(j)（源码第二个比较用了本根 EMA，照字面）；卖箭头对称。交易按「箭头型」规则；同一根同时出两种箭头时按买优先（源码在这种情况下会在同一根里开了又平，近似）。止损 100、止盈 200 点（8.3/16.7 倍 H1 ATR）。

## 不测
- 17076 Exp_WeightOscillator：指标含 MFI（tick volume）权重 1。
- 22489 Exp_VortexIndicator_Duplex：和已测 23180（Exp_VortexIndicator_MMRec_Duplex）信号、周期、止损止盈默认全同，只差 MMRec 减手数（我们不管手数）。
- 14346 Exp_i-GAP：信号只来自开盘跳空（上一根收盘与本根开盘差 > 5 points）；加密货币 1 分钟连续成交，开盘价等于上一根收盘价，几乎没有信号。
- 16215 Exp_i-SpectrAnalysis_Chaikin：Chaikin 振荡器要成交量。
- 14813 Exp_BSI：默认按 tick volume 加权。
- 16937 Exp_AdaptiveCGOscillator_X2：指标依赖 CyclePeriod 指标，源码不在文件里。
