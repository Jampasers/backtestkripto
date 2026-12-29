"""Built-in quantitative trading strategies."""

from __future__ import annotations

import math
from typing import Any

import pandas as pd

from backtestkripto.core.enums import PositionSide, SignalDirection, StrategyMode
from backtestkripto.core.events import SignalEvent
from backtestkripto.indicators import (
    atr,
    bollinger_bands,
    ema,
    macd,
    rsi,
    sma,
    vwap,
)
from backtestkripto.strategies.base import Strategy, StrategyContext, StrategyRegistry


def _valid(*values: float) -> bool:
    return all(v is not None and not math.isnan(v) and math.isfinite(v) for v in values)


class _RiskBracketMixin(Strategy):
    """Shared SL/TP/trailing/break-even helper for built-in strategies."""

    def _build_entry_signal(
        self,
        context: StrategyContext,
        symbol: str,
        direction: SignalDirection,
        close_price: float,
        atr_val: float | None,
        tag: str,
    ) -> SignalEvent:
        sl_atr = float(self.parameters.get("stop_loss_atr", 0.0))
        tp_atr = float(self.parameters.get("take_profit_atr", 0.0))
        sl_pct = float(self.parameters.get("stop_loss_pct", 0.0))
        tp_pct = float(self.parameters.get("take_profit_pct", 0.0))
        trailing_pct = self.parameters.get("trailing_stop_pct")
        trailing_atr_mult = self.parameters.get("trailing_stop_atr")
        be_trigger_r = self.parameters.get("break_even_trigger_r")

        stop_loss: float | None = None
        take_profit: float | None = None
        trailing_atr_dist: float | None = None

        is_long = direction == SignalDirection.LONG
        if atr_val is not None and _valid(atr_val) and atr_val > 0:
            if sl_atr > 0:
                stop_loss = close_price - sl_atr * atr_val if is_long else close_price + sl_atr * atr_val
            if tp_atr > 0:
                take_profit = close_price + tp_atr * atr_val if is_long else close_price - tp_atr * atr_val
            if trailing_atr_mult is not None and float(trailing_atr_mult) > 0:
                trailing_atr_dist = float(trailing_atr_mult) * atr_val

        if stop_loss is None and sl_pct > 0:
            stop_loss = close_price * (1.0 - sl_pct) if is_long else close_price * (1.0 + sl_pct)
        if take_profit is None and tp_pct > 0:
            take_profit = close_price * (1.0 + tp_pct) if is_long else close_price * (1.0 - tp_pct)

        return SignalEvent(
            timestamp=context.current_time,
            symbol=symbol,
            direction=direction,
            stop_loss=stop_loss,
            take_profit=take_profit,
            trailing_stop_pct=float(trailing_pct) if trailing_pct is not None else None,
            trailing_stop_atr=trailing_atr_dist,
            break_even_trigger_r=float(be_trigger_r) if be_trigger_r is not None else None,
            tag=tag,
        )

    def _htf_trend_allows(
        self,
        context: StrategyContext,
        symbol: str,
        direction: SignalDirection,
    ) -> bool:
        htf = self.parameters.get("trend_timeframe")
        if not htf:
            return True
        htf_df = context.higher_timeframe(symbol, str(htf))
        htf_period = int(self.parameters.get("trend_ema_period", 50))
        if len(htf_df) < htf_period:
            return True
        trend_ema = float(ema(htf_df["close"], htf_period).iloc[-1])
        last_close = float(htf_df["close"].iloc[-1])
        if not _valid(trend_ema, last_close):
            return True
        if direction == SignalDirection.LONG:
            return last_close >= trend_ema
        return last_close <= trend_ema

    def _emit_directional_signals(
        self,
        context: StrategyContext,
        symbol: str,
        bullish_entry: bool,
        bearish_entry: bool,
        bullish_exit: bool,
        bearish_exit: bool,
        close_price: float,
        atr_val: float | None,
        tag: str,
    ) -> list[SignalEvent]:
        signals: list[SignalEvent] = []
        positions = context.positions_for(symbol)
        has_long = any(p.side == PositionSide.LONG for p in positions)
        has_short = any(p.side == PositionSide.SHORT for p in positions)

        if has_long and bullish_exit:
            signals.append(
                SignalEvent(
                    timestamp=context.current_time,
                    symbol=symbol,
                    direction=SignalDirection.EXIT_LONG,
                    tag=f"{tag}_exit_long",
                )
            )
            has_long = False

        if has_short and bearish_exit:
            signals.append(
                SignalEvent(
                    timestamp=context.current_time,
                    symbol=symbol,
                    direction=SignalDirection.EXIT_SHORT,
                    tag=f"{tag}_exit_short",
                )
            )
            has_short = False

        if (
            bullish_entry
            and not has_long
            and self.mode in (StrategyMode.LONG_ONLY, StrategyMode.LONG_SHORT)
            and self._htf_trend_allows(context, symbol, SignalDirection.LONG)
        ):
            signals.append(
                self._build_entry_signal(
                    context, symbol, SignalDirection.LONG, close_price, atr_val, f"{tag}_long"
                )
            )

        if (
            bearish_entry
            and not has_short
            and self.mode in (StrategyMode.SHORT_ONLY, StrategyMode.LONG_SHORT)
            and self._htf_trend_allows(context, symbol, SignalDirection.SHORT)
        ):
            signals.append(
                self._build_entry_signal(
                    context, symbol, SignalDirection.SHORT, close_price, atr_val, f"{tag}_short"
                )
            )

        return signals


@StrategyRegistry.register
class SMACrossoverStrategy(_RiskBracketMixin):
    name = "sma_crossover"
    version = "1.0.0"
    description = "Simple Moving Average crossover trend strategy with optional ATR brackets."

    def compute_indicators(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        fast = int(self.parameters.get("fast_period", 20))
        slow = int(self.parameters.get("slow_period", 50))
        atr_period = int(self.parameters.get("atr_period", 14))
        return pd.DataFrame(
            {
                "fast_sma": sma(df["close"], fast),
                "slow_sma": sma(df["close"], slow),
                "atr": atr(df["high"], df["low"], df["close"], atr_period),
            },
            index=df.index,
        )

    def on_bar(self, context: StrategyContext) -> list[SignalEvent]:
        signals: list[SignalEvent] = []
        for sym, candle in context.current_candles.items():
            ind = context.indicators(sym)
            if len(ind) < 2:
                continue
            f_prev, f_curr = float(ind["fast_sma"].iloc[-2]), float(ind["fast_sma"].iloc[-1])
            s_prev, s_curr = float(ind["slow_sma"].iloc[-2]), float(ind["slow_sma"].iloc[-1])
            atr_val = float(ind["atr"].iloc[-1])
            if not _valid(f_prev, f_curr, s_prev, s_curr):
                continue
            cross_up = f_prev <= s_prev and f_curr > s_curr
            cross_down = f_prev >= s_prev and f_curr < s_curr
            signals.extend(
                self._emit_directional_signals(
                    context, sym, cross_up, cross_down, cross_down, cross_up, candle.close, atr_val, self.name
                )
            )
        return signals


@StrategyRegistry.register
class EMACrossoverStrategy(_RiskBracketMixin):
    name = "ema_crossover"
    version = "1.0.0"
    description = "Exponential Moving Average crossover strategy with ATR stop-loss and take-profit."

    def compute_indicators(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        fast = int(self.parameters.get("fast_period", 20))
        slow = int(self.parameters.get("slow_period", 50))
        atr_period = int(self.parameters.get("atr_period", 14))
        return pd.DataFrame(
            {
                "fast_ema": ema(df["close"], fast),
                "slow_ema": ema(df["close"], slow),
                "atr": atr(df["high"], df["low"], df["close"], atr_period),
            },
            index=df.index,
        )

    def on_bar(self, context: StrategyContext) -> list[SignalEvent]:
        signals: list[SignalEvent] = []
        for sym, candle in context.current_candles.items():
            ind = context.indicators(sym)
            if len(ind) < 2:
                continue
            f_prev, f_curr = float(ind["fast_ema"].iloc[-2]), float(ind["fast_ema"].iloc[-1])
            s_prev, s_curr = float(ind["slow_ema"].iloc[-2]), float(ind["slow_ema"].iloc[-1])
            atr_val = float(ind["atr"].iloc[-1])
            if not _valid(f_prev, f_curr, s_prev, s_curr):
                continue
            cross_up = f_prev <= s_prev and f_curr > s_curr
            cross_down = f_prev >= s_prev and f_curr < s_curr
            signals.extend(
                self._emit_directional_signals(
                    context, sym, cross_up, cross_down, cross_down, cross_up, candle.close, atr_val, self.name
                )
            )
        return signals


@StrategyRegistry.register
class RSIMeanReversionStrategy(_RiskBracketMixin):
    name = "rsi_mean_reversion"
    version = "1.0.0"
    description = "RSI oversold/overbought mean-reversion strategy."

    def compute_indicators(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        period = int(self.parameters.get("rsi_period", 14))
        atr_period = int(self.parameters.get("atr_period", 14))
        return pd.DataFrame(
            {
                "rsi": rsi(df["close"], period),
                "atr": atr(df["high"], df["low"], df["close"], atr_period),
            },
            index=df.index,
        )

    def on_bar(self, context: StrategyContext) -> list[SignalEvent]:
        oversold = float(self.parameters.get("oversold", 30.0))
        overbought = float(self.parameters.get("overbought", 70.0))
        exit_mid = float(self.parameters.get("exit_level", 50.0))
        signals: list[SignalEvent] = []
        for sym, candle in context.current_candles.items():
            ind = context.indicators(sym)
            if len(ind) < 2:
                continue
            r_prev, r_curr = float(ind["rsi"].iloc[-2]), float(ind["rsi"].iloc[-1])
            atr_val = float(ind["atr"].iloc[-1])
            if not _valid(r_prev, r_curr):
                continue
            long_entry = r_prev >= oversold and r_curr < oversold
            short_entry = r_prev <= overbought and r_curr > overbought
            long_exit = r_curr >= exit_mid
            short_exit = r_curr <= exit_mid
            signals.extend(
                self._emit_directional_signals(
                    context, sym, long_entry, short_entry, long_exit, short_exit, candle.close, atr_val, self.name
                )
            )
        return signals


@StrategyRegistry.register
class MACDStrategy(_RiskBracketMixin):
    name = "macd_strategy"
    version = "1.0.0"
    description = "MACD signal-line crossover momentum strategy."

    def compute_indicators(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        fast = int(self.parameters.get("fast_period", 12))
        slow = int(self.parameters.get("slow_period", 26))
        sig = int(self.parameters.get("signal_period", 9))
        atr_period = int(self.parameters.get("atr_period", 14))
        m = macd(df["close"], fast, slow, sig)
        m["atr"] = atr(df["high"], df["low"], df["close"], atr_period)
        return m

    def on_bar(self, context: StrategyContext) -> list[SignalEvent]:
        signals: list[SignalEvent] = []
        for sym, candle in context.current_candles.items():
            ind = context.indicators(sym)
            if len(ind) < 2:
                continue
            m_prev, m_curr = float(ind["macd"].iloc[-2]), float(ind["macd"].iloc[-1])
            s_prev, s_curr = float(ind["signal"].iloc[-2]), float(ind["signal"].iloc[-1])
            atr_val = float(ind["atr"].iloc[-1])
            if not _valid(m_prev, m_curr, s_prev, s_curr):
                continue
            cross_up = m_prev <= s_prev and m_curr > s_curr
            cross_down = m_prev >= s_prev and m_curr < s_curr
            signals.extend(
                self._emit_directional_signals(
                    context, sym, cross_up, cross_down, cross_down, cross_up, candle.close, atr_val, self.name
                )
            )
        return signals


@StrategyRegistry.register
class BollingerBandsStrategy(_RiskBracketMixin):
    name = "bollinger_bands"
    version = "1.0.0"
    description = "Bollinger Bands mean-reversion (or breakout) strategy."

    def compute_indicators(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        period = int(self.parameters.get("period", 20))
        std_dev = float(self.parameters.get("std_dev", 2.0))
        atr_period = int(self.parameters.get("atr_period", 14))
        bb = bollinger_bands(df["close"], period, std_dev)
        bb["atr"] = atr(df["high"], df["low"], df["close"], atr_period)
        return bb

    def on_bar(self, context: StrategyContext) -> list[SignalEvent]:
        breakout = bool(self.parameters.get("breakout_mode", False))
        signals: list[SignalEvent] = []
        for sym, candle in context.current_candles.items():
            ind = context.indicators(sym)
            if len(ind) < 2:
                continue
            upper = float(ind["upper"].iloc[-1])
            lower = float(ind["lower"].iloc[-1])
            mid = float(ind["middle"].iloc[-1])
            atr_val = float(ind["atr"].iloc[-1])
            if not _valid(upper, lower, mid):
                continue
            if breakout:
                long_entry = candle.close > upper
                short_entry = candle.close < lower
                long_exit = candle.close < mid
                short_exit = candle.close > mid
            else:
                long_entry = candle.close < lower
                short_entry = candle.close > upper
                long_exit = candle.close >= mid
                short_exit = candle.close <= mid
            signals.extend(
                self._emit_directional_signals(
                    context, sym, long_entry, short_entry, long_exit, short_exit, candle.close, atr_val, self.name
                )
            )
        return signals


@StrategyRegistry.register
class DonchianBreakoutStrategy(_RiskBracketMixin):
    name = "donchian_breakout"
    version = "1.0.0"
    description = "Donchian Channel Turtle-style breakout strategy."

    def compute_indicators(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        entry_period = int(self.parameters.get("entry_period", 20))
        exit_period = int(self.parameters.get("exit_period", 10))
        atr_period = int(self.parameters.get("atr_period", 14))
        # Shift by 1 so the channel reflects prior N completed bars (zero look-ahead)
        upper_entry = df["high"].rolling(entry_period, min_periods=entry_period).max().shift(1)
        lower_entry = df["low"].rolling(entry_period, min_periods=entry_period).min().shift(1)
        upper_exit = df["high"].rolling(exit_period, min_periods=exit_period).max().shift(1)
        lower_exit = df["low"].rolling(exit_period, min_periods=exit_period).min().shift(1)
        return pd.DataFrame(
            {
                "upper_entry": upper_entry,
                "lower_entry": lower_entry,
                "upper_exit": upper_exit,
                "lower_exit": lower_exit,
                "atr": atr(df["high"], df["low"], df["close"], atr_period),
            },
            index=df.index,
        )

    def on_bar(self, context: StrategyContext) -> list[SignalEvent]:
        signals: list[SignalEvent] = []
        for sym, candle in context.current_candles.items():
            ind = context.indicators(sym)
            if ind.empty:
                continue
            ue = float(ind["upper_entry"].iloc[-1])
            le = float(ind["lower_entry"].iloc[-1])
            ux = float(ind["upper_exit"].iloc[-1])
            lx = float(ind["lower_exit"].iloc[-1])
            atr_val = float(ind["atr"].iloc[-1])
            if not _valid(ue, le, ux, lx):
                continue
            long_entry = candle.close > ue
            short_entry = candle.close < le
            long_exit = candle.close < lx
            short_exit = candle.close > ux
            signals.extend(
                self._emit_directional_signals(
                    context, sym, long_entry, short_entry, long_exit, short_exit, candle.close, atr_val, self.name
                )
            )
        return signals


@StrategyRegistry.register
class ATRTrendFollowingStrategy(_RiskBracketMixin):
    name = "atr_trend_following"
    version = "1.0.0"
    description = "ATR volatility-band trend-following strategy (SuperTrend-style envelope)."

    def compute_indicators(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        ema_period = int(self.parameters.get("ema_period", 20))
        atr_period = int(self.parameters.get("atr_period", 14))
        multiplier = float(self.parameters.get("atr_multiplier", 2.0))
        basis = ema(df["close"], ema_period)
        atr_val = atr(df["high"], df["low"], df["close"], atr_period)
        return pd.DataFrame(
            {
                "basis": basis,
                "upper_band": basis + multiplier * atr_val,
                "lower_band": basis - multiplier * atr_val,
                "atr": atr_val,
            },
            index=df.index,
        )

    def on_bar(self, context: StrategyContext) -> list[SignalEvent]:
        signals: list[SignalEvent] = []
        for sym, candle in context.current_candles.items():
            ind = context.indicators(sym)
            if ind.empty:
                continue
            ub = float(ind["upper_band"].iloc[-1])
            lb = float(ind["lower_band"].iloc[-1])
            basis = float(ind["basis"].iloc[-1])
            atr_val = float(ind["atr"].iloc[-1])
            if not _valid(ub, lb, basis):
                continue
            long_entry = candle.close > ub
            short_entry = candle.close < lb
            long_exit = candle.close < basis
            short_exit = candle.close > basis
            signals.extend(
                self._emit_directional_signals(
                    context, sym, long_entry, short_entry, long_exit, short_exit, candle.close, atr_val, self.name
                )
            )
        return signals


@StrategyRegistry.register
class VWAPStrategy(_RiskBracketMixin):
    name = "vwap_strategy"
    version = "1.0.0"
    description = "Rolling VWAP crossover strategy using volume-weighted fair value."

    def compute_indicators(self, symbol: str, df: pd.DataFrame) -> pd.DataFrame:
        window = int(self.parameters.get("vwap_window", 24))
        atr_period = int(self.parameters.get("atr_period", 14))
        return pd.DataFrame(
            {
                "vwap": vwap(df["high"], df["low"], df["close"], df["volume"], window=window),
                "atr": atr(df["high"], df["low"], df["close"], atr_period),
            },
            index=df.index,
        )

    def on_bar(self, context: StrategyContext) -> list[SignalEvent]:
        signals: list[SignalEvent] = []
        for sym, candle in context.current_candles.items():
            ind = context.indicators(sym)
            hist = context.history(sym)
            if len(ind) < 2 or len(hist) < 2:
                continue
            v_prev, v_curr = float(ind["vwap"].iloc[-2]), float(ind["vwap"].iloc[-1])
            c_prev = float(hist["close"].iloc[-2])
            atr_val = float(ind["atr"].iloc[-1])
            if not _valid(v_prev, v_curr, c_prev):
                continue
            cross_up = c_prev <= v_prev and candle.close > v_curr
            cross_down = c_prev >= v_prev and candle.close < v_curr
            signals.extend(
                self._emit_directional_signals(
                    context, sym, cross_up, cross_down, cross_down, cross_up, candle.close, atr_val, self.name
                )
            )
        return signals


BUILTIN_STRATEGY_NAMES: tuple[str, ...] = (
    "sma_crossover",
    "ema_crossover",
    "rsi_mean_reversion",
    "macd_strategy",
    "bollinger_bands",
    "donchian_breakout",
    "atr_trend_following",
    "vwap_strategy",
)

__all__: list[Any] = [
    "ATRTrendFollowingStrategy",
    "BUILTIN_STRATEGY_NAMES",
    "BollingerBandsStrategy",
    "DonchianBreakoutStrategy",
    "EMACrossoverStrategy",
    "MACDStrategy",
    "RSIMeanReversionStrategy",
    "SMACrossoverStrategy",
    "VWAPStrategy",
]
