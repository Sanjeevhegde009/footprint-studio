"""Stage 5 — execution model: realistic fills + NSE option transaction costs.

We only have traded prices (no bid/ask), so slippage is modelled pessimistically
as half of the intrabar range plus a fixed number of ticks, paid on BOTH sides.
Costs follow the NSE index-option schedule on PREMIUM turnover (STT on the sell
side, exchange txn, SEBI, stamp on buy, GST on brokerage+txn). At the small
premiums of 0-DTE options these charges are a meaningful fraction of P&L, so we
keep them explicit and conservative. Force-flat before 15:25 avoids exercise STT.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CostModel:
    brokerage_per_order: float
    stt_sell_pct: float
    exch_txn_pct: float
    sebi_pct: float
    stamp_buy_pct: float
    gst_pct: float
    slippage_ticks: float
    tick_size: float
    half_spread_frac_of_range: float
    max_fill_frac_of_bar_vol: float

    @classmethod
    def from_settings(cls, costs: dict) -> "CostModel":
        return cls(
            brokerage_per_order=costs["brokerage_per_order"],
            stt_sell_pct=costs["stt_sell_pct"],
            exch_txn_pct=costs["exch_txn_pct"],
            sebi_pct=costs["sebi_pct"],
            stamp_buy_pct=costs["stamp_buy_pct"],
            gst_pct=costs["gst_pct"],
            slippage_ticks=costs["slippage_ticks"],
            tick_size=costs["tick_size"],
            half_spread_frac_of_range=costs["half_spread_frac_of_range"],
            max_fill_frac_of_bar_vol=costs["max_fill_frac_of_bar_vol"],
        )

    # --- slippage --------------------------------------------------------------
    def buy_fill(self, ref_px: float, bar_range: float) -> float:
        """Price a long BUYER pays (worse = higher)."""
        return ref_px + self.half_spread_frac_of_range * bar_range \
            + self.slippage_ticks * self.tick_size

    def sell_fill(self, ref_px: float, bar_range: float) -> float:
        """Price a SELLER receives (worse = lower), floored at one tick."""
        px = ref_px - self.half_spread_frac_of_range * bar_range \
            - self.slippage_ticks * self.tick_size
        return max(self.tick_size, px)

    # --- transaction costs (INR, round trip) ----------------------------------
    def round_trip_cost(self, entry_px: float, exit_px: float, qty: float) -> float:
        buy_turnover = entry_px * qty
        sell_turnover = exit_px * qty
        brokerage = 2.0 * self.brokerage_per_order
        stt = self.stt_sell_pct * sell_turnover
        exch = self.exch_txn_pct * (buy_turnover + sell_turnover)
        sebi = self.sebi_pct * (buy_turnover + sell_turnover)
        stamp = self.stamp_buy_pct * buy_turnover
        gst = self.gst_pct * (brokerage + exch + sebi)
        return brokerage + stt + exch + sebi + stamp + gst
