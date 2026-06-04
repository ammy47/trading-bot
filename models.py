"""Professional trading signal model."""

from dataclasses import dataclass, field, asdict
from typing import Optional


@dataclass
class TradingSignal:
    action: str
    confidence_pct: float
    reason: str
    reasons: list[str] = field(default_factory=list)

    entry: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    take_profit_2: Optional[float] = None
    risk_reward: Optional[float] = None

    live_price: float = 0.0
    candle_close_price: float = 0.0
    price: float = 0.0

    ema_fast: float = 0.0
    ema_slow: float = 0.0
    ema_200: float = 0.0
    structure_bias: str = "neutral"
    technical_bull_score: float = 0.0
    technical_bear_score: float = 0.0
    strong_technical_bull: bool = False
    strong_technical_bear: bool = False
    rsi: float = 0.0
    atr: float = 0.0
    atr_pct: float = 0.0
    volume_ratio: float = 0.0
    trend_strength: float = 0.0
    trend: str = ""

    support: float = 0.0
    resistance: float = 0.0
    swing_high: float = 0.0
    swing_low: float = 0.0

    market_state: str = "unclear"
    signal_locked: bool = False
    signal_status: str = "WAIT ⚪"
    signal_health: str = "neutral"
    live_confidence: float = 0.0
    entry_confidence: float = 0.0
    lifecycle: dict = field(default_factory=dict)
    weakening_reasons: list[str] = field(default_factory=list)
    is_active_signal: bool = False
    closed_candle_time: str = ""
    late_entry_risk: bool = False
    late_entry_warning: str = ""
    wait_explanation: str = ""

    fake_breakout: bool = False
    fake_trap_type: str = ""
    fake_breakout_details: str = ""

    candle_patterns: list[str] = field(default_factory=list)
    candle_reason: str = ""
    candle_strength: float = 0.0
    candle_confirms_buy: bool = False
    candle_confirms_sell: bool = False

    news_sentiment: str = "neutral"
    news_score: float = 0.0
    news_headlines: list[str] = field(default_factory=list)
    news_conflict: bool = False

    data_provider: str = ""

    block_buy_reversal: bool = False
    block_sell_reversal: bool = False

    research: dict = field(default_factory=dict)
    smart_money: dict = field(default_factory=dict)
    trade_management: dict = field(default_factory=dict)
    market_memory: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)
