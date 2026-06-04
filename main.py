"""Entry point — runs app.py (Binance + locked signals)."""

from app import app, config

if __name__ == "__main__":
    print(f"BTC Pro Terminal: http://127.0.0.1:{config.PORT}")
    app.run(host=config.HOST, port=config.PORT, debug=False)
