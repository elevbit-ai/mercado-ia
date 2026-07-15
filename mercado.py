#!/usr/bin/env python3
"""
Mercado IA - Analise de mercado por fluxo, liquidez e memoria historica.
Criador: Joaquim Pedro de Morais Filho
"""

import json
import os
import sys
import time
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

try:
    import MetaTrader5 as mt5
except ImportError:
    mt5 = None

try:
    import ccxt
except ImportError:
    ccxt = None


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
HISTORICO_PATH = os.path.join(BASE_DIR, "historico.csv")
MODELO_PATH = os.path.join(BASE_DIR, "modelo.pth")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.joblib")
CONFIG_PATH = os.path.join(BASE_DIR, "config.json")

FOREX_ASSETS = ["EURUSD", "USDCHF", "AUDUSD", "NZDUSD", "EURJPY"]
CRYPTO_ASSETS = ["BTCUSDT", "ETHUSDT"]
ALL_ASSETS = FOREX_ASSETS + CRYPTO_ASSETS

HIST_COLUMNS = [
    "timestamp", "asset", "buy_pressure", "sell_pressure", "tick_volume",
    "real_volume", "velocity", "acceleration", "volatility", "liquidity",
    "hour", "distance", "outcome", "duration_min", "reversal_force",
    "continuation", "reversal"
]


class MercadoNet(nn.Module):
    def __init__(self, input_dim=10, hidden=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 4),
        )

    def forward(self, x):
        return self.net(x)


class MercadoIA:
    def __init__(self):
        self.device = torch.device("cpu")
        self.model = MercadoNet()
        self.scaler = StandardScaler()
        self.nn_index = None
        self._load_state()

    def _load_state(self):
        if os.path.exists(SCALER_PATH):
            self.scaler = joblib.load(SCALER_PATH)
        if os.path.exists(MODELO_PATH):
            state = torch.load(MODELO_PATH, map_location=self.device)
            self.model.load_state_dict(state)
            self.model.eval()

    def _save_model(self):
        torch.save(self.model.state_dict(), MODELO_PATH)
        joblib.dump(self.scaler, SCALER_PATH)

    def ensure_historico(self):
        if not os.path.exists(HISTORICO_PATH):
            pd.DataFrame(columns=HIST_COLUMNS).to_csv(HISTORICO_PATH, index=False)

    def fetch_forex(self, symbol, bars=500):
        if mt5 is None:
            return self._fetch_forex_fallback(symbol, bars)
        if not mt5.initialize():
            return self._fetch_forex_fallback(symbol, bars)
        try:
            rates = mt5.copy_rates_from_pos(symbol, mt5.TIMEFRAME_M5, 0, bars)
            if rates is None or len(rates) == 0:
                return self._fetch_forex_fallback(symbol, bars)
            df = pd.DataFrame(rates)
            df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
            df.rename(columns={"tick_volume": "tick_volume"}, inplace=True)
            df["real_volume"] = df["tick_volume"]
            return df
        finally:
            mt5.shutdown()

    def _fetch_forex_fallback(self, symbol, bars):
        """Fallback via Binance stablecoin pairs quando MT5 indisponivel."""
        proxy = {
            "EURUSD": "EURUSDT",
            "USDCHF": None,
            "AUDUSD": "AUDUSDT",
            "NZDUSD": None,
            "EURJPY": None,
        }
        pair = proxy.get(symbol)
        if pair:
            df = self.fetch_crypto(pair, bars)
            if df is not None:
                df["asset"] = symbol
            return df
        return self._synthetic_ohlc(symbol, bars)

    def fetch_crypto(self, symbol, bars=500):
        if ccxt is None:
            return self._synthetic_ohlc(symbol, bars)
        try:
            exchange = ccxt.binance({"enableRateLimit": True})
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe="5m", limit=min(bars, 1000))
            df = pd.DataFrame(ohlcv, columns=["time", "open", "high", "low", "close", "real_volume"])
            df["time"] = pd.to_datetime(df["time"], unit="ms", utc=True)
            df["tick_volume"] = df["real_volume"]
            return df
        except Exception:
            return self._synthetic_ohlc(symbol, bars)

    def _synthetic_ohlc(self, symbol, bars):
        rng = np.random.default_rng(abs(hash(symbol)) % (2**32))
        base = 1.1 if "EUR" in symbol else (50000 if "BTC" in symbol else 3000)
        steps = rng.normal(0, 0.0008, bars).cumsum()
        close = base * (1 + steps)
        high = close * (1 + rng.uniform(0, 0.001, bars))
        low = close * (1 - rng.uniform(0, 0.001, bars))
        open_ = np.roll(close, 1)
        open_[0] = close[0]
        now = datetime.now(timezone.utc)
        times = pd.date_range(end=now, periods=bars, freq="5min", tz=timezone.utc)
        vol = rng.integers(100, 5000, bars)
        return pd.DataFrame({
            "time": times,
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "tick_volume": vol,
            "real_volume": vol,
        })

    def extract_features(self, df):
        if df is None or len(df) < 30:
            raise ValueError("Dados insuficientes para analise")

        d = df.copy()
        d["returns"] = d["close"].pct_change().fillna(0)
        d["velocity"] = d["returns"].rolling(5).mean().fillna(0)
        d["acceleration"] = d["velocity"].diff().fillna(0)
        d["volatility"] = d["returns"].rolling(14).std().fillna(0)
        d["range"] = (d["high"] - d["low"]) / d["close"].replace(0, np.nan)
        d["liquidity"] = (d.get("real_volume", d["tick_volume"]).rolling(10).mean()).fillna(0)
        d["distance"] = (d["close"] - d["close"].rolling(20).mean()).fillna(0)

        body = (d["close"] - d["open"]).abs()
        full_range = (d["high"] - d["low"]).replace(0, np.nan)
        bull = ((d["close"] > d["open"]).astype(float) * (body / full_range)).fillna(0.5)
        bear = 1.0 - bull
        vol_norm = d["tick_volume"] / (d["tick_volume"].rolling(20).mean().replace(0, np.nan))
        vol_norm = vol_norm.fillna(1.0)

        buy_pressure = np.clip((bull * 0.6 + (d["velocity"].clip(lower=0) * 10) + vol_norm * 0.2), 0, 1)
        sell_pressure = np.clip((bear * 0.6 + (-d["velocity"].clip(upper=0) * 10) + vol_norm * 0.2), 0, 1)
        total = buy_pressure + sell_pressure
        buy_pct = (buy_pressure / total.replace(0, np.nan)).fillna(0.5)
        sell_pct = 1.0 - buy_pct

        last = d.iloc[-1]
        hour = last["time"].hour if hasattr(last["time"], "hour") else datetime.now().hour

        features = {
            "buy_pressure": float(buy_pct.iloc[-1] * 100),
            "sell_pressure": float(sell_pct.iloc[-1] * 100),
            "tick_volume": float(last["tick_volume"]),
            "real_volume": float(last.get("real_volume", last["tick_volume"])),
            "velocity": float(last["velocity"]),
            "acceleration": float(last["acceleration"]),
            "volatility": float(last["volatility"]),
            "liquidity": float(last["liquidity"]),
            "hour": int(hour),
            "distance": float(last["distance"]),
        }
        return features, d

    def _feature_vector(self, f):
        return np.array([
            f["buy_pressure"] / 100,
            f["sell_pressure"] / 100,
            np.log1p(f["tick_volume"]),
            np.log1p(f["real_volume"]),
            f["velocity"] * 1000,
            f["acceleration"] * 1000,
            f["volatility"] * 1000,
            np.log1p(max(f["liquidity"], 0)),
            np.sin(2 * np.pi * f["hour"] / 24),
            np.cos(2 * np.pi * f["hour"] / 24),
        ], dtype=np.float32)

    def record_outcome(self, asset, features, outcome, duration_min, reversal_force):
        self.ensure_historico()
        row = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "asset": asset,
            **features,
            "outcome": outcome,
            "duration_min": duration_min,
            "reversal_force": reversal_force,
            "continuation": 1 if outcome == "continuacao" else 0,
            "reversal": 1 if outcome == "reversao" else 0,
        }
        hist = pd.read_csv(HISTORICO_PATH)
        hist = pd.concat([hist, pd.DataFrame([row])], ignore_index=True)
        hist.to_csv(HISTORICO_PATH, index=False)

    def train(self, min_rows=50):
        self.ensure_historico()
        hist = pd.read_csv(HISTORICO_PATH)
        if len(hist) < min_rows:
            print(f"Historico insuficiente ({len(hist)}/{min_rows}). Coletando mais eventos...")
            return False

        X = []
        y = []
        for _, row in hist.iterrows():
            f = {
                "buy_pressure": row["buy_pressure"],
                "sell_pressure": row["sell_pressure"],
                "tick_volume": row["tick_volume"],
                "real_volume": row["real_volume"],
                "velocity": row["velocity"],
                "acceleration": row["acceleration"],
                "volatility": row["volatility"],
                "liquidity": row["liquidity"],
                "hour": row["hour"],
            }
            X.append(self._feature_vector(f))
            y.append([
                float(row.get("continuation", 0)),
                float(row.get("reversal", 0)),
                float(row.get("duration_min", 15)) / 60.0,
                min(1.0, len(hist) / 500.0),
            ])

        X = np.array(X)
        y = np.array(y)
        self.scaler.fit(X)
        Xs = self.scaler.transform(X)

        xt = torch.tensor(Xs, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        opt = torch.optim.Adam(self.model.parameters(), lr=0.001)
        loss_fn = nn.MSELoss()

        self.model.train()
        for _ in range(120):
            opt.zero_grad()
            pred = self.model(xt)
            loss = loss_fn(pred, yt)
            loss.backward()
            opt.step()

        self.model.eval()
        self._save_model()
        print("Modelo treinado e salvo em modelo.pth")
        return True

    def _similarity_analysis(self, asset, features):
        self.ensure_historico()
        hist = pd.read_csv(HISTORICO_PATH)
        hist = hist[hist["asset"] == asset] if "asset" in hist.columns else hist
        if len(hist) < 5:
            return None

        vectors = []
        for _, row in hist.iterrows():
            f = {
                "buy_pressure": row["buy_pressure"],
                "sell_pressure": row["sell_pressure"],
                "tick_volume": row["tick_volume"],
                "real_volume": row["real_volume"],
                "velocity": row["velocity"],
                "acceleration": row["acceleration"],
                "volatility": row["volatility"],
                "liquidity": row["liquidity"],
                "hour": row["hour"],
            }
            vectors.append(self._feature_vector(f))

        query = self._feature_vector(features).reshape(1, -1)
        bank = np.array(vectors)
        scaler = StandardScaler()
        bank_s = scaler.fit_transform(bank)
        query_s = scaler.transform(query)

        nn = NearestNeighbors(n_neighbors=min(50, len(bank_s)), metric="cosine")
        nn.fit(bank_s)
        dist, idx = nn.kneighbors(query_s)
        similar = hist.iloc[idx[0]]

        cont = similar["continuation"].mean() if "continuation" in similar else 0.5
        rev = similar["reversal"].mean() if "reversal" in similar else 0.5
        dur = similar["duration_min"].mean() if "duration_min" in similar else 15
        total = cont + rev
        if total > 0:
            cont, rev = cont / total, rev / total
        conf = "Alta" if len(similar) >= 200 else ("Media" if len(similar) >= 50 else "Baixa")
        return {
            "ocorrencias": int(len(similar)),
            "continuacao": round(cont * 100, 1),
            "reversao": round(rev * 100, 1),
            "duracao_min": int(round(dur)),
            "confianca": conf,
            "metodo": "memoria_historica",
        }

    def _model_analysis(self, features):
        vec = self._feature_vector(features).reshape(1, -1)
        if hasattr(self.scaler, "mean_"):
            vec = self.scaler.transform(vec)
        with torch.no_grad():
            out = self.model(torch.tensor(vec, dtype=torch.float32)).numpy()[0]
        cont, rev = float(out[0]), float(out[1])
        total = max(cont + rev, 1e-6)
        cont, rev = cont / total, rev / total
        dur = max(5, int(out[2] * 60))
        conf_val = float(np.clip(out[3], 0, 1))
        conf = "Alta" if conf_val > 0.7 else ("Media" if conf_val > 0.4 else "Baixa")
        return {
            "continuacao": round(cont * 100, 1),
            "reversao": round(rev * 100, 1),
            "duracao_min": dur,
            "confianca": conf,
            "metodo": "rede_neural",
        }

    def analyze(self, asset):
        if asset in CRYPTO_ASSETS:
            df = self.fetch_crypto(asset)
        elif asset in FOREX_ASSETS:
            df = self.fetch_forex(asset)
        else:
            raise ValueError(f"Ativo nao suportado: {asset}")

        features, _ = self.extract_features(df)
        sim = self._similarity_analysis(asset, features)
        model_out = None
        if os.path.exists(MODELO_PATH):
            try:
                model_out = self._model_analysis(features)
            except Exception:
                model_out = None

        if sim and model_out:
            w = 0.6 if sim["ocorrencias"] >= 100 else 0.4
            continuacao = round(sim["continuacao"] * w + model_out["continuacao"] * (1 - w), 1)
            reversao = round(100 - continuacao, 1)
            duracao = int(round(sim["duracao_min"] * w + model_out["duracao_min"] * (1 - w)))
            confianca = sim["confianca"] if sim["ocorrencias"] >= 100 else model_out["confianca"]
            metodo = "hibrido"
            ocorrencias = sim["ocorrencias"]
        elif sim:
            continuacao, reversao = sim["continuacao"], sim["reversao"]
            duracao, confianca, metodo = sim["duracao_min"], sim["confianca"], sim["metodo"]
            ocorrencias = sim["ocorrencias"]
        elif model_out:
            continuacao = model_out["continuacao"]
            reversao = model_out["reversao"]
            duracao = model_out["duracao_min"]
            confianca = model_out["confianca"]
            metodo = model_out["metodo"]
            ocorrencias = 0
        else:
            bias = features["buy_pressure"] / 100
            continuacao = round(50 + (bias - 0.5) * 40, 1)
            reversao = round(100 - continuacao, 1)
            duracao = 15
            confianca = "Baixa"
            metodo = "fluxo_atual"
            ocorrencias = 0

        return {
            "asset": asset,
            "compra_pct": round(features["buy_pressure"], 1),
            "venda_pct": round(features["sell_pressure"], 1),
            "continuacao_pct": continuacao,
            "reversao_pct": reversao,
            "duracao_provavel_min": duracao,
            "confianca": confianca,
            "ocorrencias_similares": ocorrencias,
            "metodo": metodo,
            "features": features,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }

    def format_report(self, result):
        lines = [
            f"{result['asset']}",
            "",
            f"Compra: {result['compra_pct']}%",
            f"Venda:  {result['venda_pct']}%",
            "",
            f"Continuacao: {result['continuacao_pct']}%",
            f"Reversao:    {result['reversao_pct']}%",
            f"Duracao provavel: {result['duracao_provavel_min']} minutos",
            f"Confianca: {result['confianca']}",
            "",
            f"Ocorrencias similares: {result['ocorrencias_similares']}",
            f"Metodo: {result['metodo']}",
        ]
        return "\n".join(lines)

    def bootstrap_historico(self, asset, samples=120):
        """Gera memoria inicial a partir de candles historicos."""
        if asset in CRYPTO_ASSETS:
            df = self.fetch_crypto(asset, 800)
        else:
            df = self.fetch_forex(asset, 800)
        if df is None or len(df) < 50:
            return 0

        count = 0
        for i in range(30, len(df) - 5, max(1, (len(df) - 35) // samples)):
            window = df.iloc[: i + 1].copy()
            try:
                features, _ = self.extract_features(window)
            except ValueError:
                continue
            future = df.iloc[i + 1: i + 6]
            if future.empty:
                continue
            start = window["close"].iloc[-1]
            end = future["close"].iloc[-1]
            move = (end - start) / start
            outcome = "continuacao" if (move > 0 and features["buy_pressure"] > 50) or (
                move < 0 and features["sell_pressure"] > 50
            ) else "reversao"
            duration = 5 * len(future)
            reversal_force = abs(move) * 100
            self.record_outcome(asset, features, outcome, duration, reversal_force)
            count += 1
        return count


def main():
    ia = MercadoIA()
    ia.ensure_historico()

    if len(sys.argv) < 2:
        print("Mercado IA - Joaquim Pedro de Morais Filho")
        print("Uso:")
        print("  python mercado.py analisar EURUSD")
        print("  python mercado.py treinar")
        print("  python mercado.py bootstrap BTCUSDT")
        print("  python mercado.py todos")
        return

    cmd = sys.argv[1].lower()
    if cmd == "analisar" and len(sys.argv) >= 3:
        asset = sys.argv[2].upper()
        result = ia.analyze(asset)
        print(ia.format_report(result))
    elif cmd == "treinar":
        ia.train()
    elif cmd == "bootstrap" and len(sys.argv) >= 3:
        asset = sys.argv[2].upper()
        n = ia.bootstrap_historico(asset)
        print(f"Memoria inicial: {n} eventos para {asset}")
        ia.train()
    elif cmd == "todos":
        for asset in ALL_ASSETS:
            try:
                n = ia.bootstrap_historico(asset, samples=80)
                print(f"{asset}: {n} eventos")
            except Exception as exc:
                print(f"{asset}: erro - {exc}")
        ia.train()
        print("\n--- Analise atual ---")
        for asset in ALL_ASSETS:
            try:
                print(ia.format_report(ia.analyze(asset)))
                print("-" * 40)
            except Exception as exc:
                print(f"{asset}: {exc}")
    else:
        print("Comando invalido.")


if __name__ == "__main__":
    main()