#!/usr/bin/env python3
"""Scanner Heikin Ashi : doji puis 2 bougies vertes + MM20 croisant la MM50 à la hausse.

Installation : pip install yfinance pandas
Utilisation  : python scanner_heikin_ashi.py          (cours réels, Yahoo Finance)
               python scanner_heikin_ashi.py --demo   (données FICTIVES, pour essayer)
Résultat     : tableau_de_bord.html (à ouvrir dans un navigateur)
"""
import sys
import html
import datetime as dt
import webbrowser
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------- RÉGLAGES (modifiables) ----------------
SEUIL_DOJI = 0.10        # corps HA <= 10 % de l'amplitude de la bougie
FENETRE_CROISEMENT = 5   # croisement MM20/MM50 datant de 5 séances au plus
HORIZON_TEST = 20        # test historique : performance 20 séances après le signal
HISTORIQUE = "3y"

# Liste de départ (codes Yahoo Finance). Ajoutez ou retirez librement.
ACTIONS = {
    "France": "AC.PA AI.PA AIR.PA CS.PA BNP.PA EN.PA BVI.PA CAP.PA CA.PA ACA.PA BN.PA DSY.PA FGR.PA ENGI.PA EL.PA ERF.PA ENX.PA RMS.PA KER.PA LR.PA OR.PA MC.PA ML.PA ORA.PA RI.PA PUB.PA RNO.PA SAF.PA SGO.PA SAN.PA SU.PA GLE.PA STLAP.PA STMPA.PA HO.PA TTE.PA URW.PA VIE.PA DG.PA MT.AS",
    "Europe": "ADS.DE ALV.DE BAS.DE BAYN.DE BEI.DE BMW.DE CBK.DE DBK.DE DB1.DE DHL.DE DTE.DE EOAN.DE FRE.DE HEI.DE HEN3.DE IFX.DE MBG.DE MRK.DE MTX.DE MUV2.DE RWE.DE SAP.DE SIE.DE ENR.DE SHL.DE VOW3.DE RHM.DE ASML.AS INGA.AS ADYEN.AS PHIA.AS AD.AS PRX.AS WKL.AS HEIA.AS ITX.MC SAN.MC IBE.MC BBVA.MC TEF.MC ENEL.MI ISP.MI RACE.MI UCG.MI ENI.MI ABI.BR NESN.SW NOVN.SW ROG.SW UBSG.SW ZURN.SW ABBN.SW CFR.SW NOVO-B.CO AZN.L SHEL.L HSBA.L ULVR.L BP.L GSK.L RIO.L DGE.L BATS.L REL.L LSEG.L RR.L BA.L",
    "USA": "AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO AMD NFLX JPM V MA UNH LLY XOM COST WMT HD PG KO PEP CRM ORCL ADBE QCOM CAT BA DIS PLTR ABBV ABT ACN AMAT AMGN AMT AXP BAC BKNG BLK BMY BRK-B C CL CMCSA COF COP CSCO CVS CVX DE DHR DUK EMR FDX GD GE GILD GM GS HON IBM INTC INTU ISRG JNJ LIN LMT LOW LRCX MCD MDLZ MDT MET MMM MO MRK MS MU NEE NKE NOW PFE PM PYPL RTX SBUX SCHW SO SPG T TGT TMO TMUS TXN UBER UNP UPS USB VZ WFC",
}
# --------------------------------------------------------


def heikin_ashi(df):
    """Calcule les bougies Heikin Ashi à partir des cours Open/High/Low/Close."""
    close = (df.Open + df.High + df.Low + df.Close) / 4
    ouv = np.empty(len(df))
    ouv[0] = (df.Open.iloc[0] + df.Close.iloc[0]) / 2
    for i in range(1, len(df)):
        ouv[i] = (ouv[i - 1] + close.iloc[i - 1]) / 2
    ha = pd.DataFrame({"o": ouv, "c": close.values}, index=df.index)
    ha["h"] = np.maximum.reduce([df.High.values, ha.o.values, ha.c.values])
    ha["l"] = np.minimum.reduce([df.Low.values, ha.o.values, ha.c.values])
    return ha


def analyser(df):
    """Ajoute à chaque séance les conditions de la stratégie."""
    ha = heikin_ashi(df)
    amplitude = ha.h - ha.l
    doji = (amplitude > 0) & ((ha.c - ha.o).abs() <= SEUIL_DOJI * amplitude)
    verte = (ha.c > ha.o) & ~doji
    # doji, puis 1re verte, puis 2e verte (= séance du signal)
    motif = doji.shift(2, fill_value=False) & verte.shift(1, fill_value=False) & verte

    mm20 = df.Close.rolling(20).mean()
    mm50 = df.Close.rolling(50).mean()
    croise = (mm20 > mm50) & (mm20.shift(1) <= mm50.shift(1))
    recent = croise.astype(int).rolling(FENETRE_CROISEMENT, min_periods=1).max() == 1
    monte = (df.Close > mm20) & (df.Close > df.Close.shift(20))

    ha["mm20"], ha["mm50"] = mm20, mm50
    ha["motif"] = motif
    ha["croisement"] = recent & (mm20 > mm50)
    ha["monte"] = monte
    ha["signal"] = ha.motif & ha.croisement & ha.monte
    return ha


def telecharger(codes):
    try:
        import yfinance as yf
    except ImportError:
        sys.exit("Module manquant : pip install yfinance pandas")
    brut = yf.download(codes, period=HISTORIQUE, interval="1d", group_by="ticker",
                       auto_adjust=True, progress=False)
    donnees = {}
    for code in codes:
        try:
            df = brut[code][["Open", "High", "Low", "Close"]].dropna()
        except KeyError:
            continue
        # on ignore la bougie du jour, possiblement inachevée
        df = df[df.index.date < dt.date.today()]
        if len(df) >= 70:
            donnees[code] = df
    return donnees


def donnees_demo(codes):
    rng = np.random.default_rng(1)
    dates = pd.bdate_range(end=dt.date.today() - dt.timedelta(days=1), periods=750)
    donnees = {}
    for code in codes:
        c = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.018, len(dates))))
        o = np.r_[c[0], c[:-1]] * (1 + rng.normal(0, 0.004, len(dates)))
        h = np.maximum(o, c) * (1 + np.abs(rng.normal(0, 0.007, len(dates))))
        l = np.minimum(o, c) * (1 - np.abs(rng.normal(0, 0.007, len(dates))))
        donnees[code] = pd.DataFrame({"Open": o, "High": h, "Low": l, "Close": c}, index=dates)
    return donnees


def graphique(a, n=60):
    """Graphique SVG : bougies Heikin Ashi, MM20 (orange), MM50 (bleu)."""
    d = a.tail(n)
    bas = np.nanmin([d.l.min(), d.mm50.min()])
    haut = np.nanmax([d.h.max(), d.mm50.max()])
    y = lambda v: 150 - (v - bas) / ((haut - bas) or 1) * 140
    s = ['<svg viewBox="0 0 360 160" width="100%">']
    for i, r in enumerate(d.itertuples()):
        x = i * 6 + 3
        coul = "#1a9e5c" if r.c > r.o else "#d64545"
        s.append(f'<line x1="{x}" x2="{x}" y1="{y(r.h):.1f}" y2="{y(r.l):.1f}" stroke="{coul}"/>')
        s.append(f'<rect x="{x-2}" width="4" y="{y(max(r.o, r.c)):.1f}" '
                 f'height="{max(abs(y(r.o)-y(r.c)), 1):.1f}" fill="{coul}"/>')
    for col, coul in (("mm20", "#e8890c"), ("mm50", "#2f6fdb")):
        pts = " ".join(f"{i*6+3},{y(v):.1f}" for i, v in enumerate(d[col]) if not np.isnan(v))
        s.append(f'<polyline points="{pts}" fill="none" stroke="{coul}" stroke-width="1.5"/>')
    return "".join(s) + "</svg>"


def construire_rapport(donnees, zones, demo):
    signaux, surveiller, passes = [], [], []
    for code, df in donnees.items():
        a = analyser(df)
        dernier = a.iloc[-1]
        perf20 = (df.Close.iloc[-1] / df.Close.iloc[-21] - 1) * 100
        ligne = (code, zones[code], df.Close.iloc[-1], perf20, df.index[-1].date(), a)
        if dernier.signal:
            signaux.append(ligne)
        elif dernier.monte and (dernier.croisement or (dernier.motif and dernier.mm20 > dernier.mm50)):
            manque = "motif Heikin Ashi" if dernier.croisement else "croisement récent"
            surveiller.append(ligne + (manque,))
        # test historique : achat à la clôture du lendemain, revente HORIZON_TEST séances après
        for i in np.flatnonzero(a.signal.values):
            if i + 1 + HORIZON_TEST < len(df):
                passes.append(df.Close.iloc[i + 1 + HORIZON_TEST] / df.Close.iloc[i + 1] - 1)

    signaux.sort(key=lambda x: -x[3])
    surveiller.sort(key=lambda x: -x[3])

    def carte(x):
        code, zone, cours, perf, date, a = x[:6]
        note = f"<br><em>Manque : {x[6]}</em>" if len(x) > 6 else ""
        return (f'<div class="carte"><b>{html.escape(code)}</b> · {zone}<br>'
                f'Clôture {cours:.2f} ({date:%d/%m/%Y}) · 20 séances : {perf:+.1f} %{note}'
                f'{graphique(a)}</div>')

    if passes:
        p = np.array(passes)
        test = (f"{len(p)} signaux passés. Après {HORIZON_TEST} séances : {np.mean(p > 0):.0%} "
                f"en hausse, performance moyenne {p.mean():+.2%}, médiane {np.median(p):+.2%}, "
                f"pire cas {p.min():+.1%} (hors frais).")
    else:
        test = "Aucun signal passé exploitable."

    alerte = '<p class="demo">MODE DÉMO : cours FICTIFS, ne pas utiliser pour investir.</p>' if demo else ""
    vide = "<p>Aucune action aujourd'hui.</p>"
    return f"""<!doctype html><html lang="fr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Scanner Heikin Ashi</title>
<style>body{{font-family:system-ui,sans-serif;margin:16px;background:#f6f7f9;color:#1c2430}}
.g{{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}}
.carte{{background:#fff;border:1px solid #dde1e7;border-radius:8px;padding:12px}}
.demo{{background:#ffe3a3;padding:10px;font-weight:bold}}</style></head><body>
<h1>Scanner Heikin Ashi</h1>{alerte}
<p>{len(donnees)} actions analysées sur {len(zones)} · généré le {dt.datetime.now():%d/%m/%Y %H:%M}<br>
Bougies : Heikin Ashi · <span style="color:#e8890c">MM20</span> · <span style="color:#2f6fdb">MM50</span></p>
<h2>Signaux complets ({len(signaux)})</h2><div class="g">{"".join(map(carte, signaux)) or vide}</div>
<h2>À surveiller ({len(surveiller)})</h2><div class="g">{"".join(map(carte, surveiller)) or vide}</div>
<h2>Test sur le passé</h2><p>{test}</p>
<p><small>Outil d'aide à l'analyse, pas un conseil en investissement. Le passé ne préjuge pas de l'avenir.
L'éligibilité au PEA est à vérifier auprès de votre courtier.</small></p></body></html>"""


def main():
    demo = "--demo" in sys.argv
    zones = {code: zone for zone, liste in ACTIONS.items() for code in liste.split()}
    donnees = (donnees_demo if demo else telecharger)(list(zones))
    if not donnees:
        sys.exit("Aucune donnée reçue : vérifiez la connexion ou mettez yfinance à jour.")
    sortie = Path("tableau_de_bord.html").resolve()
    sortie.write_text(construire_rapport(donnees, zones, demo), encoding="utf-8")
    print(f"Tableau de bord créé : {sortie}")
    if "--sans-ouvrir" not in sys.argv:
        webbrowser.open(sortie.as_uri())


if __name__ == "__main__":
    main()
