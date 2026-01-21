from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
import numpy as np
import xgboost as xgb
import requests
import unicodedata
from bs4 import BeautifulSoup
from datetime import datetime
from nba_api.stats.endpoints import leaguegamefinder, scoreboardv2, leaguedashplayerstats, leaguedashteamstats
from nba_api.stats.static import teams
from sklearn.calibration import CalibratedClassifierCV
from scipy.special import expit, logit
import warnings

warnings.simplefilter(action='ignore')

app = FastAPI()

# Autoriser ton portfolio à parler à l'API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En prod, mets l'URL de ton vercel
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- TES FONCTIONS ---
# J'ai gardé ta logique, juste nettoyé les prints inutiles pour l'API

MANUAL_ABSENTS = []
TEMPERATURE = 1.30
ALPHA_BASE = 0.35


def normalize_name(name):
    if not isinstance(name, str): return ""
    nfkd_form = unicodedata.normalize('NFKD', name)
    return "".join([c for c in nfkd_form if not unicodedata.combining(c)]).lower().strip()


def get_live_injuries():
    final_list = [normalize_name(x) for x in MANUAL_ABSENTS]
    try:
        url = "https://www.cbssports.com/nba/injuries/"
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers, timeout=10)
        if response.status_code == 200:
            soup = BeautifulSoup(response.content, 'html.parser')
            rows = soup.find_all('tr', class_='TableBase-bodyTr')
            for row in rows:
                cols = row.find_all('td')
                if len(cols) >= 5:
                    player_cell = cols[0].find('span', class_='CellPlayerName--long') or cols[0].find('a')
                    status_text = cols[4].get_text(strip=True).lower()
                    is_out = any(
                        x in status_text for x in ['out', 'expected', 'late', 'feb', 'jan', 'march', 'season', 'weeks'])
                    is_gtd = any(x in status_text for x in ['day-to-day', 'game time', 'questionable', 'probable'])
                    if player_cell and is_out and not is_gtd:
                        final_list.append(normalize_name(player_cell.get_text(strip=True)))
    except:
        pass
    return list(set(final_list))


def get_data_process():
    # Version simplifiée de ta fonction get_data_and_features pour l'API
    # Note: L'entraînement complet prend du temps. 
    # Pour l'API, on fait tout en une fois ici.
    curr_year = datetime.now().year
    years = [f"{y}-{str(y + 1)[-2:]}" for y in
             range(2021, curr_year + 2)]  # Réduit l'historique pour aller plus vite sur le free tier
    all_games = []
    for s in years:
        try:
            gf = leaguegamefinder.LeagueGameFinder(league_id_nullable='00', season_nullable=s)
            g = gf.get_data_frames()[0]
            if not g.empty: all_games.append(g[g.SEASON_ID.str.startswith('2')])
        except:
            pass

    if not all_games: return pd.DataFrame(), [], pd.DataFrame(), ""

    df = pd.concat(all_games).reset_index(drop=True)
    df['GAME_DATE'] = pd.to_datetime(df['GAME_DATE'])
    df = df.sort_values('GAME_DATE').dropna(subset=['WL'])
    df['WL'] = df['WL'].map({'W': 1, 'L': 0})

    # Calculs metrics rapides
    df['POSS'] = df['FGA'] + 0.44 * df['FTA'] - df['OREB'] + df['TOV']
    df['EFG_PCT'] = (df['FGM'] + 0.5 * df['FG3M']) / df['FGA'].replace(0, 1)
    df['IS_HOME'] = df['MATCHUP'].str.contains('vs.').astype(int)

    df_final = pd.merge(df[df['IS_HOME'] == 1], df[df['IS_HOME'] == 0], on='GAME_ID', suffixes=('', '_OPP'))

    # ELO simplifié
    elo_dict = {}
    tracker = []
    for _, row in df_final.iterrows():
        h, a = row['TEAM_ID'], row['TEAM_ID_OPP']
        elo_dict.setdefault(h, 1500);
        elo_dict.setdefault(a, 1500)
        prob = 1 / (1 + 10 ** (-((elo_dict[h] + 100) - elo_dict[a]) / 400))
        tracker.append({'GAME_ID': row['GAME_ID'], 'ELO_PROB_HOME': prob})
        elo_dict[h] += 20 * (row['WL'] - prob)
        elo_dict[a] += 20 * ((1 - row['WL']) - (1 - prob))

    df_final = pd.merge(df_final, pd.DataFrame(tracker), on='GAME_ID')

    # EMA Features simplifiées
    metrics = ['PLUS_MINUS', 'EFG_PCT']
    for m in metrics:
        df_final[f'{m}_EMA'] = df_final.groupby('TEAM_ID')[m].transform(lambda x: x.ewm(span=10).mean().shift(1))
        df_final[f'{m}_EMA_OPP'] = df_final.groupby('TEAM_ID_OPP')[f'{m}_OPP'].transform(
            lambda x: x.ewm(span=10).mean().shift(1))

    df_final['PLUS_MINUS_DIFF'] = df_final['PLUS_MINUS_EMA'] - df_final['PLUS_MINUS_EMA_OPP']
    features = ['ELO_PROB_HOME', 'PLUS_MINUS_DIFF']

    return df_final.dropna(subset=features), features, df_final, elo_dict


@app.get("/predict")
def predict_games():
    # 1. Récupération Data
    df, features, df_hist, elo_dict = get_data_process()
    if df.empty: return {"error": "Pas assez de données"}

    # 2. Entraînement Rapide
    X_train, y_train = df[features], df['WL']
    model = xgb.XGBClassifier(n_estimators=100, max_depth=3, eval_metric='logloss')
    calibrated = CalibratedClassifierCV(model, method='isotonic', cv=3)
    calibrated.fit(X_train, y_train)

    # 3. Récupération matchs du jour
    today = datetime.now().strftime('%Y-%m-%d')
    try:
        scoreboard = scoreboardv2.ScoreboardV2(game_date=today).game_header.get_data_frame()
    except:
        return {"message": "Erreur NBA API"}

    if scoreboard.empty:
        return {"message": "Aucun match ce soir"}

    predictions = []
    team_map = {t['id']: t['abbreviation'] for t in teams.get_teams()}

    for _, game in scoreboard.iterrows():
        h_id, a_id = game['HOME_TEAM_ID'], game['VISITOR_TEAM_ID']

        # Calcul Features Match
        # (On simplifie pour l'exemple API, on utilise les dernières stats connues)
        try:
            h_elo = elo_dict.get(h_id, 1500)
            a_elo = elo_dict.get(a_id, 1500)
            elo_prob = 1 / (1 + 10 ** (-((h_elo + 100) - a_elo) / 400))

            # On cherche les dernières stats dispos dans l'historique
            h_stats = df_hist[df_hist['TEAM_ID'] == h_id].iloc[-1]
            a_stats = df_hist[df_hist['TEAM_ID_OPP'] == a_id].iloc[-1]

            pm_diff = h_stats['PLUS_MINUS_EMA'] - a_stats['PLUS_MINUS_EMA_OPP']

            # Prédiction
            row = pd.DataFrame([{'ELO_PROB_HOME': elo_prob, 'PLUS_MINUS_DIFF': pm_diff}])
            prob = calibrated.predict_proba(row)[0][1]

            predictions.append({
                "home_team": team_map.get(h_id, "Home"),
                "away_team": team_map.get(a_id, "Away"),
                "win_prob_home": float(prob),
                "winner": team_map.get(h_id) if prob > 0.5 else team_map.get(a_id)
            })
        except:
            continue

    return {"date": today, "games": predictions}