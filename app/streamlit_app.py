import html
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data_preprocessing import get_h2h_records
from src.predict import load_artifact, predict_match
from src.train_model import fingerprint

st.set_page_config(
    page_title="Matchday | International football forecasts",
    page_icon="⚽",
    layout="wide",
)
st.markdown(
    f"<style>{(ROOT / 'app/styles.css').read_text()}</style>", unsafe_allow_html=True
)


@st.cache_resource(
    show_spinner="Preparing the forecast model and validating historical results…"
)
def get_model(version):
    return load_artifact()


artifact = get_model(fingerprint())
teams = artifact["teams"]
report = artifact["evaluation"]
score = artifact["metrics"]
st.markdown(
    '<div class="masthead"><div class="wordmark">MATCHDAY<span> /</span></div><div class="edition">International football<br>Forecasts & match intelligence</div></div>',
    unsafe_allow_html=True,
)
st.title("A closer look at the match.")
st.caption(
    f"Model data through {artifact['last_result']} · FIFA rankings through {artifact['ranking_date']} · Hypothetical fixtures use the latest available team history."
)


def render_prediction(home, away, neutral, tournament, knockout):
    result = predict_match(home, away, neutral, tournament, knockout, artifact)
    safe_home, safe_away = html.escape(home), html.escape(away)
    probabilities = result["probabilities"]
    favored = {"Home win": home, "Draw": "Draw", "Away win": away}[result["winner"]]
    venue = "Neutral venue" if neutral else f"{home} at home"
    st.markdown(
        f"""<section class="forecast" aria-label="Match forecast"><div class="eyebrow">Hypothetical fixture · {html.escape(tournament)}</div>
<h2 class="fixture-title">{safe_home} <span class="versus">vs</span> {safe_away}</h2>
<p>{html.escape(favored)} leads the forecast at {max(probabilities.values()):.1%}.</p>
<p class="forecast-note">{html.escape(venue)} · Recorded-score outcome</p></section>""",
        unsafe_allow_html=True,
    )
    cards = []
    for label, probability, color in zip(
        [f"{home} win", "Draw", f"{away} win"],
        probabilities.values(),
        ["#203f70", "#596579", "#006958"],
    ):
        cards.append(f"""<div class="probability" style="--color:{color}">
<div class="team-label">{html.escape(label)}</div>
<strong>{probability:.1%}</strong>
</div>""")
    st.markdown(
        '<div class="probabilities">' + "".join(cards) + "</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Historical scores may include extra time. These probabilities describe the recorded score before any shootout."
    )
    if knockout:
        advancement = result["knockout_advance"]
        st.markdown("#### Estimated advancement")
        st.write(
            f"**{home} {advancement[home]:.1%}** · **{away} {advancement[away]:.1%}**"
        )
        st.caption(
            "Illustrative tiebreak estimate using Elo and smoothed shootout history. Advancement has not been independently validated."
        )
    with st.expander("Goal estimates & likely scorelines"):
        goals = result["expected_goals"]
        st.markdown(
            f"""<div class="goal-row"><div><small>{safe_home} estimated goals</small><strong>{goals[home]:.2f}</strong></div><div><small>{safe_away} estimated goals</small><strong>{goals[away]:.2f}</strong></div></div>""",
            unsafe_allow_html=True,
        )
        for scoreline, probability in result["top_scorelines"]:
            st.markdown(
                f"""<div class="score-row"><span class="score-label">{scoreline}</span><div class="score-track" aria-hidden="true"><div class="score-fill" style="width:{probability * 100:.2f}%"></div></div><span class="score-percent">{probability:.1%}</span></div>""",
                unsafe_allow_html=True,
            )
        st.write(
            f"Over 2.5 goals **{result['over_2_5_prob']:.1%}** · Both teams score **{result['btts_prob']:.1%}**"
        )
        st.caption(
            "Independent Poisson illustration using heuristic goal rates. Goal estimates have separate assumptions from the match classifier."
        )


simulator, history, intelligence, arena = st.tabs(
    ["Match forecast", "Head to head", "Team comparison", "World Cup fixtures"]
)
with simulator:
    controls, forecast = st.columns([1, 1.65], gap="large")
    with controls:
        with st.form("match_form"):
            st.subheader("Choose the fixture")
            home = st.selectbox("Home / Team 1", teams, index=teams.index("Brazil"))
            away = st.selectbox("Away / Team 2", teams, index=teams.index("France"))
            tournament = st.selectbox(
                "Competition",
                [
                    "FIFA World Cup",
                    "UEFA Euro",
                    "Copa América",
                    "FIFA World Cup qualification",
                    "UEFA Nations League",
                    "Friendly",
                ],
            )
            neutral = st.checkbox("Neutral venue", value=True)
            knockout = st.checkbox("Include advancement estimate", value=True)
            submitted = st.form_submit_button(
                "Forecast match", type="primary", width="stretch"
            )
        st.caption(
            "Choose distinct teams. Team histories include former national sides."
        )
    if submitted and home == away:
        st.error("Choose two different teams to forecast a match.")
    elif submitted or "fixture" not in st.session_state:
        st.session_state.fixture = (home, away, neutral, tournament, knockout)
    with forecast:
        render_prediction(*st.session_state.fixture)

with history:
    st.subheader("The history between two teams")
    left, right = st.columns(2)
    first = left.selectbox(
        "First team", teams, index=teams.index("Brazil"), key="h2h_first"
    )
    second = right.selectbox(
        "Second team", teams, index=teams.index("Argentina"), key="h2h_second"
    )
    if first == second:
        st.info("Choose two different teams to see their history.")
    else:
        records = get_h2h_records(first, second)
        if not records["total"]:
            st.info("No scored fixtures are available for this pairing.")
        else:
            columns = st.columns(4)
            for column, label, value in zip(
                columns,
                ["Meetings", f"{first} wins", "Draws", f"{second} wins"],
                [
                    records["total"],
                    records["a_wins"],
                    records["draws"],
                    records["b_wins"],
                ],
            ):
                column.metric(label, value)
            st.caption(
                "Latest 15 scored meetings · Scores can include extra time and exclude shootout goals."
            )
            st.dataframe(
                pd.DataFrame(records["matches"]).rename(
                    columns={
                        "date": "Date",
                        "home": "Home",
                        "away": "Away",
                        "score": "Score",
                        "tournament": "Competition",
                        "neutral": "Neutral",
                    }
                ),
                hide_index=True,
                width="stretch",
            )

with intelligence:
    st.subheader("How the teams compare")
    left, right = st.columns(2)
    first = left.selectbox(
        "First nation", teams, index=teams.index("England"), key="compare_first"
    )
    second = right.selectbox(
        "Second nation", teams, index=teams.index("Germany"), key="compare_second"
    )
    if first == second:
        st.info("Choose two different nations to compare.")
    else:
        labels = {
            "fifa_rank": "FIFA rank",
            "fifa_points": "FIFA points",
            "elo": "Elo rating",
            "form_ppg": "Points per match · last 10",
            "form_gf": "Goals scored · last 10",
            "form_ga": "Goals conceded · last 10",
            "clean_sheet_pct": "Clean sheets % · last 10",
            "shootout_win_rate": "Smoothed shootout win %",
        }
        rows = [
            {
                "Measure": label,
                first: artifact["team_stats"][first][key],
                second: artifact["team_stats"][second][key],
            }
            for key, label in labels.items()
        ]
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption(
            f"Rankings are historical, through {artifact['ranking_date']}. Missing rankings use fallback values of 100 and 1,200 points. Shootout rates use two prior wins and two prior losses."
        )

with arena:
    st.subheader("Explore a World Cup matchup")
    st.caption(
        "Hypothetical pairings using World Cup competition weight and a neutral venue. Pairings are independent of the official draw."
    )
    featured = st.selectbox(
        "Featured fixture",
        [
            "Argentina vs France",
            "Brazil vs England",
            "Spain vs Germany",
            "Portugal vs Netherlands",
            "United States vs Mexico",
            "Japan vs South Korea",
        ],
    )
    if st.button("Simulate fixture", type="primary"):
        first, second = featured.split(" vs ")
        render_prediction(first, second, True, "FIFA World Cup", True)

st.divider()
with st.expander("Model performance & data coverage"):
    st.write(f"**Selected model — {artifact['model_name'].replace('_', ' ')}**")
    st.caption(
        "Selected on weighted log loss across three chronological validation periods from 2016–2021. The 2022–2025 results below are an existing benchmark."
    )
    columns = st.columns(3)
    columns[0].metric("Benchmark accuracy", f"{score['accuracy']:.1%}")
    columns[1].metric("Multiclass log loss", f"{score['log_loss']:.4f}")
    columns[2].metric("Benchmark matches", f"{score['matches']:,}")
    table = [
        {
            "Model": name.replace("_", " "),
            "Accuracy": f"{value['accuracy']:.1%}",
            "Log loss": round(value["log_loss"], 4),
            "Brier score": round(value["brier"], 4),
        }
        for name, value in report["benchmark_2022_2025"].items()
    ]
    st.dataframe(pd.DataFrame(table), hide_index=True, width="stretch")
    st.write(
        "Lower log loss and Brier scores indicate better probability forecasts. Accuracy measures how often the largest probability matches the recorded outcome."
    )
    later = report["later_check_2026"]
    if later:
        st.caption(
            f"Later check · {later['matches']} matches through {later['last_result']} · Accuracy {later['accuracy']:.1%} · Log loss {later['log_loss']:.4f}. This small sample has now been inspected."
        )
    st.caption(
        "Local historical data powers all forecasts. Current squads, injuries and player event data are outside this model’s coverage. Historical data provenance and score definitions are documented in docs/data.md."
    )
