import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_prediction_history_and_world_cup(self):
        app = AppTest.from_file(
            str(Path(__file__).resolve().parents[1] / "app/streamlit_app.py"),
            default_timeout=180,
        ).run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.tabs), 4)
        self.assertTrue(
            any(
                metric.label == "Meetings" and int(metric.value) > 0
                for metric in app.metric
            )
        )
        app.selectbox[0].select("Austria")
        app.selectbox[1].select("Burundi")
        next(
            button for button in app.button if button.label == "Forecast match"
        ).click().run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertTrue(
            any(
                "Austria" in item.value
                and "Burundi" in item.value
                and "fixture-title" in item.value
                for item in app.markdown
            )
        )
        next(
            button for button in app.button if button.label == "Simulate fixture"
        ).click().run()
        self.assertFalse(app.exception)
        self.assertTrue(
            any(
                "Argentina" in item.value
                and "France" in item.value
                and "fixture-title" in item.value
                for item in app.markdown
            )
        )
        app.selectbox[1].select("Austria")
        next(
            button for button in app.button if button.label == "Forecast match"
        ).click().run()
        self.assertEqual(
            app.error[0].value, "Choose two different teams to forecast a match."
        )
