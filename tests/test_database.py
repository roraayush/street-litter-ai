import tempfile
import unittest
from pathlib import Path

from src.database import (
    delete_session,
    export_sessions_csv,
    fetch_category_counts,
    fetch_sessions,
    initialize_database,
    save_session,
)


class DatabaseTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.database = Path(self.temp.name) / "street_litter.db"
        initialize_database(self.database)

    def tearDown(self):
        self.temp.cleanup()

    def test_insert_retrieve_export_and_delete_session(self):
        session_id = save_session(
            {
                "session_id": "session-test-1",
                "start_time": "2026-01-02T10:00:00+00:00",
                "end_time": "2026-01-02T10:01:30+00:00",
                "duration": 90,
                "total_unique_tracks": 3,
                "average_confidence": 0.75,
            },
            {"Plastic": 2, "Glass": 1},
            12.97,
            77.59,
            self.database,
        )
        self.assertEqual(session_id, "session-test-1")
        sessions = fetch_sessions(database_path=self.database)
        self.assertEqual(len(sessions), 1)
        self.assertEqual(sessions[0]["total_unique_tracks"], 3)
        self.assertEqual(sessions[0]["latitude"], 12.97)
        self.assertEqual(fetch_category_counts(session_id, self.database), {"Glass": 1, "Plastic": 2})
        csv_report = export_sessions_csv(self.database)
        self.assertIn("session-test-1", csv_report)
        self.assertIn("Plastic", csv_report)
        self.assertTrue(delete_session(session_id, self.database))
        self.assertEqual(fetch_sessions(database_path=self.database), [])
        self.assertEqual(fetch_category_counts(session_id, self.database), {})

    def test_coordinates_must_be_complete_and_in_range(self):
        with self.assertRaises(ValueError):
            save_session({}, {}, latitude=12.0, database_path=self.database)
        with self.assertRaises(ValueError):
            save_session({}, {}, latitude=91.0, longitude=181.0, database_path=self.database)


if __name__ == "__main__":
    unittest.main()

