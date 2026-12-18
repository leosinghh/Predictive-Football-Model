import unittest
from streamlit.testing.v1 import AppTest

class FrontendTest(unittest.TestCase):
    def test_snapshot_opens(self):
        app=AppTest.from_file("app.py",default_timeout=30).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[0].value,"Premier League")
        self.assertEqual(app.selectbox[1].value,"Chelsea")
        self.assertEqual(app.selectbox[2].value,"Arsenal")
        self.assertEqual(app.metric[0].value,"91,086")
        app.selectbox[0].select("La Liga").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[0].value,"La Liga")
if __name__=="__main__":
    unittest.main()
