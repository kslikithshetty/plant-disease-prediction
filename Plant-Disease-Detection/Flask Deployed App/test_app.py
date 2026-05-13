import io
import os
import unittest
from app import app

class FlaskAppTests(unittest.TestCase):
    def setUp(self):
        app.config['TESTING'] = True
        self.client = app.test_client()

    def test_home_page(self):
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'AgriDetect AI', response.data)

    def test_index_page(self):
        response = self.client.get('/index')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'AI Disease Detection', response.data)

    def test_market_page(self):
        response = self.client.get('/market')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Agricultural Marketplace', response.data)

    def test_contact_page(self):
        response = self.client.get('/contact-us')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Get In Touch', response.data)

    def test_submit_no_file_redirects(self):
        response = self.client.post('/submit', data={})
        self.assertEqual(response.status_code, 302)
        self.assertIn('/index', response.headers['Location'])

    def test_submit_with_sample_image(self):
        sample_path = os.path.join(os.path.dirname(__file__), 'static', 'disease_images', 'disease_3.jpg')
        with open(sample_path, 'rb') as sample_file:
            data = {
                'image': (io.BytesIO(sample_file.read()), 'disease_3.jpg')
            }
            response = self.client.post('/submit', data=data, content_type='multipart/form-data')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Analysis Result', response.data)
        self.assertIn(b'Confidence:', response.data)

if __name__ == '__main__':
    unittest.main()
