"""API regressions; uses temporary data, no models or network."""
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
import server
import build_report


def test_report_save_and_range():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reports, media = root / 'reports', root / 'media'
        reports.mkdir(); media.mkdir()
        payload = {'online_id': 'abc', 'online_version': 0, 'name': 'lesson.mp4',
                   'src': 'media/lesson.mp4', 'dur': 10, 'rows': [], 'acts': [],
                   'labels': [], 'notes': [], 'title': 'original'}
        (reports / 'abc.json').write_text(json.dumps(payload), encoding='utf-8')
        (media / 'lesson.mp4').write_bytes(b'0123456789')
        with patch.object(server, 'REPORTS', str(reports)), patch.object(server, 'MEDIA', str(media)), \
             patch.object(build_report, 'REPORTS', str(reports)):
            client = TestClient(server.app)
            payload['title'] = 'revised'
            response = client.put('/video/api/reports/abc', json=payload)
            assert response.status_code == 200 and response.json()['version'] == 1
            assert 'revised' in client.get('/video/report/abc').text
            assert client.put('/video/api/reports/abc', json=payload).status_code == 409
            assert client.put('/video/api/reports/notfound', json=payload).status_code == 404
            r = client.get('/video/media/lesson.mp4', headers={'Range': 'bytes=2-5'})
            assert r.status_code == 206 and r.content == b'2345', (r.status_code, r.content)

if __name__ == '__main__':
    test_report_save_and_range()
    print('ALL PASS')
