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
            assert client.put('/video/api/reports/notfound', json=payload).status_code == 400  # 非 hex id 直接拒绝（路径穿越防护）
            r = client.get('/video/media/lesson.mp4', headers={'Range': 'bytes=2-5'})
            assert r.status_code == 206 and r.content == b'2345', (r.status_code, r.content)

def test_delete_report_and_job():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reports, media, cache = root / 'reports', root / 'media', root / 'cache'
        reports.mkdir(); media.mkdir(); cache.mkdir()
        (media / 'lesson.mp4').write_bytes(b'0123456789')
        payload = {'online_id': 'abc', 'online_version': 0, 'name': 'lesson.mp4',
                   'src': 'media/lesson.mp4', 'dur': 10, 'rows': [], 'acts': [],
                   'labels': [], 'notes': [], 'title': 't'}
        (reports / 'abc.json').write_text(json.dumps(payload), encoding='utf-8')
        (reports / 'abc.html').write_text('<html></html>', encoding='utf-8')
        (cache / 'abc.wav').write_bytes(b'x')
        (cache / 'abc.asr.json').write_text('[]', encoding='utf-8')
        (cache / 'abc_frames').mkdir()
        (cache / 'abc_frames' / 'f000001.jpg').write_bytes(b'x')
        import run_all
        with patch.object(server, 'REPORTS', str(reports)), patch.object(server, 'MEDIA', str(media)), \
             patch.object(run_all, 'CACHE', str(cache)):
            client = TestClient(server.app)
            server.TASKS.clear()
            server.TASKS['j1'] = {'id': 'j1', 'filename': 'lesson.mp4', 'status': 'done',
                                  'percent': 100, 'error': '', 'report_id': 'abc', 'ts': 0,
                                  'path': str(media / 'lesson.mp4')}
            server.TASKS['j2'] = {'id': 'j2', 'filename': 'x.mp4', 'status': 'running',
                                  'percent': 10, 'error': '', 'report_id': None, 'ts': 0}
            server.TASKS['j3'] = {'id': 'j3', 'filename': 'e.mp4', 'status': 'error',
                                  'percent': 0, 'error': 'boom', 'report_id': None, 'ts': 0}
            # 运行中任务不可删
            assert client.delete('/video/api/jobs/j2').status_code == 409
            # 失败任务可删：记录与原片一并清理（旧版原片成孤儿留在 data/media）
            (media / 'e_deadbeef.mp4').write_bytes(b'x')
            server.TASKS['j3']['path'] = str(media / 'e_deadbeef.mp4')
            assert client.delete('/video/api/jobs/j3').status_code == 200
            assert 'j3' not in server.TASKS
            assert server._wait_purges(5)
            assert not (media / 'e_deadbeef.mp4').exists()
            # 已完成任务删除 → 报告/缓存/原片一并清理
            r = client.delete('/video/api/jobs/j1')
            assert r.status_code == 200 and r.json()['report_deleted'] is True
            # 记录类文件立即消失（改名），大文件后台清理
            assert not (reports / 'abc.json').exists() and not (reports / 'abc.html').exists()
            assert server._wait_purges(5)
            assert not (cache / 'abc.wav').exists() and not (cache / 'abc_frames').exists()
            assert not (media / 'lesson.mp4').exists()
            assert 'j1' not in server.TASKS
            # 报告删除接口：不存在→404；非法 id→400
            assert client.delete('/video/api/reports/abc').status_code == 404
            assert client.delete('/video/api/reports/..%2F..%2Fetc').status_code in (400, 404)
            # 重建报告后走报告删除接口（保留原片选项）
            (reports / 'abc.json').write_text(json.dumps(payload), encoding='utf-8')
            (media / 'lesson.mp4').write_bytes(b'0123456789')
            r = client.delete('/video/api/reports/abc?delete_media=false')
            assert r.status_code == 200 and r.json()['ok'] is True
            assert not (reports / 'abc.json').exists()
            assert (media / 'lesson.mp4').exists()  # delete_media=false 保留原片
            # 上传文件名带指纹后缀（与报告 name 不同）→ 经任务 path 仍能删原片
            (reports / 'abc.json').write_text(json.dumps(payload), encoding='utf-8')
            suffixed = media / 'lesson_deadbeef.mp4'
            suffixed.write_bytes(b'0123456789')
            server.TASKS['j4'] = {'id': 'j4', 'filename': 'lesson_deadbeef.mp4', 'status': 'done',
                                  'percent': 100, 'error': '', 'report_id': 'abc', 'ts': 0,
                                  'path': str(suffixed)}
            r = client.delete('/video/api/reports/abc')
            assert r.status_code == 200
            assert server._wait_purges(5)
            assert not suffixed.exists()  # 经任务 path 删除带后缀原片
            assert not (media / 'lesson.mp4').exists()  # 报告 name 原片一并清理
            assert 'j4' not in server.TASKS
            # 无任务记录时不按 base 扫指纹变体：同名不同指纹可能是另一节课，
            # 宁可留孤儿（find_orphans 清理）也不误删别人的原片
            (reports / 'abc.json').write_text(json.dumps(payload), encoding='utf-8')
            (media / 'lesson_0123abcd.mp4').write_bytes(b'x')
            (reports / 'media').mkdir(exist_ok=True)
            (reports / 'media' / 'lesson_0123abcd.mp4').write_bytes(b'x')
            (cache / 'abc.rows.json').write_text('[]', encoding='utf-8')
            (cache / 'abc.wav.ver').write_text('1', encoding='utf-8')
            r = client.delete('/video/api/reports/abc')
            assert r.status_code == 200
            assert server._wait_purges(5)
            assert (media / 'lesson_0123abcd.mp4').exists()
            assert (reports / 'media' / 'lesson_0123abcd.mp4').exists()
            assert not (cache / 'abc.rows.json').exists()
            assert not (cache / 'abc.wav.ver').exists()
            # 无 .deleting-* 残留
            assert not [f for f in media.iterdir() if '.deleting-' in f.name]
            assert not [f for f in cache.iterdir() if '.deleting-' in f.name]
            server.TASKS.clear()


def test_revision_preserves_original():
    # 标注闭环：修订保存后原始预测留存、差异落盘，客户端改不动基准
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        reports, media = root / 'reports', root / 'media'
        reports.mkdir(); media.mkdir()
        orig_acts = [[0, 60, 0, '授课'], [60, 120, 2, '自主']]
        payload = {'online_id': 'abc', 'online_version': 0, 'name': 'l.mp4',
                   'src': 'media/l.mp4', 'dur': 120, 'rows': [],
                   'acts': [list(a) for a in orig_acts],
                   'acts_original': [list(a) for a in orig_acts],
                   'revision': {'count': 0},
                   'labels': [], 'notes': [], 'title': 't'}
        (reports / 'abc.json').write_text(json.dumps(payload), encoding='utf-8')
        with patch.object(server, 'REPORTS', str(reports)), \
             patch.object(server, 'MEDIA', str(media)), \
             patch.object(build_report, 'REPORTS', str(reports)):
            client = TestClient(server.app)
            revised = dict(payload)
            revised['acts'] = [[0, 60, 0, '授课'], [60, 90, 3, '讨论'],
                               [90, 120, 2, '自主']]
            revised['acts_original'] = [[0, 120, 3, '伪造基准']]  # 应被忽略
            r = client.put('/video/api/reports/abc', json=revised)
            assert r.status_code == 200, r.text
            saved = json.loads((reports / 'abc.json').read_text(encoding='utf-8'))
            assert saved['acts_original'] == orig_acts, saved
            assert saved['revision']['count'] == 1, saved
            assert saved['revision']['diff']['changed_seconds'] == 30, saved
            assert saved['revision']['diff']['confusion'] == {
                '自主学习->小组讨论': 30.0}, saved
            # 第二次修订：基准仍是原始预测，计数累加
            revised2 = dict(saved)
            revised2['acts'] = [[0, 120, 0, '全授课']]
            r = client.put('/video/api/reports/abc', json=revised2)
            assert r.status_code == 200, r.text
            saved2 = json.loads((reports / 'abc.json').read_text(encoding='utf-8'))
            assert saved2['acts_original'] == orig_acts, saved2
            assert saved2['revision']['count'] == 2, saved2
            assert saved2['revision']['diff']['changed_seconds'] == 60, saved2


if __name__ == '__main__':
    test_report_save_and_range()
    test_delete_report_and_job()
    test_revision_preserves_original()
    print('ALL PASS')
