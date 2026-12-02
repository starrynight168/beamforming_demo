import tempfile
import unittest
from pathlib import Path

from shared_core.cli_logging import log, log_print, write_log_line


def test_long_messages_wrap_only_on_console(tmp_path, capsys):
    path = tmp_path / 'events.log'
    message = '[SIGNAL] ' + ' | '.join(f'field{i}=' + 'x' * 40 for i in range(5))
    log(message, path=path, timestamp='2026-12-02 10:00:00')
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) > 1
    assert all('[SIGNAL]' in line for line in lines)
    assert all(f'field{i}=' + 'x' * 40 in ' '.join(lines) for i in range(5))
    assert len(path.read_text(encoding='utf-8').splitlines()) == 1
    assert message in path.read_text(encoding='utf-8')


def test_status_and_context_stay_on_one_line(capsys):
    message = '[PACK BEAMFORMING] ' + ' | '.join(f'field{i}=' + 'x' * 40 for i in range(5)) + ' | status=started'
    log(message)
    assert message in capsys.readouterr().out


def test_legacy_training_output_preserves_file_text(tmp_path, capsys):
    path = tmp_path / 'training.txt'
    log_print('epoch', 1)
    with path.open('w', encoding='utf-8') as stream:
        log_print('epoch', 1, file=stream)
    assert '[STATUS] epoch 1' in capsys.readouterr().out
    assert path.read_text(encoding='utf-8') == 'epoch 1\n'


class LoggingTests(unittest.TestCase):
    def test_log_creates_parent_and_normalizes_crlf(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "run.log"
            write_log_line("[2026-01-01 00:00:00] [INFO] [TEST] line\r\n", path=path, console=False)
            self.assertEqual(path.read_bytes().replace(b"\r\n", b"\n"), b"[2026-01-01 00:00:00] [INFO] [TEST] line\n")
