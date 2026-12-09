"""Run synthetic SMS tests or opt-in model evals without loading live app state.

Model runs require --real and the caller's normal production admission wrapper.
Only model connection settings survive; no dotenv or private application data is read.
"""
import argparse
import importlib.abc
import os
from pathlib import Path
import sys
import tempfile
from urllib.parse import urlsplit

parser = argparse.ArgumentParser()
parser.add_argument('--real', action='store_true')
parser.add_argument('--guidance', type=Path)
parser.add_argument('--subscription', type=Path)
args, pytest_args = parser.parse_known_args()
repo = Path(__file__).resolve().parents[1]
model = {key: os.environ[key] for key in ('ASSIST_MODEL_URL', 'ASSIST_API_KEY') if key in os.environ}
if args.real and urlsplit(model.get('ASSIST_MODEL_URL', '')).hostname not in {'localhost', '127.0.0.1', '::1', '0.0.0.0'}:
    parser.error('--real requires an explicit loopback ASSIST_MODEL_URL')
assert not any(name == 'assist' or name.startswith('manage.web') for name in sys.modules)
for key in list(os.environ):
    if key.startswith(('ASSIST_', 'AGENTIC_', 'TRAVEL_', 'OPENAI_', 'EMAIL_', 'GMAIL_', 'SMTP_', 'TAVILY_', 'SMS_EVAL_')):
        del os.environ[key]
root = Path(tempfile.mkdtemp(prefix='sms-conversation-'))
for name in ('threads', 'archive', 'cache', 'tmp'):
    (root / name).mkdir(mode=0o700)
os.environ.update(model if args.real else {})
os.environ.update(ASSIST_THREADS_DIR=str(root/'threads'), ASSIST_SMS_ARCHIVE_DIR=str(root/'archive'),
                  XDG_CACHE_HOME=str(root/'cache'), HF_HOME=str(root/'cache'), TIKTOKEN_CACHE_DIR=str(root/'cache'),
                  TMPDIR=str(root/'tmp'), SMS_EVAL_REAL=str(int(args.real)))
for name, source_path in (('guidance', args.guidance), ('subscription', args.subscription)):
    if source_path:
        source = source_path.resolve()
        if not (source.is_relative_to(repo/'edd'/'fixtures') or source.is_relative_to(Path('/tmp'))):
            parser.error('guidance/subscription must be reviewed synthetic fixtures under edd/fixtures or /tmp')
        destination = root/f'{name}.md'
        destination.write_text(source.read_text())
        os.environ[f'SMS_EVAL_{name.upper()}_FILE'] = str(destination)
tempfile.tempdir = str(root/'tmp')
sys.dont_write_bytecode = True
sys.path.insert(0, str(repo))
os.chdir(repo)
read_roots = (repo, root, Path(sys.prefix).resolve(), Path('/usr'), Path('/lib'), Path('/etc/ssl'))

class NoServiceGlobals(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'manage.web' or fullname.startswith('manage.web.'):
            raise RuntimeError('Synthetic eval must not import web service globals')
sys.meta_path.insert(0, NoServiceGlobals())

def within(path, roots):
    return isinstance(path, (str, bytes, os.PathLike)) and any(
        Path(os.fsdecode(path)).resolve().is_relative_to(base) for base in roots)

def audit(event, values):
    if event == 'open':
        path, _mode, flags = values
        if isinstance(path, int):
            path = os.readlink(f'/proc/self/fd/{path}')
        if path == os.devnull:
            return
        if isinstance(path, (str, bytes, os.PathLike)) and Path(os.fsdecode(path)).name.endswith('.env'):
            raise PermissionError('Runtime dotenv reads are forbidden')
        writing = flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND)
        if not within(path, (root,) if writing else read_roots):
            raise PermissionError('Read/write outside synthetic data and runtime code roots')
    elif event in {'os.mkdir', 'os.remove', 'os.rmdir', 'os.chmod', 'os.chown', 'os.utime', 'os.truncate', 'os.setxattr', 'os.removexattr'}:
        if not within(values[0], (root,)):
            raise PermissionError('Mutation outside synthetic root')
    elif event in {'os.rename', 'os.link', 'os.symlink'}:
        if not all(within(path, (root,)) for path in values[:2]):
            raise PermissionError('Rename/link outside synthetic root')
    elif event == 'sqlite3.connect' and values[0] != ':memory:' and not within(values[0], (root,)):
        raise PermissionError('Database outside synthetic root')
    elif event == 'subprocess.Popen':
        raise PermissionError('No subprocesses or services in eval')
    elif event == 'socket.connect':
        target = urlsplit(model.get('ASSIST_MODEL_URL', ''))
        address = values[1]
        if not args.real or not isinstance(address, tuple) or address[1] != (target.port or (443 if target.scheme == 'https' else 80)) or address[0] not in {target.hostname, '127.0.0.1', '::1'}:
            raise PermissionError('Only the explicitly admitted local model connection is allowed')
sys.addaudithook(audit)
print(f'Synthetic root: {root}', flush=True)
import pytest
# Parent eval conftest loads private dotenv; only this suite's local fixtures apply.
test_dir = repo/('edd/eval' if args.real else 'tests')
code = pytest.main(['-p', 'no:cacheprovider', '--log-file', str(root/'pytest.log'), '--basetemp', str(root/'pytest'),
                    '--confcutdir', str(test_dir), *pytest_args, str(test_dir/'test_sms_active_conversation.py')])
assert not any(name.startswith('manage.web') for name in sys.modules)
print('Isolation complete: no service globals or private application data; effects confined to scratch.', flush=True)
raise SystemExit(code)
