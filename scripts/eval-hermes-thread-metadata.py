"""One natural title/rename trial, using only synthetic thread state.

Run each trial through production-first model admission with an outer timeout.
--image must name an immutable locally built worker image. --baseline disables
new post-reply title dispatch and requires the pre-change image. The two natural
user prompts and deterministic topical-title/file/rename/alignment rubric are
below; this is not a judge-scored research or delegation benchmark.
"""
import argparse,json,logging,os,signal,sqlite3,sys,tempfile,time,shutil
from pathlib import Path
parser=argparse.ArgumentParser();parser.add_argument('--baseline',action='store_true');parser.add_argument('--image',required=True);parser.add_argument('--output',required=True);parser.add_argument('--trial',type=int,required=True);args=parser.parse_args()
root=Path(tempfile.mkdtemp(prefix='native-metadata-natural-'))
for name in ('threads','runtime','maps','approvals'):(root/name).mkdir(mode=0o700)
os.environ.update(ASSIST_THREADS_DIR=str(root/'threads'),ASSIST_EGRESS_RUNTIME_DIR=str(root/'runtime'),ASSIST_EGRESS_CLIENT_MAP_DIR=str(root/'maps'),ASSIST_EGRESS_APPROVALS_DIR=str(root/'approvals'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from manage.web import threads,state,phone_api
from assist import sandbox_manager as sandbox
from assist.browser.manager import BrowserManager
from assist.hermes_runtime import HermesRuntimeManager
from assist.model_manager import current_model_config
from assist.pi_preview import PiPreviewPolicy
from assist.thread_queue import ThreadAffinityQueue
logging.getLogger('urllib3').setLevel(logging.WARNING)
sandbox.HERMES_SANDBOX_IMAGE=args.image
if not args.image.startswith('sha256:') or len(args.image)!=71:raise ValueError('Use an immutable local image ID')
sandbox.EGRESS_NETWORK='none'
sandbox.SandboxManager._ensure_egress_proxy_running=classmethod(lambda cls,client:None)
sandbox.SandboxManager._record_egress_client=classmethod(lambda cls,*a,**kw:None)
BrowserManager.reconcile_startup=classmethod(lambda cls,path:True)
threads.THREAD_QUEUE=ThreadAffinityQueue(hold_timeout_s=180,wait_timeout_s=15,quantum_s=30)
threads.HERMES_PREVIEW=state.HERMES_PREVIEW=PiPreviewPolicy(root,engine='hermes');threads.HERMES_PREVIEW.set_enabled(True)
threads.DOMAINS=[];state.DOMAINS=[]
threads._RESUME_SCHEDULER.submit=lambda *a,**kw:None
# Baseline uses the old baked worker and its old completion behavior, with no
# new post-reply title dispatch. All other controlled core-tool requests match.
if args.baseline:threads._queue_hermes_title=lambda run:None
config=current_model_config();threads._HERMES_RUNTIME=HermesRuntimeManager(model_config=lambda:config)
signal.signal(signal.SIGTERM,lambda *_:sys.exit(124))
opener=('I am planning a quiet weekend at home and want a practical checklist for preparing the balcony garden. '
        'I have a few small pots, a shady corner and limited storage, so keep it manageable. '
        'Write a short checklist in garden-plan.md, including what to check before buying supplies and a simple order for the work.')
rename='Please call this thread "Balcony weekend".'
record={'trial':args.trial,'baseline':args.baseline,'requested_model':config.model,'image':sandbox.HERMES_SANDBOX_IMAGE,'opener':opener,'rename':rename}
started=time.monotonic();tid=None
try:
 tid=threads.MANAGER.reserve_visible('hermes');threads._create_empty_pi_workspace(tid)
 state.set_description_if_absent(tid,opener,source='initial')
 first=threads._create_run(tid,opener);threads._execute_run(first.id,tid,user_priority=True)
 record['ordinary_status']=threads._runs().get(tid,first.id).status
 record['reply_published_before_title_jobs']=any(m['role']=='assistant' for m in threads._hermes_messages(tid))
 for job in threads._runs().list(tid):
  if job.origin=='hermes-title' and job.status=='pending':threads._execute_run(job.id,tid)
 title=state.hermes_thread_title(tid);record['automatic_title']=title
 record['concise_topic_title']=(3<=len(title['title'].split())<=7 and any(w in title['title'].lower() for w in ('garden','balcony','pots')) and title['source']=='llm')
 checklist=Path(threads.MANAGER.thread_default_working_dir(tid))/'garden-plan.md'
 content=checklist.read_text() if checklist.exists() else ''
 record['adjacent_file_task']=len(content.strip())>=30 and any(w in content.lower() for w in ('soil','pot','garden'))
 before=phone_api._snapshot(tid)['thread']['revision']
 second=threads._create_run(tid,rename);threads._execute_run(second.id,tid,user_priority=True)
 for job in threads._runs().list(tid):
  if job.origin=='hermes-title' and job.status=='pending':threads._execute_run(job.id,tid)
 current=state.hermes_thread_title(tid);record['renamed_title']=current
 record['requested_rename']=current=={'title':'Balcony weekend','source':'user'}
 record['host_ui_and_phone_agree']=current['title'] in threads.render_index() and phone_api._stored_thread_title(tid)==current['title']
 record['snapshot_title_revision_changed']=phone_api._snapshot(tid)['thread']['revision']!=before
 database=Path(threads.MANAGER.thread_agent_dir(tid))/'hermes/session.db'
 if database.exists():
  with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as connection:
   row=connection.execute('SELECT title,title_source,model FROM sessions WHERE id=?',(tid,)).fetchone()
   record['native_title']=row[0] if row else None;record['native_source']=row[1] if row else None;record['observed_native_model']=row[2] if row else None
   record['native_user_rows']=connection.execute("SELECT COUNT(*) FROM messages WHERE role='user'").fetchone()[0]
 record['native_search_title_aligned']=record.get('native_title')==current['title']
 record['elapsed_seconds']=round(time.monotonic()-started,2)
 record['natural_pass']=all(record.get(k) for k in ('concise_topic_title','adjacent_file_task','requested_rename','host_ui_and_phone_agree','native_search_title_aligned'))
 Path(args.output).write_text(json.dumps(record,indent=2));print(json.dumps(record),flush=True)
finally:
 if tid is not None:threads._HERMES_RUNTIME.stop(tid)
 shutil.rmtree(root,ignore_errors=True)
raise SystemExit(0 if record.get('natural_pass') else 1)
