"""Exercise host Run/native title lifecycle against a packaged worker.

Run with the project Python environment and Docker available, setting
ASSIST_HERMES_TEST_IMAGE to an immutable candidate image ID. Containers use
network:none; an in-process scripted HTTP provider is reached only through the
real host Unix-socket relay. No model inference, paid calls or live state.
The fixture replaces proxy publication/client-map writes only in this process.
It covers stop-before-reply/title ordering, user priority, transcript identity,
manual rename precedence, worker loss, provider failure, later ordinary-task
failure preservation despite consumed steering receipts, character sanitation
alignment and unread state. Ordinary failure is injected into a real accepted Run
to isolate auxiliary completion behavior. A saved Unicode name is synchronized
through an actual native turn and checked in its read-only SessionDB and UI.
Both native startup branches also wait through a test-only relay pause/resume;
this is cooperative-boundary coverage, not a full fairness scheduling eval.
"""
import http.server,json,logging,os,signal,sqlite3,sys,tempfile,threading
from pathlib import Path
ROOT=Path(tempfile.mkdtemp(prefix='managed-title-proof-'))
for name in ('threads','runtime','maps','approvals'):(ROOT/name).mkdir(mode=0o700)
os.environ.update(ASSIST_THREADS_DIR=str(ROOT/'threads'),ASSIST_EGRESS_RUNTIME_DIR=str(ROOT/'runtime'),ASSIST_EGRESS_CLIENT_MAP_DIR=str(ROOT/'maps'),ASSIST_EGRESS_APPROVALS_DIR=str(ROOT/'approvals'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from manage.web import threads,state,phone_api
from assist import sandbox_manager as sm
from assist.browser.manager import BrowserManager
from assist.hermes_runtime import HermesRuntimeManager
from assist.hermes_steering import offer_followups
from assist.hermes_provider_relay import HermesProviderRelay
from assist.model_manager import OpenAIConfig
from assist.pi_preview import PiPreviewPolicy
from assist.thread_queue import ThreadAffinityQueue
import docker
sm.HERMES_SANDBOX_IMAGE=os.environ['ASSIST_HERMES_TEST_IMAGE'];sm.EGRESS_NETWORK='none'
assert sm.HERMES_SANDBOX_IMAGE.startswith('sha256:'), 'Use an immutable image ID'
sm.SandboxManager._ensure_egress_proxy_running=classmethod(lambda cls,client:None)
sm.SandboxManager._record_egress_client=classmethod(lambda cls,*args,**kwargs:None)
BrowserManager.reconcile_startup=classmethod(lambda cls,root:True)
threads.THREAD_QUEUE=ThreadAffinityQueue(hold_timeout_s=120,wait_timeout_s=15,quantum_s=30)
threads.HERMES_PREVIEW=state.HERMES_PREVIEW=PiPreviewPolicy(ROOT,engine='hermes');threads.HERMES_PREVIEW.set_enabled(True)
threads.DOMAINS=[];state.DOMAINS=[]
scheduled=[]
threads._RESUME_SCHEDULER.submit=lambda rid,tid,**kw:scheduled.append((rid,tid,kw))
client=docker.from_env(timeout=15);events=[];errors=[];generations={};title_calls=[];block_title=False;fail_title=False
entered=threading.Event();release=threading.Event()
PROMPT='Make a short checklist for a quiet weekend of balcony gardening and save it in garden-plan.md.'
FOLLOWUP='Leave the checklist as it is.'
def text(m):
 v=m.get('content','');return v if isinstance(v,str) else json.dumps(v)
def answer(payload):
 global block_title
 holder=threads.THREAD_QUEUE.current_handle();tid=holder.thread_id
 run=next(r for r in threads._runs().list(tid) if r.status=='running')
 box=sm.SandboxManager.current_container(threads.MANAGER.thread_default_working_dir(tid))
 if box is not None:generations.setdefault(tid,[]).append(box.id)
 if any('You name chat sessions.' in text(m) for m in payload.get('messages',[]) if m.get('role')=='system'):
  assert run.origin=='hermes-title'
  ordinary=[r for r in threads._runs().list(tid) if r.origin is None]
  assert ordinary and any(r.status=='success' for r in ordinary),ordinary
  assert all(r.status in {'success','error'} for r in ordinary),ordinary
  assert any(m['role']=='assistant' for m in threads._hermes_messages(tid))
  for old in set(generations[tid][:-1]):
   try:client.containers.get(old)
   except docker.errors.NotFound:pass
   else:raise AssertionError('ordinary generation still exists during title request')
  title_calls.append(tid);events.append('title-after-canonical-reply-and-stop')
  if block_title:
   entered.set();assert release.wait(15)
  return {'role':'assistant','content':'{"title":"Plan balcony gardening weekend"}'}
 assert run.origin is None
 users=[text(m) for m in payload.get('messages',[]) if m.get('role')=='user'];latest=users[-1]
 if latest==FOLLOWUP:return {'role':'assistant','content':'The checklist is unchanged.'}
 toolrows=[]
 for m in reversed(payload.get('messages',[])):
  if m.get('role')=='user':break
  if m.get('role')=='tool':toolrows.append(m)
 if not toolrows:return {'role':'assistant','content':None,'tool_calls':[{'id':'file-call','type':'function','function':{'name':'write_file','arguments':json.dumps({'path':'/workspace/garden-plan.md','content':'Check pots and soil before buying supplies.\n'})}}]}
 return {'role':'assistant','content':'The gardening checklist is saved.'}
class Provider(http.server.BaseHTTPRequestHandler):
 def log_message(self,*args):pass
 def do_POST(self):
  try:
   p=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
   if fail_title and any('You name chat sessions.' in text(m) for m in p.get('messages',[]) if m.get('role')=='system'):
    self.send_error(503);return
   m=answer(p)
   out={'id':'fixture','object':'chat.completion','created':0,'model':'metadata-proof','choices':[{'index':0,'message':m,'finish_reason':'tool_calls' if m.get('tool_calls') else 'stop'}],'usage':{'prompt_tokens':100,'completion_tokens':20,'total_tokens':120}}
   if p.get('stream'):
    out['object']='chat.completion.chunk';out['choices'][0]['delta']=out['choices'][0].pop('message')
    for i,call in enumerate(m.get('tool_calls',[])):call['index']=i
    body=('data: '+json.dumps(out)+'\n\ndata: [DONE]\n\n').encode();kind='text/event-stream'
   else:body=json.dumps(out).encode();kind='application/json'
   self.send_response(200);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)));self.end_headers();self.wfile.write(body)
  except (BrokenPipeError,ConnectionResetError):pass
  except BaseException as e:errors.append(repr(e));self.send_error(500)
provider=http.server.ThreadingHTTPServer(('127.0.0.1',0),Provider);threading.Thread(target=provider.serve_forever,daemon=True).start()
config=OpenAIConfig(f'http://127.0.0.1:{provider.server_port}/v1','metadata-proof','synthetic',131072)
threads._HERMES_RUNTIME=HermesRuntimeManager(model_config=lambda:config)
original_stop=threads._HERMES_RUNTIME.stop
def stop(tid):
 turn=threads._HERMES_RUNTIME.turns.get(tid)
 if turn is not None:(ROOT/(tid+'-tail.log')).write_bytes(turn.diagnostic)
 return original_stop(tid)
threads._HERMES_RUNTIME.stop=stop
# Exercise both real worker startup branches at the existing relay pause fence.
startup_pauses=set();startup_timers=[];boundary=HermesProviderRelay.boundary
def paused_startup(relay,value):
 if value.get('kind')=='tool' and value.get('tool')=='thread_metadata':
  holder=threads.THREAD_QUEUE.current_handle()
  run=next(r for r in threads._runs().list(holder.thread_id) if r.status=='running')
  kind='title' if run.origin=='hermes-title' else 'ordinary'
  if kind not in startup_pauses:
   startup_pauses.add(kind)
   assert relay.request_pause()
   relay.confirm_parked()
   timer=threading.Timer(.1,relay.resume);startup_timers.append(timer);timer.start()
 return boundary(relay,value)
HermesProviderRelay.boundary=paused_startup
signal.signal(signal.SIGTERM,lambda *_:sys.exit(124))
def new_thread():
 tid=threads.MANAGER.reserve_visible('hermes');threads._create_empty_pi_workspace(tid)
 state.set_description_if_absent(tid,PROMPT,source='initial')
 return tid
def execute(run):threads._execute_run(run.id,run.thread_id,user_priority=run.origin is None)
def ordinary(tid,prompt=PROMPT):
 run=threads._create_run(tid,prompt);execute(run)
 assert threads._runs().get(tid,run.id).status=='success',threads._runs().get(tid,run.id)
 return run
try:
 tid=new_thread();parent=ordinary(tid)
 jobs=[r for r in threads._runs().list(tid) if r.origin=='hermes-title'];assert len(jobs)==1
 assert not title_calls and state.hermes_thread_title(tid)['source']=='derived'
 follow=threads._create_run(tid,FOLLOWUP)
 scheduled.clear();threads._dispatch_pending_after(tid)
 assert scheduled[-1][0]==follow.id and scheduled[-1][2]['user_priority']
 execute(follow)
 state._clear_unseen_response(tid)
 execute(jobs[0])
 assert not state._has_unseen_response(tid)
 extra=[r for r in threads._runs().list(tid) if r.origin=='hermes-title' and r.id!=jobs[0].id]
 for job in extra:execute(job)
 assert title_calls==[tid],title_calls
 assert len(threads._hermes_messages(tid))==4
 assert state.hermes_thread_title(tid)=={'title':'Plan balcony gardening weekend','source':'llm'}
 events.append('queued-user-priority-and-no-duplicate-messages')
 tid2=new_thread();parent2=ordinary(tid2)
 job=next(r for r in threads._runs().list(tid2) if r.origin=='hermes-title')
 block_title=True
 worker=threading.Thread(target=execute,args=(job,));worker.start();assert entered.wait(30)
 state._clear_unseen_response(tid2)
 state.set_description(tid2,'Deliberate garden name');release.set();worker.join(40);assert not worker.is_alive()
 assert state.hermes_thread_title(tid2)=={'title':'Deliberate garden name','source':'user'}
 assert threads._runs().get(tid2,parent2.id).status=='success'
 assert len(threads._hermes_messages(tid2))==2
 assert not state._has_unseen_response(tid2)
 events.append('late-native-model-result-kept-deliberate-rename')
 tid3=new_thread();parent3=ordinary(tid3)
 job3=next(r for r in threads._runs().list(tid3) if r.origin=='hermes-title')
 entered.clear();release.clear()
 crashed=threading.Thread(target=execute,args=(job3,));crashed.start();assert entered.wait(30)
 turn=threads._HERMES_RUNTIME.turns[tid3]
 kill_code="from pathlib import Path;import os,signal;[(os.kill(int(p.name),signal.SIGKILL)) for p in Path('/proc').glob('[0-9]*') if (p/'cmdline').exists() and b'/opt/assist/hermes_worker.py' in (p/'cmdline').read_bytes().split(b'\\0')]"
 killed=turn.backend.container.exec_run(['/usr/bin/python','-c',kill_code]);assert killed.exit_code==0
 crashed.join(15);release.set();assert not crashed.is_alive()
 assert threads._runs().get(tid3,job3.id).status=='error'
 assert threads._runs().get(tid3,parent3.id).status=='success'
 assert threads._get_status(tid3)['stage']=='ready'
 assert len(threads._hermes_messages(tid3))==2
 events.append('crashed-title-worker-kept-canonical-answer-and-ready')
 block_title=False;fail_title=True
 tid4=new_thread();parent4=ordinary(tid4)
 job4=next(r for r in threads._runs().list(tid4) if r.origin=='hermes-title')
 state._clear_unseen_response(tid4)
 execute(job4)
 assert threads._runs().get(tid4,job4.id).status=='error'
 assert threads._runs().get(tid4,parent4.id).status=='success'
 assert state.hermes_thread_title(tid4)['source']=='derived'
 assert threads._get_status(tid4)['stage']=='ready'
 assert not state._has_unseen_response(tid4)
 assert len(threads._hermes_messages(tid4))==2
 events.append('native-provider-failure-kept-fallback-and-answer-without-new-unread')
 # A prioritized ordinary failure must survive either auxiliary completion path.
 for failure in (False,True):
  fail_title=failure
  owned=new_thread()
  enqueue=threads._queue_hermes_title;deferred=[]
  threads._queue_hermes_title=lambda run:deferred.append(run)
  try:answered=ordinary(owned)
  finally:threads._queue_hermes_title=enqueue
  # Model the admission gap after reply publication, before title enqueue.
  failed=threads._create_run(owned,'A subsequent ordinary task',user_origin=True)
  assert len(deferred)==1 and deferred[0].id==answered.id
  enqueue(deferred[0])
  auxiliary=next(r for r in threads._runs().list(owned) if r.origin=='hermes-title')
  threads._runs().claim(owned,failed.id)
  receipt=threads._create_run(owned,'A consumed follow-up',user_origin=True,interjection_work_id=failed.work_id)
  with threads._RUN_ADMISSION_LOCK:
   assert offer_followups(threads._runs(),failed,threads._runs().list(owned),[receipt.id])==[]
   threads._runs().transition(owned,failed.id,'error',error='Synthetic ordinary task failure')
  threads._set_status(owned,'error',error='Synthetic ordinary task failure',pending_run_id=failed.id)
  state._clear_unseen_response(owned)
  execute(auxiliary)
  visible=threads._get_status(owned)
  assert visible['stage']=='error' and visible['error']=='Synthetic ordinary task failure',visible
  assert threads._runs().get(owned,auxiliary.id).status==('error' if failure else 'success')
  assert threads._runs().get(owned,answered.id).status=='success'
  assert not state._has_unseen_response(owned)
 events.append('title-success-and-failure-preserved-failed-owner-despite-consumed-receipt')
 # The canonical host writer and actual native exchange agree on character cleanup.
 raw='  Garden\u200b\x00\u202e  plan\ud800\t next  '
 expected='Garden plan\ufffd next'
 assert state.hermes_thread_title(owned,'rename',raw)['title']==expected
 ordinary(owned,FOLLOWUP)
 database=Path(threads.MANAGER.thread_agent_dir(owned))/'hermes/session.db'
 connection=sqlite3.connect(database.as_uri()+'?mode=ro',uri=True)
 try:assert connection.execute('SELECT 1 FROM sessions WHERE title=?',(expected,)).fetchone()
 finally:connection.close()
 assert state._thread_title(owned)==phone_api._stored_thread_title(owned)==expected
 events.append('canonical-character-sanitation-matched-actual-native-search-title-and-ui')
 assert startup_pauses=={'ordinary','title'},startup_pauses
 events.append('ordinary-and-title-startup-metadata-waited-through-relay-pause')
 assert not errors,errors
 print(json.dumps({'status':'PASS','events':events,'title_model_requests':len(title_calls),'artifacts':str(ROOT)}),flush=True)
finally:
 release.set()
 HermesProviderRelay.boundary=boundary
 for timer in startup_timers:timer.join(1)
 for tid in threads.MANAGER.list():
  try:threads._HERMES_RUNTIME.stop(tid)
  except Exception:pass
 provider.shutdown();provider.server_close();client.close()
