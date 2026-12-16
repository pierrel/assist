"""Check ordinary native titling and its failure isolation with a scripted provider.

Uses real managed Runs, native workers and a network:none sandbox via the host
Unix relay. No model inference or paid calls. An ordinary file conversation must
produce its native title in that same Run; a title-provider503 must preserve the
successful reply/file and derived fallback. A deliberate rename survives the next
ordinary turn. Startup/metadata, cancellation and authority have separate tests.
"""
import http.server,json,logging,os,signal,sys,tempfile,threading
from pathlib import Path
ROOT=Path(tempfile.mkdtemp(prefix='managed-title-proof-'))
for name in ('threads','runtime','maps','approvals'):(ROOT/name).mkdir(mode=0o700)
os.environ.update(ASSIST_THREADS_DIR=str(ROOT/'threads'),ASSIST_EGRESS_RUNTIME_DIR=str(ROOT/'runtime'),ASSIST_EGRESS_CLIENT_MAP_DIR=str(ROOT/'maps'),ASSIST_EGRESS_APPROVALS_DIR=str(ROOT/'approvals'))
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from manage.web import threads,state,phone_api
from assist import sandbox_manager as sm
from assist.browser.manager import BrowserManager
from assist.hermes_runtime import HermesRuntimeManager
from assist.hermes_provider_relay import _Handler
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
ordinary_completed=threading.Event()
original_post=_Handler.do_POST
def observe_private_completion(handler):
 original_post(handler)
 if handler.path=='/result':ordinary_completed.set()
_Handler.do_POST=observe_private_completion
client=docker.from_env(timeout=15);events=[];errors=[];title_calls=[];failed_title_calls=[];fail_title=False
PROMPT='Make a short checklist for a quiet weekend of balcony gardening and save it in garden-plan.md.'
FOLLOWUP='Leave the checklist as it is.'
def text(m):
 v=m.get('content','');return v if isinstance(v,str) else json.dumps(v)
def answer(payload):
 holder=threads.THREAD_QUEUE.current_handle();tid=holder.thread_id
 run=next(r for r in threads._runs().list(tid) if r.status=='running')
 if any('You name chat sessions.' in text(m) for m in payload.get('messages',[]) if m.get('role')=='system'):
  assert run.origin is None and run.status=='running'
  title_calls.append(tid);events.append('native-title-inside-ordinary-run')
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
    failed_title_calls.append(threads.THREAD_QUEUE.current_handle().thread_id)
    self.send_error(503);return
   if any('You name chat sessions.' in text(m) for m in p.get('messages',[]) if m.get('role')=='system'):
    assert ordinary_completed.wait(10), 'Title did not join after private ordinary completion'
    events.append('private-completion-before-healthy-title-200')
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
signal.signal(signal.SIGTERM,lambda *_:sys.exit(124))
def new_thread():
 tid=threads.MANAGER.reserve_visible('hermes');threads._create_empty_pi_workspace(tid)
 state.set_description_if_absent(tid,PROMPT,source='initial')
 # Existing profiles retain the old host override until ordinary titling is enabled.
 home=Path(threads.MANAGER.thread_agent_dir(tid))/'hermes';home.mkdir(parents=True,exist_ok=True)
 (home/'config.yaml').write_text('auxiliary:\n  title_generation:\n    model_upgrade_enabled: false\n')
 return tid
def execute(run):threads._execute_run(run.id,run.thread_id,user_priority=run.origin is None)
def ordinary(tid,prompt=PROMPT):
 run=threads._create_run(tid,prompt);execute(run)
 assert threads._runs().get(tid,run.id).status=='success',threads._runs().get(tid,run.id)
 return run
try:
 tid=new_thread();parent=ordinary(tid)
 assert title_calls==[tid],title_calls
 assert len(threads._runs().list(tid))==1
 assert state.hermes_thread_title(tid)=={'title':'Plan balcony gardening weekend','source':'llm'}
 assert len(threads._hermes_messages(tid))==2
 assert 'soil' in (Path(threads.MANAGER.thread_default_working_dir(tid))/'garden-plan.md').read_text()
 assert threads._get_status(tid)['stage']=='ready'
 events.append('ordinary-reply-file-and-native-title-without-auxiliary-run')
 state.set_description(tid,'Deliberate garden name')
 ordinary(tid,FOLLOWUP)
 assert state.hermes_thread_title(tid)=={'title':'Deliberate garden name','source':'user'}
 assert len(threads._runs().list(tid))==2
 assert title_calls==[tid]
 events.append('deliberate-rename-kept-on-next-ordinary-turn')
 fail_title=True
 tid2=new_thread();parent2=ordinary(tid2)
 assert threads._runs().get(tid2,parent2.id).status=='success'
 assert threads._get_status(tid2)['stage']=='ready'
 assert state.hermes_thread_title(tid2)['source']=='derived'
 assert failed_title_calls and set(failed_title_calls)=={tid2},failed_title_calls
 assert len(threads._runs().list(tid2))==1
 assert len(threads._hermes_messages(tid2))==2
 assert 'soil' in (Path(threads.MANAGER.thread_default_working_dir(tid2))/'garden-plan.md').read_text()
 events.append('native-title-provider-failure-kept-successful-conversation-and-fallback')
 assert not scheduled,scheduled
 assert not errors,errors
 print(json.dumps({'status':'PASS','events':events,'title_model_requests':len(title_calls),'failed_title_requests':len(failed_title_calls),'artifacts':str(ROOT)}),flush=True)

finally:
 for tid in threads.MANAGER.list():
  try:threads._HERMES_RUNTIME.stop(tid)
  except Exception:pass
 provider.shutdown();provider.server_close();client.close()
