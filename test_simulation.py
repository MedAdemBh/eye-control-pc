"""Simulated person using the whole app: noisy eyes, small head movement, blinks."""
import tempfile
import eye_control as E
from eye_control import *
E.beep=lambda:None
# Never touch the real PC: no window is closed and no program is opened.
def fake_close(mouse): mouse.log.append(('close window',)); return 'closed'
E.close_window=fake_close
E.os.startfile=lambda name: None
rng=np.random.default_rng(1); W,H=1920,1080
class Clock:
    t=100.
    def __call__(s): return s.t
clk=Clock()
class Person:
    gaze=(.5,.5); L=R=.08; head=None; blink_at=None; hidden=False
    def read(s,frame,t):
        if s.hidden: return None
        if s.head=='turn': hd=np.array([.2*np.sin(t*2),.12*np.sin(t*3),2*np.sin(t),1.5*np.cos(t*1.4),-45+2*np.sin(t*.8)])
        else: hd=np.array([.01*np.sin(t*.3),.01*np.cos(t*.4),.2*np.sin(t*.2),.1,-45])
        x,y=s.gaze[0]-.5,s.gaze[1]-.5
        L,R=s.L,s.R
        if s.blink_at and s.blink_at<=t<s.blink_at+.15: L=R=.9
        spoil=.1*max(L-.3,R-.3,0)
        gx=-.16*x-.02*x**3-.30*hd[0]+rng.normal(0,.003)
        gy=.07*y+.15*hd[1]+rng.normal(0,.003)+spoil
        down=max(y,0)
        L=min(1,L+.25*down); R=min(1,R+.25*down)
        f=np.array([gx,gy,.3-.1*y-.2*spoil+rng.normal(0,.004),-.5*y+rng.normal(0,.02),*(hd[:2]+rng.normal(0,.002,2)),*hd[2:]])
        return Obs(f,L-R+rng.normal(0,.02),min(L,R))
class Cam:
    def read(s): clk.t+=1/30; return np.zeros((720,1280,3),np.uint8)
    def stop(s): pass
class M:
    size=(W,H); target=None
    def __init__(s): s.log=[]
    def look(s,x,y): s.target=np.array([x,y])
    def release(s): s.target=None
    def click(s,b,n,at): s.log.append(('click',b,n,tuple(np.round(at if at is not None else s.target))))
    def drag(s,on): s.log.append(('drag',on))
    def scroll(s,d,k): s.log.append(('scroll',d))
    def keys(s,*k): s.log.append(('keys',)+k)
    def grab(s,b): return np.zeros((b[3],b[2],3),np.uint8)
    def stop(s): pass
class V:
    status='voice on'
    def __init__(s): s.q=[]
    def get(s): return s.q.pop(0) if s.q else None
class CVScreen(Screen):   # draws for real, no windows
    def full(s,i): s.full_open=True; s.last=i; assert i.shape==(H,W,3)
    def close_full(s): s.full_open=False
    def preview(s,f,a,b,c):
        s.cv.resize(s.cv.flip(f,1),(320,180))
    def key(s): return 255
    def preview_closed(s): return False
p,m,v=Person(),M(),V(); path=Path(tempfile.mkdtemp())/'p.json'
app=App(Cam(),p,m,v,CVScreen((W,H)),clk,lambda s:None,path)
def follow():
    while app.cal:
        s=app.cal.step; p.L=p.R=.08; p.head=None; p.gaze=s.pos
        if s.kind=='head': p.head='turn'
        if s.name=='left': p.L=.7;p.R=.25
        if s.name=='right': p.R=.65;p.L=.25
        if s.name=='shut': p.L=p.R=.85
        if s.name=='up': p.gaze=(.5,-.3)
        if s.name=='down': p.gaze=(.5,1.5)
        if s.name=='dot3' and not p.blink_at: p.blink_at=app.now()+1.2
        app.tick()
    p.L=p.R=.08; p.head=None; p.gaze=(.5,.5)
follow(); print('warnings',app.profile.warnings,'scroll',app.profile.scroll_up,app.profile.scroll_down)
assert not app.profile.warnings and path.exists()
m.log.clear()
def go(sec,track=None):
    for _ in range(round(sec*30)):
        app.tick()
        if track is not None and m.target is not None: track.append(m.target.copy())
def wink(sec,right=False):
    if right: p.R,p.L=.65,.25
    else: p.L,p.R=.7,.25
    go(sec); p.L=p.R=.08; go(.4)
errs=[];jit=[]
for g in [(.1,.1),(.9,.2),(.5,.8),(.3,.5),(.95,.95),(.02,.02)]:
    p.gaze=g; go(1); tr=[]; go(1.5,tr); tr=np.array(tr)
    errs.append(np.linalg.norm(tr.mean(0)-np.array(g)*(W,H))); jit.append(np.abs(np.diff(tr,axis=0)).max())
print('mean err px',np.mean(errs).round(),'max',np.max(errs).round(),'max jitter px/frame',max(jit).round(2))
p.head='turn'; p.gaze=(.7,.4); go(1); tr=[]; go(4,tr); print('err while head turns',np.linalg.norm(np.array(tr)-(.7*W,.4*H),axis=1).mean().round()); p.head=None
assert m.log==[],m.log
p.gaze=(.3,.3); go(1)
p.blink_at=app.now()+.1; go(1); assert m.log==[],m.log              # natural blink
b=m.target.copy(); wink(.4); assert m.log[0][:3]==('click','left',1); print('click drift px',np.linalg.norm(np.array(m.log[0][3])-b).round(1)); m.log.clear()
wink(.4,True); assert m.log[0][:3]==('click','right',1) and len(m.log)==1; m.log.clear()
# zoom then precise click at real pixel (600,340)
go(.5); wink(1); assert app.zoom_box and m.log==[],m.log
l,t0,zw,zh=app.zoom_box; p.gaze=((600-l)/zw,(340-t0)/zh); assert 0<p.gaze[0]<1 and 0<p.gaze[1]<1,p.gaze
go(1); wink(.4); assert not app.zoom_box; print('zoom click at',m.log[0][3],'wanted (600,340)'); m.log.clear()
go(1); wink(1); p.gaze=(.5,.5); go(.5); wink(1); assert m.log[0][:3]==('click','left',2) and len(m.log)==1,m.log; m.log.clear()
# scroll by eyes; cursor stays
p.gaze=(.5,.5); go(1); c=m.target.copy(); p.gaze=(.5,1.5); go(2); assert m.log and set(m.log)=={('scroll',-1)}; print('cursor moved while scrolling',np.linalg.norm(m.target-c).round(1)); m.log.clear()
p.gaze=(.5,-.3); go(2); assert set(m.log)=={('scroll',1)}; m.log.clear(); p.gaze=(.5,.5); go(1)
# pause with eyes
p.L=p.R=.85; go(1.8); p.L=p.R=.08; go(.2); assert app.ctrl.paused; m.log.clear()
wink(.4); v.q+=['close']; go(.2); assert m.log==[],m.log
v.q+=['resume']; go(.5); assert not app.ctrl.paused
def says(c): m.log.clear(); v.q.append(c); go(.1); return list(m.log)
assert says('close')==[('close window',)]
assert says('double click')[0][2]==2
assert says('hold')==[('drag',True)] and says('drop')==[('drag',False)]
says('scroll down'); go(1); assert set(m.log)=={('scroll',-1)}; says('stop'); m.log.clear(); go(1); assert m.log==[]
for c in COMMANDS[:-3]:
    if c not in('pause',): says(c);
says('cancel')
p.hidden=True; go(1); p.hidden=False; go(1); assert not app.ctrl.paused
says('center'); assert app.cal; follow()
# restart with saved profile = quick centre only
a2=App(Cam(),p,m,v,CVScreen((W,H)),clk,lambda s:None,path); assert a2.cal and len(a2.cal.steps)==1
app=a2; follow(); p.gaze=(.8,.3); go(1.5); print('after reload err',np.linalg.norm(m.target-(.8*W,.3*H)).round())
says('exit program'); assert app.quit
w=lambda t,c=1:dict(text=t,result=[dict(conf=c)])
assert parse_command(w('close'))=='close' and not parse_command(w('close',.4)) and not parse_command(w('[unk] close')) and not parse_command(dict(text=''))
print('ALL OK')
