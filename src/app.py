from flask import Flask,request,jsonify,send_from_directory
from pathlib import Path
import threading, tempfile, traceback, time, webbrowser,sys,os,hashlib
root=Path(__file__).resolve().parents[1]
app=Flask(__name__,static_folder=None)
app.config.update(MAX_CONTENT_LENGTH=150*1024*1024,TRUSTED_HOSTS=['127.0.0.1','localhost'])
lock=threading.Lock()
engine=None
failure=False
def load():
    global engine,failure
    try:
        import engine as e
        engine=e
        print('Model hazır',e.device,flush=True)
    except Exception:
        failure=True
        traceback.print_exc()
@app.after_request
def protect(response):
    response.headers['Cache-Control']='no-store'
    response.headers['X-Frame-Options']='DENY'
    response.headers['X-Content-Type-Options']='nosniff'
    return response
@app.get('/')
def index():return send_from_directory(root/'src','index.html')
@app.get('/status')
def status():return jsonify(ready=bool(engine),error=failure,device=str(engine.device) if engine else '')
@app.errorhandler(413)
def large(_):return jsonify(error='Video 150 MB sınırını aşıyor.'),413
@app.post('/analyze')
def analyze():
    if request.headers.get('X-Local')!='1':return jsonify(error='Yerel arayüzü kullanın.'),403
    if not engine:return jsonify(error='Model henüz yüklenmedi.'),503
    if not lock.acquire(False):return jsonify(error='Analiz sürüyor. Biraz sonra tekrar deneyin.'),409
    try:
        with tempfile.TemporaryDirectory() as tmp:
            f=request.files.get('clip')
            if not f or not f.filename.lower().endswith(('.mov','.mp4','.m4v')):return jsonify(error='MP4, M4V veya MOV seçin.'),400
            path=Path(tmp)/'input.mp4'
            f.save(path)
            start=time.monotonic()
            result=engine.analyze(path)
            return jsonify(**result,elapsed=round(time.monotonic()-start,1),sha=hashlib.sha256(path.read_bytes()).hexdigest())
    except engine.Reject as err:
        return jsonify(error='Yüz yeterince izlenemedi. Tek yüzün net göründüğü bir kayıt seçin.' if str(err)=='yüz' else 'Video açılamadı. Geçerli bir MP4 veya MOV seçin.'),422
    except Exception:
        traceback.print_exc()
        return jsonify(error='Analiz tamamlanamadı. Dosya biçimini ve çalışma günlüğünü kontrol edin.'),500
    finally:lock.release()
if __name__=='__main__':
    threading.Thread(target=load,daemon=True).start()
    if '--open' in sys.argv:threading.Timer(1.5,lambda:webbrowser.open('http://127.0.0.1:7869/')).start()
    app.run(host='127.0.0.1',port=7869,debug=False,use_reloader=False)
