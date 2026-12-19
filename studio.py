import json,secrets,tempfile,webbrowser,sys,os
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit,parse_qs
from engine import ROOT,analyze
os.umask(0o077)
token=secrets.token_urlsafe()
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def reply(self,data,kind='application/json',status=200):
        self.send_response(status)
        self.send_header('Content-Type',kind)
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.send_header('Content-Security-Policy',"default-src 'self'; media-src blob:; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; object-src 'none'; base-uri 'none'")
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        if self.headers.get('Host')!=host or self.path!='/': return self.send_error(404)
        self.reply((ROOT/'studio.html').read_text().replace('APP_TOKEN',token).encode(),'text/html; charset=utf-8')
    def do_POST(self):
        if self.headers.get('Host')!=host or self.headers.get('Origin')!=url or self.headers.get('X-Studio')!=token: return self.send_error(403)
        if self.path=='/quit':
            self.reply(b'{}')
            self.server.shutdown()
            return
        try:
            length=int(self.headers.get('Content-Length',0))
            if not 0<length<=300*1024**2: raise ValueError('Select a video up to 300 MB.')
            query=parse_qs(urlsplit(self.path).query)
            with tempfile.NamedTemporaryFile() as f:
                while length:
                    chunk=self.rfile.read(min(length,1024*1024))
                    if not chunk: raise ValueError('Incomplete upload.')
                    f.write(chunk);length-=len(chunk)
                f.flush()
                result=analyze(f.name,float(query['start'][0]),float(query['duration'][0]),diagnostics=True)
            self.reply(json.dumps(result).encode())
        except Exception as e:
            self.reply(json.dumps(dict(error=str(e) if isinstance(e,ValueError) else 'Could not process this clip. Check the file and model installation.')).encode(),status=400)
with ThreadingHTTPServer(('127.0.0.1',0),Handler) as http:
    host='127.0.0.1:'+str(http.server_port)
    url='http://'+host
    print(url,flush=True)
    if '--test' not in sys.argv: webbrowser.open(url)
    http.serve_forever()
