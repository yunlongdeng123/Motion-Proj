"""Local-only reusable renderer; one immutable GPU scene serves isolated policy episodes."""
import argparse,json,os,secrets,socketserver,time
from align_common import ROOT,write
from run_episode import Renderer
def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',required=True);p.add_argument('--output',required=True);a=p.parse_args();out=ROOT/a.output;out.mkdir(parents=True,exist_ok=False);worker=Renderer(a.backend,out/'renderer');token=secrets.token_hex(16)
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            request=json.loads(self.rfile.readline());assert request.pop('token')==token
            if request.get('op')=='close':
                self.wfile.write(b'{"closed":true}\n');self.server.stop_requested=True;return
            worker.p.stdin.write(json.dumps(request)+'\n');worker.p.stdin.flush();response=worker.read();self.wfile.write((json.dumps(response)+'\n').encode())
    server=socketserver.TCPServer(('127.0.0.1',0),Handler);server.timeout=5;server.stop_requested=False;write(out/'ready.json',dict(host='127.0.0.1',port=server.server_address[1],token=token,pid=os.getpid(),backend=a.backend))
    try:
        while not server.stop_requested:server.handle_request()
    finally:worker.close();server.server_close();write(out/'closed.json',dict(closed=True,unix=time.time()))
if __name__=='__main__':main()
