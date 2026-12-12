from pathlib import Path
import hashlib,json,urllib.request,concurrent.futures,sys
out=Path(__file__).absolute().parent/"third_party"
repos={
"worldbench/WorldLens":("fa6c5ff177e99d0d5b126f238ca42a430982b19a",["worldbench/videogen/generation/temporal_consistency/temporal_consistency.py","worldbench/videogen/generation/temporal_consistency/utils.py","worldbench/utils/video_relative.py","worldbench/utils/common.py","tools/configs/videogen.yaml","worldbench/videogen/generation/subject_consistency/subject_consistency.py","README.md","LICENSE"]),
"OpenDriveLab/SimScale":("07c3305c5cd4c4d517ce913749bb6f713b81e9b1",["navsim/planning/simulation/planner/pdm_planner/scoring/pdm_comfort_metrics.py","navsim/planning/simulation/planner/pdm_planner/scoring/pdm_scorer.py","navsim/planning/simulation/planner/pdm_planner/utils/pdm_enums.py","navsim/planning/simulation/planner/pdm_planner/utils/pdm_array_representation.py","navsim/planning/simulation/planner/pdm_planner/utils/pdm_geometry_utils.py","docs/metrics.md","README.md","LICENSE"])}
def read(url):
   for i in range(3):
      try:
          handlers=[urllib.request.ProxyHandler({"https":sys.argv[1]})] if len(sys.argv)>1 else []
          return urllib.request.build_opener(*handlers).open(url,timeout=20).read()
      except Exception:
          if i==2:raise
def fetch(args):
   repo,rev,path,sha=args
   target=out/repo.split("/")[-1]/path
   data=target.read_bytes() if target.exists() else read(f"https://raw.githubusercontent.com/{repo}/{rev}/{path}")
   assert hashlib.sha1(f"blob {len(data)}\0".encode()+data).hexdigest()==sha
   if not target.exists():
       target.parent.mkdir(parents=True,exist_ok=True)
       target.write_bytes(data)
   return dict(path=path,git_blob=sha,sha256=hashlib.sha256(data).hexdigest())
manifest={}
for repo,(rev,paths) in repos.items():
   tree=json.loads(read(f"https://api.github.com/repos/{repo}/git/trees/{rev}?recursive=1"))
   assert not tree["truncated"] and tree["sha"]==rev
   files={i["path"]:i["sha"] for i in tree["tree"] if i["type"]=="blob"}
   print(repo, "missing",set(paths)-set(files))
   with concurrent.futures.ThreadPoolExecutor(6) as p:
      payload=list(p.map(fetch,[(repo,rev,path,files[path]) for path in paths if path in files]))
   manifest[repo]=dict(commit=rev,files=payload,source_file_count=len(files),action_following_modules=[i for i in files if "action_follow" in i.lower() or "action-follow" in i.lower()])
(out.parent/"official_sources.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")

