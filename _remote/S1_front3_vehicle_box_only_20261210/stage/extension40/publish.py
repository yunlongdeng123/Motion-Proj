"""Publish the new source and light report files on the existing S1 research branch."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile

from deliver import ABC, D, HERE, REPORT, WORK, emit

DB=Path("D:/worldsim_artifacts/S1_front3_hugsim_screen_20261210/git_publication/checkout")
BRANCH="refs/heads/research/s1-front3-vehicle-box-only-20261210"
PARENT="abc3f9773c426f2cf6ae344d4feca4ac4085c979"


def publish(label):
    assert label in {"launch","native_20k","25k","30k","35k","40k","selected","downstream"}
    paths=[*sorted(HERE.glob("*.py")),REPORT/"index.html",ABC/"index.html",ABC/"s1_three_view.css",ABC/"s1_three_view.js",ABC/"s1_three_view_data.js",ABC/"s1_three_view_status.js"]
    paths.extend(p for p in sorted((REPORT/"continuation").glob("*.json"))
                 if not p.name.startswith(("git_", "auto_shutdown_", "shutdown_")))
    video_report=REPORT/"continuation/video_review.html"
    if video_report.is_file():
        paths.append(video_report)
    contents={p.relative_to(WORK).as_posix():p.read_bytes() for p in paths}
    assert all(0<len(v)<2000000 for v in contents.values())
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        def git(*args,body=None):
            r=subprocess.run(["git","-c","http.version=HTTP/1.1","-C",str(DB),*args],input=body,capture_output=True,
                             env={**os.environ,"GIT_INDEX_FILE":str(Path(tmp)/"index"),"GIT_NO_LAZY_FETCH":"1"},timeout=150)
            if r.returncode:
                raise RuntimeError(r.stderr.decode(errors="replace")[-800:])
            return r.stdout
        previous=git("ls-remote","--heads","origin",BRANCH).split()[0].decode()
        git("merge-base","--is-ancestor",PARENT,previous)
        git("read-tree",previous)
        index=[]
        for name,blob in contents.items():
            item=git("hash-object","-w","--stdin",body=blob).decode().strip()
            index.append(f"100644 {item}\t{name}\n")
        git("update-index","--index-info",body="".join(index).encode())
        tree=git("write-tree","--missing-ok").decode().strip()
        commit=previous
        if tree!=git("rev-parse",previous+"^{tree}").decode().strip():
            commit=git("commit-tree",tree,"-p",previous,"-m","S1 native three-view continuation "+label).decode().strip()
        diff=git("diff-tree","--no-renames","--no-commit-id","--name-only","-r","-z",previous,commit).decode().split("\0")
        assert set(diff)-{""}<=contents.keys()
        for name,blob in contents.items():
            assert git("cat-file","blob",commit+":"+name)==blob
        git("push","origin",commit+":"+BRANCH)
        assert git("ls-remote","--heads","origin",BRANCH).split()[0].decode()==commit
    emit(REPORT/"continuation"/("git_"+label+".json"),dict(commit=commit,branch=BRANCH,parent=previous,
         verified_blobs=len(contents),manifest_sha256=hashlib.sha256("\n".join(
             name+":"+hashlib.sha256(contents[name]).hexdigest() for name in sorted(contents)).encode()).hexdigest()))
    print(commit,flush=True)


if __name__=="__main__":
    import sys
    publish(sys.argv[1])
