"""Verify the published files against a fresh blob-filtered fetch of the research branch."""

import hashlib
import os
import subprocess
import tempfile

from deliver import ABC, D, HERE, REPORT, WORK, digest, emit, read


URL = "https://github.com/yunlongdeng123/Motion-Proj.git"


def verify():
    receipt=read(REPORT/"continuation/git_video_final.json")
    files=receipt["files_sha256"]
    with tempfile.TemporaryDirectory(dir=D) as tmp:
        def git(*args):
            return subprocess.check_output(["git","-c","http.version=HTTP/1.1","-C",tmp,*args],timeout=150,
                env={**os.environ,"GIT_TERMINAL_PROMPT":"0","GIT_LFS_SKIP_SMUDGE":"1"})
        git("init","--bare","--quiet")
        git("remote","add","origin",URL)
        git("fetch","--quiet","--no-tags","--depth=1","--filter=blob:none","origin",receipt["branch"])
        head=git("rev-parse","FETCH_HEAD").decode().strip()
        assert head==receipt["commit"]
        dirs=[p.relative_to(WORK).as_posix() for p in (ABC, HERE, REPORT)]
        listing=git("ls-tree","-r","-z",head,"--",*dirs).split(b"\0")
        available={}
        for row in filter(None,listing):
            meta,name=row.split(b"\t",1)
            available[name.decode("utf8")]=meta.split()[2].decode()
        for name,expected in files.items():
            payload=(WORK/name).read_bytes()
            blob_id=hashlib.sha1(f"blob {len(payload)}\0".encode()+payload).hexdigest()
            assert digest(payload)==expected and available[name]==blob_id,name
        ref=git("ls-remote","--heads","origin",receipt["branch"]).split()[0].decode()
        assert ref==head
    emit(REPORT/"continuation/git_video_verified.json",dict(commit=head,branch=receipt["branch"],method="fresh bare depth-1 blob:none fetch, Git tree IDs compared with exact workspace bytes",
         verified_paths=len(files),verified_media=receipt["published_media"],media_bytes=receipt["published_media_bytes"],
         manifest_sha256=receipt["manifest_sha256"]))
    print(head,len(files),receipt["published_media_bytes"],flush=True)


if __name__=="__main__":
    verify()
