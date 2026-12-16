"""Prepare checksum-pinned input arrays with source-level splits."""
from pathlib import Path
import hashlib
import numpy as np
import h5py
from zipfile import ZipFile

NAMES = ["Movies","Events","Activity","Digits"]


def checked(path, sha):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1<<20),b""):
            h.update(block)
    if h.hexdigest()!=sha:
        raise ValueError(f"Unexpected input {path}")


def inputs(root,name):
    if name=="Movies":
        folder=root/"tri-mmimdb"
        def read(key,d,sha,dtype="<f4"):
            f=folder/(key+".bin")
            checked(f,sha)
            return np.memmap(f,dtype=dtype,mode="r",shape=(25959,d))
        a=read("text",300,"bcc4517f541da8f39e51bd0c208a8556216737bab802d1ed81d626dfa8b4ecdb")
        b=read("poster",4096,"1541ebbc5dcf27b4a30275d1cfcf1cb34bca712c28a0e183290696840146d933")
        y=read("genres",23,"9955f553636ba427105908d0567c425fb4b47eea07f12be28c5208706bab61f6","<i4")[:,1]
        cuts=(slice(15552),slice(15552,18160),slice(18160,None))
    elif name=="Events":
        folder=root/"tri-v18-mtap"
        files={"ave-audio.h5":"6765e445a5a66853282964576222c7aaf895b563100b2d99f29ecfd413c7d8fc",
               "ave-visual.h5":"567cdbb5344ecc7e53c376ed6c486577315a049a162ac9389b954bebcc0026d5",
               "Annotations.txt":"0d24a9ec5cd4ceb779ebd83d74e83ec8e55c5e468cede3f320fb57346c9dd321"}
        for file,sha in files.items():
            checked(folder/file,sha)
        with h5py.File(folder/"ave-audio.h5") as f:
            a=f["avadataset"][:].reshape(-1,128)
        with h5py.File(folder/"ave-visual.h5") as f:
            b=f["avadataset"][:].reshape(-1,512)
        labels=[line.split("&") for line in (folder/"Annotations.txt").read_text().splitlines()]
        y=np.asarray([int(r[3])<=i<int(r[4]) for r in labels for i in range(10)],int)
        source=np.repeat([r[1] for r in labels],10)
        ids=sorted(set(source),key=lambda x:hashlib.sha256(("tri-sacta-ave-split:"+x).encode()).digest())
        cuts=[np.isin(source,part) for part in np.split(ids,[3*len(ids)//10,4*len(ids)//10])]
    elif name=="Activity":
        folder=root/"tri-sacta-uci-har"
        for file,sha in zip(["X_test","X_train","features","subject_test","subject_train","y_test","y_train"],[
            "12abbfa7391bfb94a8962510b8f5b494ba0d8af3cce16382d890f0341241d884",
            "32c777e74ef81f9e8e3082230d14bdaad948626b8b3c0fbfc8d1bdcde995094b",
            "b384889885b1c8680ecf250e0e605b4c79536cdf09ce9f2fa7225a3c6773b5c7",
            "63b8c577f4a85431c06bd87f6384608c90a9f72f05c7956dd21255dc63515c07",
            "66e1e2fbe9b396fa5155f531dc3348c803f503be663e2318772d49947db9153a",
            "2a94cb53ca46b956c1b2aebd4a09a72badd8a8e9ea9cdfe9f31b3306a08666bb",
            "415b3357e2e2d5e70a45c781947c6bdd80e0410a579d862eedcd6bbce3c694ef"],strict=True):
            checked(folder/(file+".txt"),sha)
        def both(key):
            return np.concatenate([np.loadtxt(folder/f"{key}_{s}.txt") for s in ("train","test")])
        x=both("X")
        names=(folder/"features.txt").read_text().splitlines()
        a,b=(x[:,[s in line for line in names]] for s in ("Acc","Gyro"))
        y=both("y").astype(int)-1
        subject=both("subject")
        fit=np.arange(len(y))<7352
        pilot=np.isin(subject,np.unique(subject[fit])[-5:])
        assert not np.any(pilot&~fit)
        cuts=(fit&~pilot,pilot,~fit)
    elif name=="Digits":
        archive=root/"191-digits"
        checked(archive,"898a50a7637f1ed5a8cee2493aaa0e7f4d52795c412f59b0969ec7c3046ee7bd")
        with ZipFile(archive) as f:
            a,b=(np.loadtxt(f.open(k)) for k in ("mfeat-fou","mfeat-pix"))
        y=np.repeat(np.arange(10),200)
        ids=np.array([np.random.default_rng([19103,i]).permutation(200)+200*i for i in range(10)])
        cuts=[x.ravel() for x in np.split(ids,[80,120],axis=1)]
    else:
        raise ValueError(name)
    return [(np.ascontiguousarray(a[ix],np.float32),np.ascontiguousarray(b[ix],np.float32),
             y[ix].astype(int)) for ix in cuts]
