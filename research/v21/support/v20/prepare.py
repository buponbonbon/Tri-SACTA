"""Export MM-IMDb, fetch the two UCI inputs,."""
import argparse
from pathlib import Path
from urllib.request import urlopen
import shutil
import h5py
from data import inputs


def fetch(url,path):
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        temp=path.with_suffix(".part")
        with urlopen(url,timeout=90) as r,temp.open("wb") as f:
            shutil.copyfileobj(r,f)
        temp.replace(path)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=Path("data"))
    p.add_argument("--uci",action="store_true")
    p.add_argument("--movies",type=Path)
    a=p.parse_args()
    if a.movies:
        folder=a.data/"tri-mmimdb"
        folder.mkdir(exist_ok=True,parents=True)
        with h5py.File(a.movies) as f:
            for src,dst in [("features","text"),("vgg_features","poster"),("genres","genres")]:
                with (folder/(dst+".bin")).open("wb") as out:
                    for i in range(0,25959,512):
                        f[src][i:i+512].tofile(out)
        inputs(a.data,"Movies")
    if a.uci:
        fetch("https://archive.ics.uci.edu/static/public/72/multiple+features.zip",a.data/"191-digits")
        inputs(a.data,"Digits")
    if a.uci:
        url="https://raw.githubusercontent.com/Coursera2015/UCI-HAR-Dataset/2cc209ec7175935bfaa27d77e8d792b5da45a2df/data/"
        for name in ("features","X_train","X_test","subject_train","subject_test","y_train","y_test"):
            fetch(url+name+".txt",a.data/"tri-sacta-uci-har"/(name+".txt"))
        inputs(a.data,"Activity")
