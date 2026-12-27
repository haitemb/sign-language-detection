"""Filter a processed archive into a new folder without editing the source."""
import argparse
import json
from pathlib import Path
import numpy as np

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source",type=Path)
    parser.add_argument("destination",type=Path)
    parser.add_argument("labels",nargs="+")
    args=parser.parse_args()
    names=json.loads((args.source/"label_map.json").read_text())
    if not set(args.labels) < set(names):
        parser.error("Select an existing subset and leave at least one class.")
    with np.load(args.source/"enhanced_signs_landmarks.npz",allow_pickle=False) as z:
        y=z["Y"]
        ids=sorted(i for k,i in names.items() if k not in args.labels)
        keep=np.isin(y,ids)
        arrays={key:z[key][keep] for key in ("X","HAND_PRESENCE") if key in z}
        arrays["Y"]=np.searchsorted(ids,y[keep])
    args.destination.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(args.destination/"enhanced_signs_landmarks.npz",**arrays)
    remapped={k:ids.index(i) for k,i in names.items() if i in ids}
    (args.destination/"label_map.json").write_text(json.dumps(remapped,indent=2))

if __name__=="__main__":
    main()
