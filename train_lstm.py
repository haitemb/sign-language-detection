"""Retrain from processed numeric arrays only. Use a new output directory for each run."""
import argparse, hashlib, json, os
from pathlib import Path
os.environ.update(TF_CPP_MIN_LOG_LEVEL="2", TF_NUM_INTRAOP_THREADS="4", TF_NUM_INTEROP_THREADS="1")
import numpy as np
import tensorflow as tf

def split(y):
    rng = np.random.default_rng(42)
    groups = [[], [], []]
    for i in range(18):
        ids = rng.permutation(np.flatnonzero(y == i))
        n = round(len(ids)*0.15)
        assert n and len(ids)>2*n
        for bucket, part in zip(groups, (ids[2*n:], ids[n:2*n], ids[:n])):
            bucket.extend(part)
    assert sorted(sum(groups, [])) == list(range(len(y)))
    return [rng.permutation(g) for g in groups]

def main():
    p=argparse.ArgumentParser()
    for key in ("archive","labels","out"):
        p.add_argument("--"+key, type=Path, required=True)
    p.add_argument("--baseline",type=Path,help="Optional trusted 18-class model with identical label order")
    args=p.parse_args()
    d=args.out
    d.mkdir(parents=True, exist_ok=False)
    tf.keras.utils.set_random_seed(42)
    tf.config.experimental.enable_op_determinism()
    with np.load(args.archive, allow_pickle=False) as z:
        x,y=z["X"],z["Y"]
    labels=json.loads(args.labels.read_text())
    if y.ndim != 1 or y.dtype.kind not in "iu" or sorted(labels.values()) != list(range(18)) or np.unique(y).tolist() != list(range(18)):
        raise ValueError("Provide 18 populated classes with integer indices 0 through 17.")
    assert x.shape==(len(y),90,138) and np.isfinite(x).all()
    assert len(set(hashlib.sha256(a).digest() for a in x))==len(y)
    train,val,test=split(y)
    np.savez(d/"private_indices.npz",train=train,val=val,test=test)
    (d/"label_map.json").write_text(json.dumps(labels,indent=2))
    counts={k:np.bincount(y[v],minlength=18).tolist() for k,v in zip(("train","validation","test"),(train,val,test))}
    print(counts,flush=True)
    L=tf.keras.layers
    model=tf.keras.Sequential([L.Input((90,138)),L.LSTM(256,return_sequences=True),
        L.Dropout(.3),L.LSTM(128),L.Dropout(.3),L.Dense(64,activation="relu"),L.Dense(18,activation="softmax")])
    model.compile(optimizer="adam",loss="sparse_categorical_crossentropy",metrics=["accuracy"])
    cb=tf.keras.callbacks
    checkpoint=d/"best.h5"
    hist=model.fit(x[train],y[train],validation_data=(x[val],y[val]),epochs=40,batch_size=32,verbose=2,
        callbacks=[cb.CSVLogger(str(d/"history.csv")),cb.ModelCheckpoint(str(checkpoint),monitor="val_loss",save_best_only=True),
        cb.ReduceLROnPlateau(monitor="val_loss",factor=.5,patience=3,min_lr=1e-5),
        cb.EarlyStopping(monitor="val_loss",patience=8)])
    best=int(np.argmin(hist.history["val_loss"]))
    result=dict(counts=counts,epoch=best+1,epochs=len(hist.epoch),tf=tf.__version__,numpy=np.__version__,
                validation_loss=hist.history["val_loss"][best],validation_accuracy=hist.history["val_accuracy"][best])
    for key,path in (("corrected",checkpoint),("original",args.baseline)):
        if path is None:
            continue
        net=tf.keras.models.load_model(path,compile=False)
        probs=net.predict(x[test],verbose=0)
        assert probs.shape==(len(test),18) and np.isfinite(probs).all()
        cm=np.zeros((18,18),int)
        np.add.at(cm,(y[test],probs.argmax(1)),1)
        result[key]=cm.tolist()
        print(key,cm.trace(),len(test),flush=True)
    (d/"results.json").write_text(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
