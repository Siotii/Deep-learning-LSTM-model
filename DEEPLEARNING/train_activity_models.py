"""Train and compare 1D-CNN and LSTM models on GPS activity CSV data."""
from __future__ import annotations
import argparse, json, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

FEATURES = ["north_m", "east_m", "speed_mps", "accel_mps2", "turn_rad"]

def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--csv", nargs="+", required=True)
    p.add_argument("--out", default="runs/activity_models")
    p.add_argument("--window", type=int, default=64)
    p.add_argument("--stride", type=int, default=32)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--user-col", default="user_id")
    p.add_argument("--activity-col", default="activity_id")
    p.add_argument("--time-col", default="timestamp")
    p.add_argument("--lat-col", default="latitude")
    p.add_argument("--lon-col", default="longitude")
    p.add_argument("--label-col", default="activity")
    return p.parse_args()

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def read_points(args):
    frames = []
    for filename in args.csv:
        frame = pd.read_csv(filename)
        needed = [args.activity_col, args.time_col, args.lat_col, args.lon_col, args.label_col]
        missing = [c for c in needed if c not in frame.columns]
        if missing: raise ValueError(f"{filename} missing columns: {missing}")
        frame = frame.copy()
        frame["_group"] = frame[args.user_col].astype(str) if args.user_col in frame else "single_user"
        frame["_activity_id"] = frame[args.activity_col].astype(str)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    data[args.time_col] = pd.to_datetime(data[args.time_col], errors="coerce", utc=True)
    for col in [args.lat_col, args.lon_col]: data[col] = pd.to_numeric(data[col], errors="coerce")
    data[args.label_col] = data[args.label_col].astype(str).str.strip().str.lower()
    data = data.dropna(subset=[args.time_col, args.lat_col, args.lon_col])
    data = data[data[args.lat_col].between(-90,90) & data[args.lon_col].between(-180,180)]
    return data.sort_values(["_group", "_activity_id", args.time_col])

def make_features(track, args):
    lat = np.radians(track[args.lat_col].to_numpy(float)); lon = np.radians(track[args.lon_col].to_numpy(float))
    t = track[args.time_col].astype("int64").to_numpy(float) / 1e9
    dt = np.diff(t, prepend=t[0]); dt[0] = np.nan; dt = np.clip(dt, 0.2, 60.0)
    north = np.diff(lat, prepend=lat[0]) * 6_371_000.0
    east = np.diff(lon, prepend=lon[0]) * 6_371_000.0 * np.cos(lat)
    speed = np.hypot(north, east) / dt
    accel = np.diff(speed, prepend=speed[0]) / dt
    heading = np.arctan2(east, north)
    dhead = np.diff(heading, prepend=heading[0])
    turn = (dhead + np.pi) % (2*np.pi) - np.pi
    values = np.column_stack([north, east, speed, accel, turn]); values[0] = 0
    return np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

def build_windows(data, args):
    xs, ys, groups = [], [], []; minimum = max(8, args.window // 2)
    for (_, _), track in data.groupby(["_group", "_activity_id"], sort=False):
        labels = track[args.label_col].dropna().unique()
        if len(labels) != 1 or not labels[0] or labels[0] == "nan": continue
        features = make_features(track, args)
        if len(features) < minimum: continue
        for start in range(0, len(features), args.stride):
            chunk = features[start:start+args.window]
            if len(chunk) < minimum: break
            if len(chunk) < args.window: chunk = np.pad(chunk, ((0,args.window-len(chunk)),(0,0)), mode="edge")
            xs.append(chunk); ys.append(labels[0]); groups.append(str(track["_group"].iloc[0]))
    if not xs: raise ValueError("No usable windows. Check labels, track lengths, and column names.")
    return np.stack(xs), np.asarray(ys), np.asarray(groups)

class CNN(nn.Module):
    def __init__(self, nf, nc):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(nf,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU(),nn.MaxPool1d(2),
            nn.Conv1d(64,128,5,padding=2),nn.BatchNorm1d(128),nn.ReLU(),nn.MaxPool1d(2),
            nn.Conv1d(128,128,3,padding=1),nn.ReLU(),nn.AdaptiveAvgPool1d(1),nn.Flatten(),nn.Dropout(.25),nn.Linear(128,nc))
    def forward(self,x): return self.net(x.transpose(1,2))

class LSTM(nn.Module):
    def __init__(self,nf,nc):
        super().__init__(); self.lstm=nn.LSTM(nf,96,num_layers=2,batch_first=True,dropout=.2); self.head=nn.Sequential(nn.Dropout(.3),nn.Linear(96,nc))
    def forward(self,x):
        output,_=self.lstm(x); return self.head(output[:,-1])

def split_indices(groups,seed):
    if len(np.unique(groups)) < 3: raise ValueError("Need at least 3 distinct user IDs for user-held-out train/validation/test splits. Add users or change to a session-held-out split.")
    idx=np.arange(len(groups)); splitter=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed)
    train_val,test=next(splitter.split(idx,groups=groups))
    splitter2=GroupShuffleSplit(n_splits=1,test_size=.2,random_state=seed+1)
    train_rel,val_rel=next(splitter2.split(train_val,groups=groups[train_val]))
    return train_val[train_rel],train_val[val_rel],test

def train_one(name,model,train_loader,val_loader,mean,std,device,epochs):
    model.to(device); opt=torch.optim.AdamW(model.parameters(),lr=1e-3,weight_decay=1e-4); loss_fn=nn.CrossEntropyLoss()
    best_loss=float("inf"); best_state=None; patience=6
    for epoch in range(epochs):
        model.train()
        for xb,yb in train_loader:
            xb=(xb.to(device)-mean)/std; yb=yb.to(device); opt.zero_grad(); loss_fn(model(xb),yb).backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        model.eval(); losses=[]
        with torch.no_grad():
            for xb,yb in val_loader: losses.append(loss_fn(model((xb.to(device)-mean)/std),yb.to(device)).item())
        val_loss=float(np.mean(losses)); print(f"{name} epoch {epoch+1:02d}/{epochs}: val_loss={val_loss:.4f}")
        if val_loss < best_loss:
            best_loss=val_loss; best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}; patience=6
        else:
            patience-=1
            if patience==0: break
    model.load_state_dict(best_state); return model

def main():
    args=parse_args()
    if args.window<8 or args.stride<1: raise ValueError("--window must be >= 8 and --stride >= 1")
    seed_everything(args.seed); out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    points=read_points(args); x,labels,groups=build_windows(points,args); classes=sorted(np.unique(labels).tolist())
    if len(classes)<2: raise ValueError(f"Need at least 2 activity classes; found {classes}")
    label_to_id={label:i for i,label in enumerate(classes)}; y=np.asarray([label_to_id[v] for v in labels],dtype=np.int64)
    tr,va,te=split_indices(groups,args.seed)
    xt,xv,xte=(torch.tensor(x[i]) for i in (tr,va,te)); yt,yv,yte=(torch.tensor(y[i]) for i in (tr,va,te))
    mean=xt.mean((0,1)).view(1,1,-1); std=xt.std((0,1),unbiased=False).clamp_min(1e-6).view(1,1,-1)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader=DataLoader(TensorDataset(xt,yt),batch_size=args.batch_size,shuffle=True)
    val_loader=DataLoader(TensorDataset(xv,yv),batch_size=args.batch_size)
    test_loader=DataLoader(TensorDataset(xte,yte),batch_size=args.batch_size)
    results={"classes":classes,"features":FEATURES,"window_points":args.window,"stride":args.stride,
      "split_users":{"train":sorted(set(groups[tr])),"validation":sorted(set(groups[va])),"test":sorted(set(groups[te]))}}
    for name,model in [("cnn",CNN(len(FEATURES),len(classes))),("lstm",LSTM(len(FEATURES),len(classes)))]:
        model=train_one(name,model,train_loader,val_loader,mean.to(device),std.to(device),device,args.epochs); model.eval(); pred=[]
        with torch.no_grad():
            for xb,_ in test_loader: pred.extend(model((xb.to(device)-mean.to(device))/std.to(device)).argmax(1).cpu().numpy().tolist())
        report=classification_report(yte.numpy(),pred,labels=list(range(len(classes))),target_names=classes,output_dict=True,zero_division=0)
        path=out/f"{name}.pt"
        torch.save({"state_dict":model.cpu().state_dict(),"classes":classes,"features":FEATURES,"mean":mean.view(-1).tolist(),"std":std.view(-1).tolist(),"window":args.window,"model":name},path)
        results[name]={"accuracy":accuracy_score(yte.numpy(),pred),"classification_report":report,"confusion_matrix":confusion_matrix(yte.numpy(),pred,labels=list(range(len(classes)))).tolist(),"checkpoint":str(path)}
        print(f"\n{name.upper()} test accuracy: {results[name]['accuracy']:.4f}")
        print(classification_report(yte.numpy(),pred,labels=list(range(len(classes))),target_names=classes,zero_division=0))
    (out/"metrics.json").write_text(json.dumps(results,indent=2),encoding="utf-8"); print(f"Saved checkpoints and metrics to {out.resolve()}")

if __name__=="__main__": main()
