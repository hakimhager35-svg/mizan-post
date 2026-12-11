import os, json, time, urllib.request
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, f1_score, confusion_matrix,
                             classification_report, roc_auc_score)
from transformers import AutoTokenizer, AutoModelForSequenceClassification

MODEL_NAME = 'asafaya/bert-mini-arabic'
MAXLEN, BS, EPOCHS, LR, SEED = 64, 16, 3, 3e-5, 42
DATA_URL = ('https://huggingface.co/datasets/arbml/ASTD/resolve/main/'
            'data/train-00000-of-00001.parquet')
OUT = '_site'
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(max(1, os.cpu_count() or 1))

print('torch', torch.__version__, 'threads', torch.get_num_threads())

# ---------- 1) data ----------
os.makedirs('data', exist_ok=True)
parquet = 'data/astd.parquet'
if not os.path.exists(parquet):
    urllib.request.urlretrieve(DATA_URL, parquet)
df = pd.read_parquet(parquet).reset_index(drop=True)
counts = df.label.value_counts().sort_index()
print('rows', len(df), 'label counts', counts.to_dict())
tr, tmp = train_test_split(df, test_size=0.2, stratify=df.label, random_state=SEED)
va, te = train_test_split(tmp, test_size=0.5, stratify=tmp.label, random_state=SEED)
print('split train/val/test', len(tr), len(va), len(te))

tok = AutoTokenizer.from_pretrained(MODEL_NAME)

def enc(part):
    e = tok(part.tweet.fillna('').tolist(), truncation=True, max_length=MAXLEN,
            padding='max_length', return_tensors='pt')
    return e['input_ids'], e['attention_mask'], torch.tensor(part.label.values)

Xtr, Atr, Ytr = enc(tr)
Xva, Ava, Yva = enc(va)
Xte, Ate, Yte = enc(te)

# ---------- 2) fine-tune ----------
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=4)
opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
steps_per_epoch = (len(tr) + BS - 1) // BS
total = steps_per_epoch * EPOCHS
warm = max(1, int(0.1 * total))
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / warm) * max(0.0, (total - s) / max(1, total - warm)))

def evaluate(ids, mask, bs=64):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(ids), bs):
            out.append(model(input_ids=ids[i:i + bs], attention_mask=mask[i:i + bs]).logits)
    return torch.cat(out).numpy()

def softmax(z, T=1.0):
    z = z / T
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)

best_f1, best_state, history = -1.0, None, []
for ep in range(EPOCHS):
    model.train()
    order = torch.randperm(len(tr))
    t0 = time.time()
    running = 0.0
    for i in range(0, len(order), BS):
        idx = order[i:i + BS]
        out = model(input_ids=Xtr[idx], attention_mask=Atr[idx], labels=Ytr[idx])
        out.loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        running += out.loss.item()
    zv = evaluate(Xva, Ava)
    pv = softmax(zv).argmax(1)
    acc = accuracy_score(Yva.numpy(), pv)
    f1m = f1_score(Yva.numpy(), pv, average='macro')
    history.append({'epoch': ep + 1, 'val_acc': round(acc, 4), 'val_macro_f1': round(f1m, 4)})
    print('epoch', ep + 1, 'val_acc', round(acc, 4), 'val_macro_f1', round(f1m, 4),
          'loss', round(running / steps_per_epoch, 4), 'secs', round(time.time() - t0, 1), flush=True)
    if f1m > best_f1:
        best_f1 = f1m
        best_state = {k: v.clone() for k, v in model.state_dict().items()}

model.load_state_dict(best_state)
model.eval()

# ---------- 3) honest metrics ----------
zv = evaluate(Xva, Ava)
zt = evaluate(Xte, Ate)
yv, yt = Yva.numpy(), Yte.numpy()
bestT, best_nll = 1.0, 1e9
for T in np.arange(0.5, 3.01, 0.05):
    p = softmax(zv, T)
    nll = -np.log(np.clip(p[np.arange(len(yv)), yv], 1e-12, 1.0)).mean()
    if nll < best_nll:
        best_nll, bestT = nll, float(T)

metrics = {'model': MODEL_NAME, 'epochs': EPOCHS, 'maxlen': MAXLEN, 'temperature': bestT,
           'history': history, 'n_test': int(len(te)),
           'majority_baseline_acc': round(float((yt == 1).mean()), 4)}
for tag, z, y in [('val', zv, yv), ('test', zt, yt)]:
    p = softmax(z, bestT)
    pred = p.argmax(1)
    metrics[tag] = {
        'accuracy': round(float(accuracy_score(y, pred)), 4),
        'macro_f1': round(float(f1_score(y, pred, average='macro')), 4),
        'weighted_f1': round(float(f1_score(y, pred, average='weighted')), 4),
        'per_class_f1': [round(float(x), 3) for x in f1_score(y, pred, average=None)],
        'confusion': confusion_matrix(y, pred).tolist(),
        'objective_vs_rest_auc': round(float(roc_auc_score((y == 1).astype(int), p[:, 1])), 4),
        'objective_vs_rest_f1': round(float(f1_score((y == 1).astype(int), (p[:, 1] >= 0.5).astype(int))), 4),
    }
print('METRICS ' + json.dumps(metrics))
print(classification_report(yt, softmax(zt, bestT).argmax(1), digits=3,
                            target_names=['mixed', 'objective', 'positive', 'negative']))

# ---------- 4) export ONNX + int8 ----------
os.makedirs(OUT, exist_ok=True)
import torch.onnx
from onnxruntime.quantization import quantize_dynamic, QuantType

class Wrapper(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        return self.m(input_ids=input_ids, attention_mask=attention_mask).logits

ids = torch.ones(2, 32, dtype=torch.long)
mask = torch.ones(2, 32, dtype=torch.long)
torch.onnx.export(Wrapper(model), (ids, mask), 'model_fp32.onnx',
                  input_names=['input_ids', 'attention_mask'], output_names=['logits'],
                  dynamic_axes={'input_ids': {0: 'batch', 1: 'seq'},
                                'attention_mask': {0: 'batch', 1: 'seq'},
                                'logits': {0: 'batch'}},
                  opset_version=17, do_constant_folding=True, dynamo=False)
quantize_dynamic('model_fp32.onnx', f'{OUT}/model.onnx', weight_type=QuantType.QInt8)

import onnxruntime as ort
sess = ort.InferenceSession(f'{OUT}/model.onnx', providers=['CPUExecutionProvider'])
sample = ['الحجز متاح من يوم الأحد وسعر التذكرة 150 جنيه للفرد',
          'أنا مبسوطة أوي ومش مصدقة قد إيه الناس دي جميلة']
e = tok(sample, padding=True, truncation=True, max_length=MAXLEN, return_tensors='np')
ref = softmax(evaluate(torch.tensor(e['input_ids']), torch.tensor(e['attention_mask'])))
got_logits = sess.run(None, {'input_ids': e['input_ids'].astype(np.int64),
                             'attention_mask': e['attention_mask'].astype(np.int64)})[0]
got = softmax(got_logits)
metrics['onnx_vs_torch_max_prob_diff'] = round(float(np.abs(ref - got).max()), 4)
metrics['model_size_mb'] = round(os.path.getsize(f'{OUT}/model.onnx') / 1e6, 2)
print('ONNX check: max prob diff', metrics['onnx_vs_torch_max_prob_diff'],
      'size MB', metrics['model_size_mb'])

# ---------- 5) site assets ----------
tok.save_pretrained('tokenizer_tmp')
with open('tokenizer_tmp/tokenizer.json', encoding='utf-8') as f:
    tokenizer_json = f.read()
with open(f'{OUT}/tok.js', 'w', encoding='utf-8') as f:
    f.write('window.__TOKENIZER=' + tokenizer_json + ';\n')

for name in ['index.html', 'style.css', 'app.js']:
    with open(name, 'rb') as src, open(f'{OUT}/{name}', 'wb') as dst:
        dst.write(src.read())

with open(f'{OUT}/metrics.json', 'w', encoding='utf-8') as f:
    json.dump(metrics, f, indent=1, ensure_ascii=False)
print('wrote', sorted(os.listdir(OUT)))
