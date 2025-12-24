import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import torch
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
from transformers import AutoTokenizer, AutoModelForSequenceClassification

model_name = "cardiffnlp/twitter-roberta-base-sentiment-latest"
print('loading tokenizer')
tokenizer = AutoTokenizer.from_pretrained(model_name)
print('loading model')
model = AutoModelForSequenceClassification.from_pretrained(model_name)
print('running inference')
inputs = tokenizer(["Great job!", "This is terrible."], return_tensors="pt", padding=True, truncation=True)
with torch.no_grad():
    logits = model(**inputs).logits
    scores = logits.softmax(dim=1)
print(scores)
